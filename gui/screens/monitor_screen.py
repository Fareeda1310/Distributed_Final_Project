"""Screen 2 - Live Monitor.

What it shows (all of it reported by the engine, measured with psutil, or taken from the run itself):
experiment name / problem / mode / dataset size / workers, status + stage, progress (ONLY when the engine
reports it), elapsed wall time, completed / failed / pending tasks, active workers, CPU and memory samples,
the runs of this session and a colour-coded execution log.

Threading: this screen never starts or polls anything itself. The experiment runs on the Phase 1
``ExperimentWorker`` thread; events reach ``_on_event`` through the EventBus on the Tk thread, so widgets
are updated directly and safely. The only timer is a 200 ms ``after`` loop for the elapsed clock.

State lives in ``services/monitor_model.py`` (no Tk), so leaving the screen and coming back loses nothing.
"""

import time
from tkinter import TclError

import customtkinter as ctk

from .. import styles as S
from ..adapters.experiment_manager_adapter import MODE_LABELS
from ..components.data_table import Column, DataTable, TableRow
from ..components.form_fields import Card
from ..components.layout import CardGrid, autowrap
from ..components.log_view import LogView
from ..components.metric_card import MetricCard
from ..components.sparkline import Sparkline
from ..components.status_badge import StatusBadge, status_style
from ..services.event_bus import Events
from ..services.formatting import NA, fmt_duration, fmt_int, fmt_mb
from ..services.monitor_model import MonitorModel
from .base_screen import BaseScreen

TICK_MS = 200
RUNS_REFRESH_EVERY = 5          # ticks (the session table shows live elapsed times)


class _Fact(ctk.CTkFrame):
    """Small caption + value pair used in the run banner."""

    def __init__(self, master, title):
        super().__init__(master, fg_color="transparent")
        self.caption = ctk.CTkLabel(self, text=title.upper(), font=S.font(10, "bold"), text_color=S.TEXT_MUTED,
                                    anchor="w")
        self.caption.pack(fill="x")
        self.value = ctk.CTkLabel(self, text=NA, font=S.font(13), text_color=S.TEXT, anchor="w")
        self.value.pack(fill="x")

    def set(self, value, caption=None):
        self.value.configure(text=value)
        if caption is not None:
            self.caption.configure(text=caption.upper())


class MonitorScreen(BaseScreen):
    key = "monitor"
    title = "Live Monitor"

    def __init__(self, master, ctx):
        super().__init__(master, ctx)
        self.controller = ctx.controller
        self._engines = {e.key: e for e in self.controller.list_engines()}
        self.model = MonitorModel(describe=self._describe)
        self._tick_job = None
        self._ticks = 0
        self._bar_indeterminate = False
        self._fault_cards = {}

        self.header("Live Monitor", "Follows the running experiment. Every value is reported by the engine or "
                                    "measured by the system; nothing is estimated or invented.")
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=S.PAD_L, pady=(0, S.PAD_M))
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=0, minsize=S.RIGHT_PANEL_WIDTH)
        body.grid_rowconfigure(1, weight=1)
        self.left = ctk.CTkFrame(body, fg_color="transparent")
        self.left.grid(row=0, column=0, sticky="new", padx=(0, S.PAD_M))
        self.right = ctk.CTkFrame(body, fg_color="transparent", width=S.RIGHT_PANEL_WIDTH)
        self.right.grid(row=0, column=1, sticky="new")
        self.log_card = Card(body, "Execution log")
        self.log_card.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(S.PAD_M, 0))

        self._build_banner()
        self._build_cards()
        self._build_progress()
        self._build_error_box()
        self._build_resources()
        self._build_runs()
        self._build_log()

        for event in (Events.EXPERIMENT_STARTED, Events.EXPERIMENT_STATUS_CHANGED, Events.EXPERIMENT_PROGRESS,
                      Events.MONITORING_UPDATE, Events.EXPERIMENT_COMPLETED, Events.EXPERIMENT_FAILED,
                      Events.EXPERIMENT_STOPPED):
            self.subscribe(event, self._on_event)
        self._resume_from_controller()
        self._refresh_all()

    # ================================================================== helpers
    def _describe(self, config):
        info = self._engines.get(config.get("engine"))
        if info is None:
            return {"engine_label": config.get("engine") or "", "algorithm_label": config.get("algorithm") or "",
                    "size_label": "Data size"}
        names = dict(info.algorithms)
        algorithm = names.get(config.get("algorithm"), "") if info.algorithms else info.fixed_operation.replace(
            " (fixed)", "")
        return {"engine_label": info.label, "algorithm_label": algorithm, "size_label": info.size_label}

    # ================================================================== building
    def _build_banner(self):
        banner = ctk.CTkFrame(self.left, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=1,
                              border_color=S.BORDER)
        banner.pack(fill="x")
        top = ctk.CTkFrame(banner, fg_color="transparent")
        top.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_M, 0))
        top.grid_columnconfigure(0, weight=1)
        self.name_label = ctk.CTkLabel(top, text="No experiment yet", font=S.font(18, "bold"), text_color=S.TEXT,
                                       anchor="w")
        self.name_label.grid(row=0, column=0, sticky="ew")
        self.badge = StatusBadge(top, "idle")
        self.badge.grid(row=0, column=1, padx=(S.PAD_S, 0))
        self.subtitle = ctk.CTkLabel(banner, text="", font=S.font(12), text_color=S.TEXT_MUTED, anchor="w",
                                     justify="left")
        self.subtitle.pack(fill="x", padx=S.PAD_M)
        autowrap(self.subtitle, banner)

        self.facts_grid = CardGrid(banner, min_width=128, gap=S.PAD_XS, default_columns=3)
        self.facts_grid.pack(fill="x", padx=S.PAD_M - 2, pady=(S.PAD_S, 0))
        self.facts = {}
        for key, title in (("mode", "Mode"), ("size", "Dataset size"), ("workers", "Workers"),
                           ("chunk", "Chunk size"), ("scheduling", "Scheduling"), ("repetitions", "Repetitions")):
            self.facts[key] = _Fact(self.facts_grid, title)
            self.facts_grid.add(self.facts[key])

        actions = ctk.CTkFrame(banner, fg_color="transparent")
        actions.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_S, 0))
        self.stop_btn = ctk.CTkButton(actions, text="\u25a0  Stop", width=96, height=32, font=S.font(13),
                                      fg_color=S.DANGER, hover_color=S.DANGER_HOVER, state="disabled",
                                      command=self.stop)
        self.stop_btn.pack(side="left")
        self.configure_btn = ctk.CTkButton(actions, text="\u25c2  Configure & Run", width=150, height=32,
                                           font=S.font(13), fg_color=S.NEUTRAL_BTN, hover_color=S.NEUTRAL_BTN_HOVER,
                                           command=lambda: self.ctx.navigate("configure"))
        self.configure_btn.pack(side="left", padx=S.PAD_S)
        self.results_btn = ctk.CTkButton(actions, text="View Results  \u25b8", width=130, height=32,
                                         font=S.font(13, "bold"), fg_color=S.ACCENT, hover_color=S.ACCENT_HOVER,
                                         state="disabled", command=lambda: self.ctx.navigate("results"))
        self.results_btn.pack(side="right")
        self.stop_note = ctk.CTkLabel(banner, text="", font=S.font(11), text_color=S.TEXT_MUTED, anchor="w",
                                      justify="left")
        self.stop_note.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_XS, S.PAD_M))
        autowrap(self.stop_note, banner)

    def _build_cards(self):
        self.cards_grid = CardGrid(self.left, min_width=104, gap=S.PAD_S, default_columns=4)
        self.cards_grid.pack(fill="x", pady=(S.PAD_S, 0))
        self.cards = {}
        for key, title in (("elapsed", "Elapsed"), ("active", "Active workers"), ("completed", "Completed tasks"),
                           ("failed", "Failed tasks")):
            self.cards[key] = MetricCard(self.cards_grid, title, "-")
            self.cards_grid.add(self.cards[key])

    def _build_progress(self):
        card = ctk.CTkFrame(self.left, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=1,
                            border_color=S.BORDER)
        card.pack(fill="x", pady=(S.PAD_S, 0))
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_M, 0))
        head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(head, text="Progress", font=S.font(15, "bold"), text_color=S.TEXT, anchor="w").grid(
            row=0, column=0, sticky="w")
        self.percent_label = ctk.CTkLabel(head, text="-", font=S.font(20, "bold"), text_color=S.TEXT_MUTED,
                                          anchor="e")
        self.percent_label.grid(row=0, column=1, sticky="e")
        self.stage_label = ctk.CTkLabel(card, text="Waiting for an experiment.", font=S.font(12),
                                        text_color=S.TEXT, anchor="w", justify="left")
        self.stage_label.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_XS, 0))
        autowrap(self.stage_label, card)
        self.bar = ctk.CTkProgressBar(card, height=10, progress_color=S.ACCENT, fg_color=S.BG_INPUT)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=S.PAD_M, pady=S.PAD_S)
        self.detail_label = ctk.CTkLabel(card, text="", font=S.font(11), text_color=S.TEXT_MUTED, anchor="w",
                                         justify="left")
        self.detail_label.pack(fill="x", padx=S.PAD_M, pady=(0, S.PAD_M))
        autowrap(self.detail_label, card)

    def _build_error_box(self):
        self.error_box = ctk.CTkFrame(self.left, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=2,
                                      border_color=S.DANGER)
        self.error_title = ctk.CTkLabel(self.error_box, text="", font=S.font(13, "bold"), text_color=S.DANGER,
                                        anchor="w")
        self.error_title.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_S, 0))
        self.error_text = ctk.CTkLabel(self.error_box, text="", font=S.font(12), text_color=S.TEXT, anchor="w",
                                       justify="left")
        self.error_text.pack(fill="x", padx=S.PAD_M, pady=(0, S.PAD_S))
        autowrap(self.error_text, self.error_box)
        self._error_visible = False

    def _build_resources(self):
        card = Card(self.right, "Resources")
        card.pack(fill="x")
        self.resources = {}
        for key, title, color, maximum in (("cpu", "CPU (whole system)", S.ACCENT, 100),
                                           ("memory", "Memory (experiment + workers)", S.SUCCESS, None),
                                           ("workers", "Active workers (engine-reported)", S.WARNING, None)):
            row = ctk.CTkFrame(card.body, fg_color="transparent")
            row.pack(fill="x", pady=(0, S.PAD_S))
            head = ctk.CTkFrame(row, fg_color="transparent")
            head.pack(fill="x")
            head.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(head, text=title, font=S.font(11, "bold"), text_color=S.TEXT_MUTED, anchor="w").grid(
                row=0, column=0, sticky="w")
            value = ctk.CTkLabel(head, text=NA, font=S.font(13, "bold"), text_color=S.TEXT, anchor="e")
            value.grid(row=0, column=1, sticky="e")
            spark = Sparkline(row, color=color, maximum=maximum, height=46)
            spark.pack(fill="x", pady=(2, 0))
            note = ctk.CTkLabel(row, text="", font=S.font(10), text_color=S.TEXT_DISABLED, anchor="w")
            note.pack(fill="x")
            self.resources[key] = {"value": value, "spark": spark, "note": note}
        ctk.CTkLabel(card.body, text="CPU and memory: psutil, one sample per second.", font=S.font(10),
                     text_color=S.TEXT_DISABLED, anchor="w").pack(fill="x")

    def _build_runs(self):
        card = Card(self.right, "Runs this session")
        card.pack(fill="x", pady=(S.PAD_M, 0))
        counts = ctk.CTkFrame(card.body, fg_color="transparent")
        counts.pack(fill="x", pady=(0, S.PAD_S))
        self.count_labels = {}
        for key in ("running", "completed", "partial", "failed", "cancelled"):
            label = ctk.CTkLabel(counts, text="", font=S.font(11, "bold"), anchor="w")
            label.pack(side="left", padx=(0, S.PAD_S))
            self.count_labels[key] = label
        self.runs_table = DataTable(card.body, [
            Column("status", "Status", 92), Column("name", "Experiment", 130, stretch=True),
            Column("mode", "Mode", 92), Column("time", "Elapsed", 62, "e")],
            height=4, empty_text="No run in this session yet.")
        self.runs_table.pack(fill="x")

    def _build_log(self):
        bar = ctk.CTkFrame(self.log_card.body, fg_color="transparent")
        bar.pack(fill="x", pady=(0, S.PAD_XS))
        ctk.CTkButton(bar, text="Copy", width=64, height=26, font=S.font(11), fg_color=S.NEUTRAL_BTN,
                      hover_color=S.NEUTRAL_BTN_HOVER, command=self.copy_log).pack(side="right")
        ctk.CTkButton(bar, text="Clear", width=64, height=26, font=S.font(11), fg_color=S.NEUTRAL_BTN,
                      hover_color=S.NEUTRAL_BTN_HOVER, command=self.clear_log).pack(side="right", padx=S.PAD_XS)
        self.log = LogView(self.log_card.body)
        self.log.pack(fill="both", expand=True)
        self._flush_log(replay=True)

    # ================================================================== events
    def _on_event(self, payload):
        changed = self.model.apply(payload)
        if payload["event"] == Events.EXPERIMENT_STARTED:
            self.ctx.navigate(self.key)             # follow the run that was just started
        self._refresh(changed)
        self._sync_timer()

    def _resume_from_controller(self):
        """A run that began before this screen could hear its events (see GUI_INTEGRATION_GUIDE section 8)."""
        c = self.controller
        run_id = c.current_run_id
        if not (c.is_busy and run_id and run_id not in self.model.runs):
            return
        info = c.get_run_status(run_id)
        if info is None:
            return
        config = info["config"]
        stop = c.adapter.stop_support(config)
        changed = self.model.seed_from_controller(info, c.adapter.supports_progress(config.engine),
                                                  stop.supported, stop.note)
        self._refresh(changed)
        self._sync_timer()

    # ================================================================== actions
    def stop(self):
        result = self.controller.stop_experiment()
        self.ctx.notify(result.message, "info" if result.ok else "warning")
        if not result.ok:
            run = self.model.current
            self.model.add_log("warning", result.message, run.run_id if run else None)
            self._flush_log()
        return result

    def clear_log(self):
        self.model.clear_log()
        self.log.clear()

    def copy_log(self):
        text = self.log.text()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.ctx.notify("Log copied to the clipboard.", "info")

    # ================================================================== refresh
    def _refresh_all(self):
        self._refresh({"run", "progress", "resources", "runs", "log"})

    def _refresh(self, changed):
        run = self.model.current
        if "run" in changed:
            self._refresh_banner(run)
        if changed & {"run", "progress"}:
            self._refresh_cards(run)
            self._refresh_progress(run)
        if "resources" in changed:
            self._refresh_resources(run)
        if "runs" in changed:
            self._refresh_runs()
        if "log" in changed:
            self._flush_log()

    def _refresh_banner(self, run):
        if run is None:
            self.name_label.configure(text="No experiment yet")
            self.badge.set_status("idle")
            self.subtitle.configure(text="Start an experiment on Configure & Run to follow it here.")
            for fact in self.facts.values():
                fact.set(NA)
            self.stop_btn.configure(state="disabled", text="\u25a0  Stop")
            self.results_btn.configure(state="disabled")
            self.stop_note.configure(text="")
            return
        self.name_label.configure(text=run.display_name)
        self.badge.set_status(run.status)
        problem = run.engine_label + (f" \u00b7 {run.algorithm_label}" if run.algorithm_label else "")
        self.subtitle.configure(text=f"{problem}   \u00b7   run {run.run_id}")
        info = self._engines.get(run.engine_key)
        sequential = run.mode == "sequential"
        self.facts["mode"].set(MODE_LABELS.get(run.mode, run.mode or NA))
        self.facts["size"].set(fmt_int(run.data_size), run.size_label)
        self.facts["workers"].set("1 (sequential)" if sequential else fmt_int(run.n_workers))
        self.facts["chunk"].set(fmt_int(run.chunk_size) if run.chunk_size else "auto")
        self.facts["scheduling"].set("n/a" if sequential or (info and not info.supports_scheduling)
                                     else (run.scheduling or NA))
        reps = f"{run.repetition} of {run.repetitions}" if run.repetitions > 1 and run.is_active and run.has_progress \
            else str(run.repetitions)
        self.facts["repetitions"].set(reps)
        can_stop = run.status == "running" and run.supports_stop
        self.stop_btn.configure(state="normal" if can_stop else "disabled",
                                text="Stopping\u2026" if run.status == "stopping" else "\u25a0  Stop")
        self.results_btn.configure(state="normal" if run.is_terminal else "disabled")
        self.stop_note.configure(text=run.stop_note if run.is_active and not run.supports_stop else "")

    def _update_elapsed(self, run):
        if run is None or run.started_ts is None:
            self.cards["elapsed"].set_value("--:--.-", "")
            return
        text = fmt_duration(run.elapsed())
        self.cards["elapsed"].set_value(text, "final wall time" if run.is_terminal else "since start",
                                        S.TEXT if run.status != "failed" else S.DANGER)

    def _refresh_cards(self, run):
        self._update_elapsed(run)
        if run is None:
            self.cards["active"].set_value("-", "")
            self.cards["completed"].set_value("-", "")
            self.cards["failed"].set_value("-", "")
            self._set_fault_cards(None)
            return
        if run.active_workers is None:
            self.cards["active"].set_value(NA, "not reported by this engine", S.TEXT_MUTED)
        else:
            seen = f"{run.workers_seen} took part" if run.workers_seen is not None else "executing a task now"
            self.cards["active"].set_value(run.active_workers, seen, S.TEXT)
        if run.completed_tasks is None:
            self.cards["completed"].set_value(NA, "no task data from this engine", S.TEXT_MUTED)
            self.cards["failed"].set_value(NA, "no task data from this engine", S.TEXT_MUTED)
        else:
            of_total = f"of {run.total_tasks}" if run.total_tasks else ""
            pending = f" \u00b7 {run.pending_tasks} pending" if run.pending_tasks is not None else ""
            self.cards["completed"].set_value(run.completed_tasks, of_total + pending, S.SUCCESS)
            failed = run.failed_tasks or 0
            self.cards["failed"].set_value(failed, "task(s) reported failed" if failed else "none",
                                           S.DANGER if failed else S.TEXT)
        self._set_fault_cards(run)

    def _set_fault_cards(self, run):
        wanted = {}
        if run is not None:
            if run.worker_failures is not None:
                wanted["worker_failures"] = ("Worker failures", run.worker_failures, "detected by the engine")
            if run.retried_tasks is not None:
                wanted["retried_tasks"] = ("Re-scheduled tasks", run.retried_tasks, "re-run after a failure")
        for key in list(self._fault_cards):
            if key not in wanted:
                self.cards_grid.remove(self._fault_cards.pop(key))
        for key, (title, value, sub) in wanted.items():
            if key not in self._fault_cards:
                self._fault_cards[key] = MetricCard(self.cards_grid, title)
                self.cards_grid.add(self._fault_cards[key])
            self._fault_cards[key].set_value(value, sub, S.WARNING if value else S.TEXT)

    def _set_bar_mode(self, indeterminate):
        if indeterminate and not self._bar_indeterminate:
            self.bar.configure(mode="indeterminate")
            self.bar.start()
        elif not indeterminate and self._bar_indeterminate:
            self.bar.stop()
            self.bar.configure(mode="determinate")
        self._bar_indeterminate = indeterminate

    def _refresh_progress(self, run):
        if run is None:
            self._set_bar_mode(False)
            self.bar.configure(progress_color=S.ACCENT)
            self.bar.set(0)
            self.percent_label.configure(text="-", text_color=S.TEXT_MUTED)
            self.stage_label.configure(text="Waiting for an experiment.")
            self.detail_label.configure(text="")
            self._set_error(None)
            return
        self.stage_label.configure(text=run.stage)
        known = f"{run.progress * 100:.0f}%" if run.has_progress else None
        if run.is_active:
            self.bar.configure(progress_color=S.WARNING if run.status == "stopping" else S.ACCENT)
            if run.supports_progress and run.has_progress:
                self._set_bar_mode(False)
                self.bar.set(run.progress)
                self.percent_label.configure(text=known, text_color=S.TEXT)
                parts = []
                if run.completed_tasks is not None:
                    parts.append(f"{run.completed_tasks}/{run.total_tasks or '?'} tasks completed")
                if run.failed_tasks:
                    parts.append(f"{run.failed_tasks} failed")
                if run.pending_tasks is not None:
                    parts.append(f"{run.pending_tasks} pending")
                if run.repetitions > 1:
                    parts.append(f"repetition {run.repetition} of {run.repetitions}")
                self.detail_label.configure(text=" \u00b7 ".join(parts))
            else:
                self._set_bar_mode(True)
                self.percent_label.configure(text="Running" if run.status == "running" else status_style(run.status)[0],
                                             text_color=S.TEXT_MUTED)
                self.detail_label.configure(
                    text="Progress percentage is not available: this engine does not report granular progress. "
                         "The status and elapsed time above are real." if not run.supports_progress else
                         "Waiting for the engine's first progress report.")
        else:
            self._set_bar_mode(False)
            color = {"completed": S.SUCCESS, "partial": S.WARNING, "failed": S.DANGER,
                     "cancelled": S.WARNING}.get(run.status, S.ACCENT)
            self.bar.configure(progress_color=color)
            label, _c, icon = status_style(run.status)
            if run.status == "completed":
                self.bar.set(1.0)
                self.percent_label.configure(text="100%" if run.supports_progress else "Done", text_color=color)
            else:
                self.bar.set(run.progress or 0.0)
                self.percent_label.configure(text=f"{icon} {label}", text_color=color)
            self.detail_label.configure(text=self._final_detail(run))
        self._set_error(run)

    @staticmethod
    def _final_detail(run):
        wall = f"{run.wall_time:.2f}s" if run.wall_time is not None else fmt_duration(run.elapsed())
        parts = [f"wall time {wall}"]
        if run.experiment_id:
            parts.append(f"stored as {run.experiment_id}")
        if run.completed_tasks is not None:
            parts.append(f"{run.completed_tasks}/{run.total_tasks or '?'} tasks completed, "
                         f"{run.failed_tasks or 0} failed (last report)")
        if run.experiment_id:
            parts.append("open Results for the full numbers")
        return " \u00b7 ".join(parts)

    def _set_error(self, run):
        show = run is not None and run.status in ("failed", "partial") and bool(run.error)
        if show:
            failed = run.status == "failed"
            self.error_title.configure(text="Experiment failed" if failed else "Experiment finished with errors",
                                       text_color=S.DANGER if failed else S.WARNING)
            self.error_box.configure(border_color=S.DANGER if failed else S.WARNING)
            self.error_text.configure(text=f"{run.error}\nThe full traceback / details are in the log below."
                                      if run.traceback else str(run.error))
        if show and not self._error_visible:
            self.error_box.pack(fill="x", pady=(S.PAD_S, 0))
        elif not show and self._error_visible:
            self.error_box.pack_forget()
        self._error_visible = show

    def _refresh_resources(self, run):
        cpu = list(run.cpu) if run else []
        mem = list(run.process_mem) if run else []
        act = list(run.active_series) if run else []
        r = self.resources
        r["cpu"]["spark"].set_values(cpu)
        r["cpu"]["value"].configure(text=f"{cpu[-1]:.0f}%" if cpu else NA)
        r["cpu"]["note"].configure(text="" if cpu else "waiting for the first sample")
        r["memory"]["spark"].set_values(mem)
        r["memory"]["value"].configure(text=fmt_mb(mem[-1]) if mem else NA)
        sys_mem = run.system_mem_percent if run else None
        r["memory"]["note"].configure(text=(f"system RAM in use: {sys_mem:.0f}%" if sys_mem is not None
                                            else "waiting for the first sample"))
        r["workers"]["spark"].set_values(act)
        r["workers"]["value"].configure(text=str(int(act[-1])) if act else NA)
        r["workers"]["note"].configure(text="" if act else ("not reported by this engine"
                                                            if run and not run.supports_progress else ""))

    def _refresh_runs(self):
        now = time.time()
        rows = []
        for run in reversed(self.model.runs_in_order()):
            label, _color, icon = status_style(run.status)
            rows.append(TableRow(run.run_id, (f"{icon} {label}", run.display_name,
                                              MODE_LABELS.get(run.mode, run.mode), fmt_duration(run.elapsed(now))),
                                 tag=run.status if run.status != "created" else None))
        self.runs_table.set_rows(rows)
        counts = self.model.counts()
        for key, label in self.count_labels.items():
            text, color, icon = status_style(key)
            n = counts[key]
            label.configure(text=f"{icon} {n} {text.lower()}", text_color=color if n else S.TEXT_DISABLED)

    def _flush_log(self, replay=False):
        entries = self.model.log if replay else self.model.take_new_log()
        for entry in entries:
            self.log.append(time.strftime("%H:%M:%S", time.localtime(entry.ts)), entry.level, entry.text)
        if replay:
            self.model.take_new_log()

    # ================================================================== elapsed clock
    def _sync_timer(self):
        run = self.model.current
        if run is not None and run.is_active and self._tick_job is None:
            self._tick_job = self.after(TICK_MS, self._tick)

    def _tick(self):
        self._tick_job = None
        run = self.model.current
        if run is None or not run.is_active:
            return
        self._update_elapsed(run)
        self._ticks += 1
        if self._ticks % RUNS_REFRESH_EVERY == 0:
            self._refresh_runs()
        self._tick_job = self.after(TICK_MS, self._tick)

    # ================================================================== lifecycle
    def on_show(self):
        self._resume_from_controller()
        self._refresh_all()
        self._sync_timer()

    def destroy(self):
        if self._tick_job is not None:
            try:
                self.after_cancel(self._tick_job)
            except (TclError, ValueError):
                pass
            self._tick_job = None
        super().destroy()