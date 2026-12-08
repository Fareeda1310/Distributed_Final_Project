"""Screen 3 - Results.

Three tabs, built entirely on top of ``services/results_model.py`` (no business logic here, only Tk):

* History     - every stored experiment, filterable, with checkboxes feeding the Comparison scope.
* Details     - one experiment: banner, fact cards, fault events, per-repetition chart and table.
* Comparison  - ``adapter.compare()`` grouped by (engine, data size), with speedup / efficiency charts
                when a sequential baseline exists, and a plain-language reason when it does not.

Honesty rules (see ``results_model.py`` and ``GUI_INTEGRATION_GUIDE.md`` section 6): every number comes
from a stored experiment or from ``performance.analysis.build_comparison``. Nothing is computed here.

Threading: history / a single experiment / ``compare()`` / exports all touch disk (and, for compare,
pandas) and can be slow with a large history, so they all run through
``services/background.run_in_background`` - never inside an EventBus subscriber callback.
"""

import os
import time
from tkinter import filedialog

import customtkinter as ctk

from .. import styles as S
from ..adapters.experiment_manager_adapter import AdapterError, MODE_LABELS  # noqa: F401 (AdapterError re-raised)
from ..components.data_table import Column, DataTable, TableRow
from ..components.form_fields import Card
from ..components.layout import CardGrid, autowrap
from ..components.metric_card import MetricCard
from ..components.status_badge import StatusBadge, status_style
from ..services import results_model as RM
from ..services.background import run_in_background
from ..services.event_bus import Events
from ..services.formatting import NA, fmt_int, is_number, fmt_mb, fmt_percent, fmt_ratio, fmt_seconds, fmt_text
from .base_screen import BaseScreen

ENGINE_ALL = "__all__"


class ResultsScreen(BaseScreen):
    key = "results"
    title = "Results"

    def __init__(self, master, ctx):
        super().__init__(master, ctx)
        self.controller = ctx.controller
        self.engines = {e.key: e for e in self.controller.list_engines()}

        self._history = []          # last loaded rows (controller.get_history())
        self._filtered = []
        self._current_id = None     # experiment shown in Details
        self._comparison = None     # last ComparisonView
        self._selected_ids = []     # last "Selected in History" snapshot for the Comparison scope
        self._busy_jobs = []        # BackgroundJob handles, cancelled on destroy

        self.header("Results", "Every value below is read from a stored experiment "
                               "(results/experiments/<id>.json) or from the analysis module's "
                               "speedup / efficiency computation. Nothing here is estimated.")

        self.tabs = ctk.CTkTabview(self, fg_color=S.BG_CARD, segmented_button_fg_color=S.BG_INPUT,
                                   segmented_button_selected_color=S.ACCENT,
                                   segmented_button_selected_hover_color=S.ACCENT_HOVER,
                                   text_color=S.TEXT)
        self.tabs.pack(fill="both", expand=True, padx=S.PAD_L, pady=(0, S.PAD_L))
        self.tab_history = self.tabs.add("History")
        self.tab_details = self.tabs.add("Details")
        self.tab_comparison = self.tabs.add("Comparison")

        self._build_history_tab()
        self._build_details_tab()
        self._build_comparison_tab()

        for event in (Events.EXPERIMENT_COMPLETED, Events.EXPERIMENT_FAILED, Events.EXPERIMENT_STOPPED):
            self.subscribe(event, self._on_experiment_finished)

        self.refresh_history()

    # ================================================================== lifecycle
    def on_show(self):
        self.refresh_history()

    def destroy(self):
        for job in self._busy_jobs:
            job.cancel()
        super().destroy()

    def _track(self, job):
        self._busy_jobs = [j for j in self._busy_jobs if not j.finished] + [job]
        return job

    # ================================================================== shared helpers
    def _engine_display(self, raw_engine):
        """'graph/pagerank' (history row) or 'graph_pagerank' (record engine) -> 'Graph Analytics - PageRank'."""
        raw = raw_engine or ""
        if "/" in raw:
            key, algo = raw.split("/", 1)
            return RM.engine_label(key, algo, self.engines)
        return RM.record_engine_label(raw, self.engines)

    def _notify_error(self, prefix, exc):
        self.ctx.notify(f"{prefix}: {exc}", "error")

    # ================================================================== HISTORY TAB
    def _build_history_tab(self):
        root = self.tab_history
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)

        filters = ctk.CTkFrame(root, fg_color="transparent")
        filters.grid(row=0, column=0, sticky="ew", pady=(S.PAD_S, S.PAD_S))
        ctk.CTkLabel(filters, text="Engine", font=S.font(11), text_color=S.TEXT_MUTED).pack(side="left")
        engine_values = ["All engines"] + [e.label for e in self.engines.values()]
        self._engine_filter_map = {"All engines": None}
        for e in self.engines.values():
            self._engine_filter_map[e.label] = e.key
        self.engine_menu = ctk.CTkOptionMenu(filters, values=engine_values, width=170,
                                             command=lambda _v: self._apply_filters())
        self.engine_menu.pack(side="left", padx=(S.PAD_XS, S.PAD_M))

        ctk.CTkLabel(filters, text="Status", font=S.font(11), text_color=S.TEXT_MUTED).pack(side="left")
        self._status_filter_map = {label: value for label, value in RM.STATUS_FILTERS}
        self.status_menu = ctk.CTkOptionMenu(filters, values=[label for label, _ in RM.STATUS_FILTERS], width=140,
                                             command=lambda _v: self._apply_filters())
        self.status_menu.pack(side="left", padx=(S.PAD_XS, S.PAD_M))

        self.search_var = ctk.StringVar()
        search = ctk.CTkEntry(filters, textvariable=self.search_var, placeholder_text="Search id / name...",
                              width=180, fg_color=S.BG_INPUT, border_color=S.BORDER)
        search.pack(side="left", padx=(0, S.PAD_M))
        self.search_var.trace_add("write", lambda *_: self._apply_filters())

        ctk.CTkButton(filters, text="\u21bb Refresh", width=96, height=30, font=S.font(12),
                     fg_color=S.NEUTRAL_BTN, hover_color=S.NEUTRAL_BTN_HOVER,
                     command=self.refresh_history).pack(side="right")

        self.history_table = DataTable(root, [
            Column("status", "Status", 100), Column("name", "Experiment", 160, stretch=True),
            Column("engine", "Engine", 170, stretch=True), Column("mode", "Mode", 110),
            Column("workers", "Workers", 70, "e"), Column("size", "Size", 90, "e"),
            Column("avg_time", "Avg time", 90, "e"), Column("created", "Created", 130)],
            height=10, empty_text="No experiments yet. Run one from Configure & Run.", checkbox=True,
            on_select=self._open_details)
        self.history_table.grid(row=1, column=0, sticky="nsew")

        actions = ctk.CTkFrame(root, fg_color="transparent")
        actions.grid(row=2, column=0, sticky="ew", pady=(S.PAD_S, 0))
        self.history_summary = ctk.CTkLabel(actions, text="", font=S.font(11), text_color=S.TEXT_MUTED, anchor="w")
        self.history_summary.pack(side="left")
        ctk.CTkButton(actions, text="Compare selected \u25b8", width=150, height=30, font=S.font(12, "bold"),
                     fg_color=S.ACCENT, hover_color=S.ACCENT_HOVER,
                     command=self._compare_selected).pack(side="right")
        ctk.CTkButton(actions, text="Export PDF\u2026", width=110, height=30, font=S.font(12),
                     fg_color=S.NEUTRAL_BTN, hover_color=S.NEUTRAL_BTN_HOVER,
                     command=lambda: self._export("pdf", scope="history")).pack(side="right", padx=S.PAD_XS)
        ctk.CTkButton(actions, text="Export CSV\u2026", width=110, height=30, font=S.font(12),
                     fg_color=S.NEUTRAL_BTN, hover_color=S.NEUTRAL_BTN_HOVER,
                     command=lambda: self._export("csv", scope="history")).pack(side="right", padx=S.PAD_XS)

    def refresh_history(self):
        def work():
            return self.controller.get_history()

        def done(rows):
            self._history = rows or []
            self._apply_filters()
            self._populate_detail_menu()

        def fail(exc):
            self._history = []
            self._apply_filters()
            self._populate_detail_menu()
            self._notify_error("Could not load the experiment history", exc)

        self._track(run_in_background(self, work, done, fail))

    def _apply_filters(self):
        engine_key = self._engine_filter_map.get(self.engine_menu.get())
        status = self._status_filter_map.get(self.status_menu.get())
        rows = RM.filter_history(self._history, engine_key=engine_key, status=status, text=self.search_var.get())
        self._filtered = rows
        table_rows = []
        for row in rows:
            label, _color, icon = status_style(row.get("status"))
            table_rows.append(TableRow(row["id"], (
                f"{icon} {label}", fmt_text(row.get("name") or row["id"]), self._engine_display(row.get("engine")),
                MODE_LABELS.get(row.get("mode"), row.get("mode") or NA), fmt_int(row.get("n_workers")),
                fmt_int(row.get("data_size")), fmt_seconds(row.get("avg_time")), RM.short_date(row.get("created_at"))),
                tag=row.get("status"), detail=row["id"]))
        self.history_table.set_rows(table_rows)
        total = len(self._history)
        shown = len(rows)
        self.history_summary.configure(
            text=f"{shown} of {total} experiment(s) shown." if total else "No experiments stored yet.")

    def _open_details(self, experiment_id):
        self._current_id = experiment_id
        self.tabs.set("Details")
        self._populate_detail_menu()
        self._load_details(experiment_id)

    def _compare_selected(self):
        checked = self.history_table.checked_keys()
        if not checked:
            self.ctx.notify("Check one or more rows in History first (or use 'All saved experiments').",
                            "warning")
            self.tabs.set("Comparison")
            return
        self._selected_ids = list(checked)
        self.scope_menu.set(RM.SCOPE_LABELS[RM.SCOPE_SELECTED])
        self.tabs.set("Comparison")
        self._run_comparison()

    # ================================================================== DETAILS TAB
    def _build_details_tab(self):
        root = self.tab_details
        picker = ctk.CTkFrame(root, fg_color="transparent")
        picker.pack(fill="x", pady=(S.PAD_S, S.PAD_S))
        ctk.CTkLabel(picker, text="Experiment", font=S.font(11), text_color=S.TEXT_MUTED).pack(side="left")
        self._detail_options = {}        # label -> id
        self.detail_menu = ctk.CTkOptionMenu(picker, values=["No experiments yet"], width=360,
                                             command=self._on_detail_pick)
        self.detail_menu.pack(side="left", padx=(S.PAD_XS, S.PAD_M))
        ctk.CTkButton(picker, text="\u21bb Refresh", width=96, height=30, font=S.font(12), fg_color=S.NEUTRAL_BTN,
                     hover_color=S.NEUTRAL_BTN_HOVER, command=lambda: self._load_details(self._current_id)
                     ).pack(side="left")

        self.details_scroll = ctk.CTkScrollableFrame(root, fg_color="transparent")
        self.details_scroll.pack(fill="both", expand=True)
        self._render_details_empty("Select an experiment above, or run one from Configure & Run.")

    def _populate_detail_menu(self):
        options = {}
        for row in self._history:
            label, _c, icon = status_style(row.get("status"))
            text = f"{icon} {fmt_text(row.get('name') or row['id'])} \u00b7 {RM.short_date(row.get('created_at'))}"
            options[text] = row["id"]
        self._detail_options = options
        values = list(options) or ["No experiments yet"]
        self.detail_menu.configure(values=values)
        if self._current_id in options.values():
            label = next(k for k, v in options.items() if v == self._current_id)
            self.detail_menu.set(label)

    def _on_detail_pick(self, label):
        experiment_id = self._detail_options.get(label)
        if experiment_id:
            self._current_id = experiment_id
            self._load_details(experiment_id)

    def _clear_details(self):
        for widget in self.details_scroll.winfo_children():
            widget.destroy()

    def _render_details_empty(self, message):
        self._clear_details()
        ctk.CTkLabel(self.details_scroll, text=message, font=S.font(13), text_color=S.TEXT_MUTED,
                    anchor="w").pack(fill="x", pady=S.PAD_L)

    def _load_details(self, experiment_id):
        if not experiment_id:
            self._render_details_empty("Select an experiment above, or run one from Configure & Run.")
            return
        self._render_details_empty("Loading\u2026")

        def work():
            return self.controller.get_result(experiment_id)

        def done(exp):
            if exp is None:
                self._render_details_empty(
                    f"Experiment {experiment_id!r} could not be found (it may have been deleted).")
                return
            self._render_details(exp)

        def fail(exc):
            self._render_details_empty(f"Could not read this experiment: {exc}")

        self._track(run_in_background(self, work, done, fail))

    def _render_details(self, exp):
        self._clear_details()
        summary = RM.summarize_experiment(exp)
        root = self.details_scroll

        banner = Card(root, summary.name or summary.id)
        banner.pack(fill="x")
        top = ctk.CTkFrame(banner.body, fg_color="transparent")
        top.pack(fill="x")
        StatusBadge(top, summary.status).pack(side="left")
        engine_full = summary.engine_key + (f"/{summary.algorithm}" if summary.algorithm else "")
        subtitle = (f"{self._engine_display(engine_full)}   \u00b7   "
                    f"{RM.config_label(summary.mode, summary.n_workers, summary.scheduling, summary.chunk_size, True, True)}"
                    f"   \u00b7   created {RM.short_date(summary.created_at)}   \u00b7   id {summary.id}")
        label = ctk.CTkLabel(banner.body, text=subtitle, font=S.font(12), text_color=S.TEXT_MUTED, anchor="w",
                             justify="left")
        label.pack(fill="x", pady=(S.PAD_XS, 0))
        autowrap(label, banner)

        if summary.status in ("failed", "partial") and summary.error:
            err = ctk.CTkFrame(banner.body, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=2,
                               border_color=S.DANGER if summary.status == "failed" else S.WARNING)
            err.pack(fill="x", pady=(S.PAD_S, 0))
            ctk.CTkLabel(err, text="Experiment failed" if summary.status == "failed" else
                        "Experiment finished with errors", font=S.font(13, "bold"),
                        text_color=S.DANGER if summary.status == "failed" else S.WARNING, anchor="w").pack(
                fill="x", padx=S.PAD_M, pady=(S.PAD_S, 0))
            msg = ctk.CTkLabel(err, text=str(summary.error), font=S.font(12), text_color=S.TEXT, anchor="w",
                               justify="left")
            msg.pack(fill="x", padx=S.PAD_M, pady=(0, S.PAD_S))
            autowrap(msg, err)
        if not summary.has_records:
            ctk.CTkLabel(banner.body, text="No completed repetitions were recorded for this experiment.",
                        font=S.font(12), text_color=S.TEXT_MUTED, anchor="w").pack(fill="x", pady=(S.PAD_S, 0))

        # ---- fact cards (only metrics this engine actually recorded)
        grid = CardGrid(root, min_width=140, gap=S.PAD_S, default_columns=4)
        grid.pack(fill="x", pady=(S.PAD_M, 0))
        facts = [
            ("Wall time", fmt_seconds(summary.wall_time), None),
            ("Execution time (median)", fmt_seconds(summary.exec_median),
             f"min {fmt_seconds(summary.exec_min)} \u00b7 max {fmt_seconds(summary.exec_max)}"
             if summary.exec_min is not None else None),
            ("Startup time (median)", fmt_seconds(summary.startup_median), None),
            ("Peak memory", fmt_mb(summary.peak_memory_mb), None),
            ("Avg CPU", fmt_percent(summary.avg_cpu_percent), None),
            ("Peak CPU", fmt_percent(summary.peak_cpu_percent), None),
            ("Completed tasks", fmt_int(summary.completed_tasks), None),
            ("Failed tasks", fmt_int(summary.failed_tasks), None),
            ("Communication overhead", fmt_seconds(summary.communication_overhead),
             (fmt_percent(summary.overhead_fraction, already_percent=False) + " of wall time")
             if summary.overhead_fraction is not None else None),
            ("Load imbalance", fmt_ratio(summary.load_imbalance), "1.0 = perfectly balanced"),
            ("Repetitions recorded", str(summary.n_records), None),
        ]
        any_card = False
        for title, value, sub in facts:
            if value == NA and sub is None:
                continue
            any_card = True
            card = MetricCard(grid, title, value, sub or "")
            grid.add(card)
        if not any_card:
            ctk.CTkLabel(root, text="This engine did not record any measured metrics for this run.",
                        font=S.font(12), text_color=S.TEXT_MUTED).pack(fill="x", pady=S.PAD_S)

        if summary.fault_injected or summary.fault_events:
            fault_card = Card(root, "Fault events", "Reported by the engine itself; nothing synthesized.")
            fault_card.pack(fill="x", pady=(S.PAD_M, 0))
            if summary.fault_events:
                for event in summary.fault_events[:25]:
                    ctk.CTkLabel(fault_card.body, text=f"\u2022 {RM.describe_fault_event(event)}", font=S.font(11),
                                text_color=S.TEXT_MUTED, anchor="w", justify="left", wraplength=640).pack(
                        fill="x", pady=1)
                if len(summary.fault_events) > 25:
                    ctk.CTkLabel(fault_card.body, text=f"... and {len(summary.fault_events) - 25} more.",
                                font=S.font(11), text_color=S.TEXT_DISABLED, anchor="w").pack(fill="x")
            else:
                ctk.CTkLabel(fault_card.body, text="Fault injection was enabled but the engine reported no "
                                                   "events.", font=S.font(11), text_color=S.TEXT_MUTED,
                            anchor="w").pack(fill="x")

        # ---- per-repetition chart + table
        series = RM.repetition_series(exp)
        if len(series) > 1:
            chart_card = Card(root, "Execution time per repetition")
            chart_card.pack(fill="x", pady=(S.PAD_M, 0))
            _embed_line_chart(chart_card.body, {
                "execution time": [(p["rep"], p["execution_time"]) for p in series if p["execution_time"] is not None],
                "startup time": [(p["rep"], p["startup_time"]) for p in series if p["startup_time"] is not None]},
                xlabel="repetition", ylabel="seconds", height=2.1)

        _worker_timeline(root, exp)

        util = RM.worker_utilization(exp)
        if util:
            util_card = Card(root, "Worker utilisation (mean over repetitions)")
            util_card.pack(fill="x", pady=(S.PAD_M, 0))
            _embed_bar_chart(util_card.body, list(util.keys()), list(util.values()), ylabel="utilisation",
                             as_percent=True, height=2.1)

        rows = RM.record_rows(exp)
        if rows:
            table_card = Card(root, "Repetitions")
            table_card.pack(fill="x", pady=(S.PAD_M, 0))
            table = DataTable(table_card.body, [
                Column("rep", "Rep", 50, "e"), Column("mode", "Mode", 100), Column("workers", "Workers", 70, "e"),
                Column("chunk", "Chunk", 90, "e"), Column("tasks", "Tasks", 70, "e"),
                Column("exec", "Exec time", 90, "e"), Column("startup", "Startup", 80, "e"),
                Column("mem", "Peak mem", 90, "e"), Column("cpu", "Avg CPU", 80, "e"),
                Column("status", "Status", 90), Column("failed", "Failed", 70, "e")],
                height=min(8, max(2, len(rows))), selectable=False, empty_text="No repetitions.")
            trows = []
            for r in rows:
                label_, _c, icon = status_style(r.get("status") or "completed")
                trows.append(TableRow(r["rep"], (
                    r["rep"], MODE_LABELS.get(r.get("mode"), r.get("mode") or NA), fmt_int(r.get("n_workers")),
                    fmt_int(r.get("chunk_size")) if r.get("chunk_size") else "auto", fmt_int(r.get("n_tasks")),
                    fmt_seconds(r.get("execution_time")), fmt_seconds(r.get("startup_time")),
                    fmt_mb(r.get("peak_memory_mb")), fmt_percent(r.get("avg_cpu_percent")),
                    f"{icon} {label_}", fmt_int(r.get("failed_tasks")) if r.get("failed_tasks") else "0")))
            table.set_rows(trows)
            table.pack(fill="x")

    # ================================================================== COMPARISON TAB
    def _build_comparison_tab(self):
        root = self.tab_comparison
        bar = ctk.CTkFrame(root, fg_color="transparent")
        bar.pack(fill="x", pady=(S.PAD_S, S.PAD_S))
        ctk.CTkLabel(bar, text="Scope", font=S.font(11), text_color=S.TEXT_MUTED).pack(side="left")
        self.scope_menu = ctk.CTkOptionMenu(bar, values=list(RM.SCOPE_LABELS.values()), width=190)
        self.scope_menu.set(RM.SCOPE_LABELS[RM.SCOPE_ALL])
        self.scope_menu.pack(side="left", padx=(S.PAD_XS, S.PAD_M))
        ctk.CTkButton(bar, text="Compare", width=100, height=30, font=S.font(12, "bold"), fg_color=S.ACCENT,
                     hover_color=S.ACCENT_HOVER, command=self._run_comparison).pack(side="left")
        ctk.CTkButton(bar, text="Export PDF\u2026", width=110, height=30, font=S.font(12), fg_color=S.NEUTRAL_BTN,
                     hover_color=S.NEUTRAL_BTN_HOVER,
                     command=lambda: self._export("pdf", scope="comparison")).pack(side="right", padx=S.PAD_XS)
        ctk.CTkButton(bar, text="Export CSV\u2026", width=110, height=30, font=S.font(12), fg_color=S.NEUTRAL_BTN,
                     hover_color=S.NEUTRAL_BTN_HOVER,
                     command=lambda: self._export("csv", scope="comparison")).pack(side="right", padx=S.PAD_XS)

        self.comparison_status = ctk.CTkLabel(root, text="", font=S.font(12), text_color=S.TEXT_MUTED, anchor="w")
        self.comparison_status.pack(fill="x")
        self.comparison_scroll = ctk.CTkScrollableFrame(root, fg_color="transparent")
        self.comparison_scroll.pack(fill="both", expand=True, pady=(S.PAD_S, 0))
        self._render_comparison_empty("Choose a scope and press Compare.")

    def _render_comparison_empty(self, message):
        for widget in self.comparison_scroll.winfo_children():
            widget.destroy()
        ctk.CTkLabel(self.comparison_scroll, text=message, font=S.font(13), text_color=S.TEXT_MUTED,
                    anchor="w").pack(fill="x", pady=S.PAD_L)

    def _scope_value(self):
        label = self.scope_menu.get()
        return next((k for k, v in RM.SCOPE_LABELS.items() if v == label), RM.SCOPE_ALL)

    def _run_comparison(self):
        scope = self._scope_value()
        self.comparison_status.configure(text="Comparing\u2026")
        self._render_comparison_empty("Comparing\u2026")
        history_snapshot = list(self._history)
        selected_snapshot = list(self._selected_ids)

        def work():
            if scope == RM.SCOPE_SESSION:
                session_ids = list(getattr(self.controller.adapter.manager, "session_ids", []))
                ids = RM.scope_ids(scope, history_snapshot, session_ids, selected_snapshot)
            elif scope == RM.SCOPE_SELECTED:
                ids = RM.scope_ids(scope, history_snapshot, [], selected_snapshot)
            else:
                ids = RM.scope_ids(scope, history_snapshot, [], [])
            df = self.controller.adapter.compare(ids if ids else [])
            return RM.build_comparison_view(df, self.engines, scope=scope, ids=ids)

        def done(view):
            self._comparison = view
            self._render_comparison(view)

        def fail(exc):
            self._comparison = None
            self._render_comparison_empty(f"Could not compute the comparison: {exc}")
            self.comparison_status.configure(text="")

        self._track(run_in_background(self, work, done, fail))

    def _render_comparison(self, view):
        for widget in self.comparison_scroll.winfo_children():
            widget.destroy()
        if view.n_experiments == 0 and not view.ids:
            self._render_comparison_empty("Nothing to compare for this scope yet.")
            self.comparison_status.configure(text="")
            return
        excluded_note = f" ({view.excluded} record(s) excluded: not completed, failed, or fault-injected)" \
            if view.excluded else ""
        self.comparison_status.configure(
            text=f"{len(view.ids)} experiment(s) in scope, {view.n_rows} configuration row(s){excluded_note}.")
        if not view.groups:
            self._render_comparison_empty("No clean (completed, non-fault-injected) runs were found for this "
                                          "scope, so there is nothing to compare.")
            return
        for group in view.groups:
            self._render_group(group)

    def _render_group(self, group):
        card = Card(self.comparison_scroll, group.label)
        card.pack(fill="x", pady=(0, S.PAD_M))
        show_sched, show_chunk = RM.group_axis_options(group)
        table = DataTable(card.body, [
            Column("config", "Configuration", 220, stretch=True), Column("exec", "Exec time (median)", 130, "e"),
            Column("speedup", "Speedup", 90, "e"), Column("efficiency", "Efficiency", 90, "e"),
            Column("mem", "Peak mem", 100, "e"), Column("cpu", "Avg CPU", 90, "e")],
            height=min(6, max(1, len(group.rows))), selectable=False, empty_text="No rows.")
        rows = []
        for i, r in enumerate(group.rows):
            name = RM.config_label(r["mode"], r["n_workers"], r["scheduling"], r["chunk_size"], show_sched,
                                   show_chunk)
            rows.append(TableRow(i, (
                name, fmt_seconds(r["execution_time"]), fmt_ratio(r["speedup"]),
                fmt_percent(r["efficiency"], already_percent=False), fmt_mb(r["peak_memory_mb"]),
                fmt_percent(r["avg_cpu_percent"])), tag=None))
        table.set_rows(rows)
        table.pack(fill="x")

        done = [r for r in group.rows if r["execution_time"] is not None]
        if done:
            ctk.CTkLabel(card.body, text="Execution time by configuration (s)", font=S.font(11, "bold")).pack(anchor="w")
            _embed_bar_chart(card.body, [RM.short_config_label(r["mode"], r["n_workers"], r["scheduling"], r["chunk_size"],
                                                               show_sched, show_chunk) for r in done],
                             [r["execution_time"] for r in done], ylabel="seconds", height=2.6)
        by_chunk = {}
        for r in done:
            if is_number(r["chunk_size"]) and r["mode"] != "sequential":
                by_chunk.setdefault(f'{MODE_LABELS.get(r["mode"], r["mode"])} x{r["n_workers"]} {r["scheduling"]}',
                                    []).append((int(r["chunk_size"]), r["execution_time"]))
        by_chunk = {k: sorted(v) for k, v in by_chunk.items() if len({c for c, _t in v}) >= 2}
        ctk.CTkLabel(card.body, text="Effect of chunk size on total execution time", font=S.font(11, "bold")).pack(
            anchor="w", pady=(S.PAD_S, 0))
        if by_chunk:
            _embed_line_chart(card.body, by_chunk, xlabel="chunk size", ylabel="seconds", height=2.2)
        else:
            ctk.CTkLabel(card.body, text="Run the same configuration with at least two different chunk sizes "
                                         "to see this chart.", font=S.font(11), text_color=S.TEXT_DISABLED,
                         anchor="w", justify="left", wraplength=620).pack(fill="x", pady=S.PAD_S)

        if group.has_speedup:
            charts = ctk.CTkFrame(card.body, fg_color="transparent")
            charts.pack(fill="x", pady=(S.PAD_S, 0))
            charts.grid_columnconfigure((0, 1), weight=1)
            left = ctk.CTkFrame(charts, fg_color="transparent")
            left.grid(row=0, column=0, sticky="ew", padx=(0, S.PAD_S))
            ctk.CTkLabel(left, text="Speedup vs workers", font=S.font(11, "bold"),
                        text_color=S.TEXT_MUTED).pack(anchor="w")
            _embed_line_chart(left, RM.speedup_series(group), xlabel="workers", ylabel="speedup", height=2.0,
                              ideal=True)
            right = ctk.CTkFrame(charts, fg_color="transparent")
            right.grid(row=0, column=1, sticky="ew", padx=(S.PAD_S, 0))
            ctk.CTkLabel(right, text="Efficiency vs workers", font=S.font(11, "bold"),
                        text_color=S.TEXT_MUTED).pack(anchor="w")
            _embed_line_chart(right, RM.efficiency_series(group), xlabel="workers", ylabel="efficiency", height=2.0)
        else:
            ctk.CTkLabel(card.body, text=group.speedup_unavailable_reason(), font=S.font(11),
                        text_color=S.TEXT_MUTED, anchor="w", justify="left", wraplength=620).pack(
                fill="x", pady=(S.PAD_S, 0))

    # ================================================================== export (History & Comparison tabs)
    def _export(self, kind, scope):
        if scope == "history":
            checked = self.history_table.checked_keys()
            ids = list(checked) if checked else [r["id"] for r in self._filtered]
            if not ids:
                self.ctx.notify("There is nothing to export yet.", "warning")
                return
        else:
            if self._comparison is None or not self._comparison.ids:
                self.ctx.notify("Run a comparison first.", "warning")
                return
            ids = list(self._comparison.ids)

        ext = ".csv" if kind == "csv" else ".pdf"
        filetypes = [("CSV files", "*.csv")] if kind == "csv" else [("PDF files", "*.pdf")]
        path = filedialog.asksaveasfilename(title=f"Export {kind.upper()}", defaultextension=ext,
                                            filetypes=filetypes,
                                            initialfile=f"experiments_{time.strftime('%Y%m%d_%H%M%S')}{ext}")
        if not path:
            return

        if kind == "pdf":
            # On the UI thread, before the worker starts: import reportlab and collect pending garbage here. The
            # first reportlab import triggers a garbage collection, and one that runs inside the worker finalises
            # Tk objects off the main thread (30 s stall, or "main thread is not in main loop"). See
            # gui.reports.pdf_report.prepare_export. (Importing the package alone is not enough: reportlab is lazy.)
            from .. import reports
            reports.prepare_export()

        def work():
            if kind == "csv":
                return self.controller.adapter.export_csv(path, ids)
            return self.controller.adapter.export_pdf(path, ids)

        def done(_result):
            self.ctx.notify(f"Exported {len(ids)} experiment(s) to {os.path.basename(path)}.", "success")

        def fail(exc):
            self._notify_error("Export failed", exc)

        self._track(run_in_background(self, work, done, fail))

    # ================================================================== events
    def _on_experiment_finished(self, payload):
        self.refresh_history()
        experiment_id = payload.get("experiment_id")
        if experiment_id:
            self._current_id = experiment_id
            if self.tabs.get() == "Details":
                self._load_details(experiment_id)


# ====================================================================== tiny embedded matplotlib helpers
def _new_figure(height_in):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(5, height_in), dpi=100)
    fig.patch.set_facecolor(S.BG_CARD)
    ax = fig.add_subplot(111)
    ax.set_facecolor(S.BG_CARD)
    for spine in ax.spines.values():
        spine.set_color(S.BORDER)
    ax.tick_params(colors=S.TEXT_MUTED, labelsize=8)
    ax.xaxis.label.set_color(S.TEXT_MUTED)
    ax.yaxis.label.set_color(S.TEXT_MUTED)
    ax.grid(True, color=S.BORDER, linewidth=0.5, alpha=0.6)
    return fig, ax


def _embed(parent, fig):
    """Show ``fig`` as a static image.

    Deliberately NOT ``FigureCanvasTkAgg``: that widget blits into a Tk PhotoImage natively and keeps idle/resize
    callbacks that outlive the widget when the Details page is rebuilt; on Windows / Python 3.13 that ended in
    ``Windows fatal exception: access violation`` inside ``update()``. Rendering to PNG bytes with the Agg backend
    (as the PDF report does) and displaying a CTkImage has no native drawing hook and nothing left pending.
    The charts here are not interactive, so nothing is lost.
    """
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from PIL import Image

    width_in, height_in = fig.get_size_inches()
    FigureCanvasAgg(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, facecolor=fig.get_facecolor())   # 2x, shown at 1x: stays sharp
    buffer.seek(0)
    image = Image.open(buffer)
    image.load()
    size = (int(width_in * 100), int(height_in * 100))
    picture = ctk.CTkImage(light_image=image, dark_image=image, size=size)
    label = ctk.CTkLabel(parent, text="", image=picture, fg_color=S.BG_CARD)
    label.pack(anchor="w")
    label._chart_image = picture            # keep a reference as well as CTkLabel's own
    return label


def _worker_timeline(root, exp):
    """Gantt: which worker ran which task, and when (last repetition that recorded it).

    Drawn with the same static-PNG helper as every other chart (NOT FigureCanvasTkAgg, see ``_embed``).
    Only distributed runs record the start / end of every task; for the other runs a note says so instead of
    silently leaving the card out."""
    data = exp if isinstance(exp, dict) else getattr(exp, "raw", None) or vars(exp)
    spans = next((r.get("timeline") or (r.get("extra") or {}).get("timeline")
                  for r in reversed(data.get("records") or []) if r.get("timeline") or
                  (r.get("extra") or {}).get("timeline")), None)
    card = Card(root, "Worker timeline", "Which worker ran which task, and when (shows load balance and idle time).")
    card.pack(fill="x", pady=(S.PAD_M, 0))
    if not spans:
        ctk.CTkLabel(card.body, text="No timeline was recorded for this run. Task start / end times are recorded "
                                     "by Distributed (Dask) graph runs (PageRank, Degree, BFS).",
                     font=S.font(11), text_color=S.TEXT_DISABLED, anchor="w", justify="left", wraplength=620
                     ).pack(fill="x", pady=S.PAD_S)
        return
    first_start = {}
    for w, a, _b in spans:
        first_start[w] = min(a, first_start.get(w, a))
    workers = sorted(first_start, key=lambda w: first_start[w])
    index = {w: i for i, w in enumerate(workers)}
    fig, ax = _new_figure(max(1.8, 0.5 * len(workers) + 1.2))
    total = max(max(b for _w, _a, b in spans) - min(a for _w, a, _b in spans), 1e-9)
    min_width = total * 0.004            # display only: a task of a few microseconds would be an invisible hairline
    for w, a, b in spans:
        ax.barh(index[w], max(b - a, min_width), left=a, height=0.6, color=f"C{index[w] % 10}", linewidth=0)
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels([f"worker {i + 1}" for i in range(len(workers))], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("seconds since the first task started", fontsize=8)
    fig.tight_layout()
    _embed(card.body, fig)
    ctk.CTkLabel(card.body, text=f"{len(spans)} task(s) on {len(workers)} worker process(es). Gaps = idle time; very short tasks are drawn at a minimum width.",
                 font=S.font(11), text_color=S.TEXT_MUTED, anchor="w").pack(fill="x", pady=(S.PAD_XS, 0))


def _embed_line_chart(parent, series, xlabel="", ylabel="", height=2.0, ideal=False):
    """``series``: {name: [(x, y), ...]}. Shows a short message instead of an empty axes if there's no data."""
    if not series or not any(points for points in series.values()):
        ctk.CTkLabel(parent, text="No data available for this chart.", font=S.font(11),
                    text_color=S.TEXT_DISABLED, anchor="w").pack(fill="x", pady=S.PAD_S)
        return
    fig, ax = _new_figure(height)
    colors = {"sequential": "#6b7280", "multiprocessing": S.ACCENT, "distributed": S.WARNING}
    for name, points in series.items():
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        color = colors.get(name)
        ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.4, label=str(name), color=color)
    if ideal:
        xs_all = sorted({p[0] for points in series.values() for p in points})
        if xs_all:
            ax.plot(xs_all, xs_all, linestyle="--", linewidth=1, color=S.TEXT_DISABLED, label="ideal")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if len(series) > 1 or ideal:
        ax.legend(fontsize=7, facecolor=S.BG_CARD, edgecolor=S.BORDER, labelcolor=S.TEXT_MUTED)
    _embed(parent, fig)


def _embed_bar_chart(parent, labels, values, ylabel="", as_percent=False, height=2.0):
    if not labels:
        ctk.CTkLabel(parent, text="No data available for this chart.", font=S.font(11),
                    text_color=S.TEXT_DISABLED, anchor="w").pack(fill="x", pady=S.PAD_S)
        return
    fig, ax = _new_figure(height)
    ys = [v * 100 if as_percent else v for v in values]
    ax.bar(range(len(labels)), ys, color=S.ACCENT)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=0 if len(labels) <= 4 else 35,
                       ha="center" if len(labels) <= 4 else "right")
    fig.tight_layout()
    ax.set_ylabel(ylabel + (" (%)" if as_percent else ""), fontsize=8)
    _embed(parent, fig)