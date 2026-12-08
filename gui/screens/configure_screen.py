"""Screen 1 - Configure & Run.

Everything shown here comes from the adapter (real engine availability, algorithms and parameters).
The screen never runs anything itself: it builds a raw ``form`` dict and hands it to the Controller.
"""

import os
from tkinter import filedialog

import customtkinter as ctk

from .. import styles as S
from ..adapters.experiment_manager_adapter import MODE_LABELS, MODES
from ..components.form_fields import Card, LabeledEntry
from ..components.metric_card import MetricCard
from ..services.event_bus import Events
from .base_screen import BaseScreen

DEBOUNCE_MS = 300


def _fmt_size(n):
    return f"{n:,}"


class ConfigureScreen(BaseScreen):
    key = "configure"
    title = "Configure & Run"

    def __init__(self, master, ctx):
        super().__init__(master, ctx)
        self.controller = ctx.controller
        self._engines = {e.key: e for e in self.controller.list_engines()}
        self._available = [e for e in self._engines.values() if e.available]
        self._param_widgets = {}
        self._lockables = []
        self._validate_job = None
        self._building = True
        self._run_supports_progress = False
        self._warned = None

        self.header("Configure & Run", "Choose a problem, a dataset and an execution mode, then start the experiment.")
        self._build_summary_row()
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=S.PAD_L, pady=(0, S.PAD_M))
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=0, minsize=S.RIGHT_PANEL_WIDTH)
        body.grid_rowconfigure(0, weight=1)
        self.left = ctk.CTkScrollableFrame(body, fg_color="transparent", scrollbar_button_color=S.BORDER)
        self.left.grid(row=0, column=0, sticky="nsew", padx=(0, S.PAD_M))
        self.right = ctk.CTkFrame(body, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=1,
                                  border_color=S.BORDER, width=S.RIGHT_PANEL_WIDTH)
        self.right.grid(row=0, column=1, sticky="nsew")
        self.right.grid_propagate(False)

        self._build_problem_card()
        self._build_dataset_card()
        self._build_execution_card()
        self._build_parameters_card()
        self._build_run_panel()

        if self._available:
            self._select_engine(self._available[0].key, initial=True)
        else:
            self._show_no_engines()
        self._building = False
        for ev in (Events.EXPERIMENT_STARTED, Events.EXPERIMENT_PROGRESS, Events.EXPERIMENT_STATUS_CHANGED,
                   Events.EXPERIMENT_COMPLETED, Events.EXPERIMENT_FAILED, Events.EXPERIMENT_STOPPED):
            self.subscribe(ev, self._on_event)
        self._sync_run_state()
        self._schedule_validation()

    # ================================================================== building
    def _build_summary_row(self):
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=S.PAD_L, pady=(0, S.PAD_M))
        self.cards = {}
        for i, (key, title) in enumerate((("engine", "Problem"), ("mode", "Execution"), ("size", "Data size"),
                                          ("workers", "Workers"))):
            row.grid_columnconfigure(i, weight=1, uniform="m")
            card = MetricCard(row, title)
            card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else S.PAD_S, 0))
            self.cards[key] = card

    def _label(self, parent, text, muted=True, size=12, wrap=0):
        return ctk.CTkLabel(parent, text=text, font=S.font(size), anchor="w", justify="left", wraplength=wrap,
                            text_color=S.TEXT_MUTED if muted else S.TEXT)

    def _build_problem_card(self):
        card = Card(self.left, "1 · Problem", "Only engines that are really registered and importable are offered.")
        card.pack(fill="x", pady=(0, S.PAD_M))
        b = card.body
        names = [e.label for e in self._available] or ["(none available)"]
        self.engine_seg = ctk.CTkSegmentedButton(b, values=names, command=self._on_engine_label, height=34,
                                                 font=S.font(13), selected_color=S.ACCENT,
                                                 selected_hover_color=S.ACCENT_HOVER, unselected_color=S.BG_INPUT)
        self.engine_seg.pack(fill="x", pady=(0, S.PAD_S))
        self._lockables.append(self.engine_seg)
        self.engine_desc = self._label(b, "", wrap=560)
        self.engine_desc.pack(fill="x")
        self.algo_row = ctk.CTkFrame(b, fg_color="transparent")
        self.algo_row.pack(fill="x", pady=(S.PAD_S, 0))
        self._label(self.algo_row, "Algorithm").pack(anchor="w")
        self.algo_var = ctk.StringVar()
        self.algo_menu = ctk.CTkOptionMenu(self.algo_row, variable=self.algo_var, values=[""], height=34,
                                           command=lambda _v: self._on_change(rebuild_params=True),
                                           fg_color=S.BG_INPUT, button_color=S.NEUTRAL_BTN,
                                           button_hover_color=S.NEUTRAL_BTN_HOVER, font=S.font(13))
        self.algo_menu.pack(fill="x")
        self._lockables.append(self.algo_menu)
        self.algo_fixed = self._label(self.algo_row, "", muted=False, size=13)
        self.algo_error = self._label(self.algo_row, "")
        self.algo_error.configure(text_color=S.DANGER)
        self.unavail = self._label(b, "", wrap=560)
        self.unavail.pack(fill="x", pady=(S.PAD_S, 0))
        lines = [f"Not available: {e.label} - {e.reason}" for e in self._engines.values() if not e.available]
        if lines:
            self.unavail.configure(text="\n".join(lines), text_color=S.WARNING)

    def _build_dataset_card(self):
        card = Card(self.left, "2 · Dataset", "What the backend will really use for this run.")
        card.pack(fill="x", pady=(0, S.PAD_M))
        b = card.body
        self.size_field = LabeledEntry(b, "Size", "", on_change=self._on_change)
        self.size_field.pack(fill="x")
        self._lockables.append(self.size_field)
        self.preset_row = ctk.CTkFrame(b, fg_color="transparent")
        self.preset_row.pack(fill="x", pady=(2, S.PAD_S))
        self.preset_buttons = []
        self.dataset_info = self._label(b, "", wrap=560, muted=False)
        self.dataset_info.pack(fill="x", pady=(0, S.PAD_S))
        ctk.CTkFrame(b, height=1, fg_color=S.BORDER).pack(fill="x", pady=S.PAD_S)
        row = ctk.CTkFrame(b, fg_color="transparent")
        row.pack(fill="x")
        self.inspect_btn = ctk.CTkButton(row, text="Load dataset file…", width=210, height=32,
                                         fg_color=S.NEUTRAL_BTN, hover_color=S.NEUTRAL_BTN_HOVER,
                                         command=self._choose_file, font=S.font(12))
        self.inspect_btn.pack(side="left")
        self.file_info = self._label(b, self._default_file_text(None), wrap=560)
        self.file_info.pack(fill="x", pady=(S.PAD_S, 0))

    def _build_execution_card(self):
        card = Card(self.left, "3 · Execution mode")
        card.pack(fill="x", pady=(0, S.PAD_M))
        self.mode_var = ctk.StringVar(value="sequential")
        self.mode_radios = {}
        row = ctk.CTkFrame(card.body, fg_color="transparent")
        row.pack(fill="x")
        for mode in MODES:
            rb = ctk.CTkRadioButton(row, text=MODE_LABELS[mode], variable=self.mode_var, value=mode,
                                    command=lambda: self._on_change(rebuild_params=True), font=S.font(13),
                                    fg_color=S.ACCENT, hover_color=S.ACCENT_HOVER)
            rb.pack(side="left", padx=(0, S.PAD_L))
            self.mode_radios[mode] = rb
            self._lockables.append(rb)
        self.mode_note = self._label(card.body, "", wrap=560)
        self.mode_note.pack(fill="x", pady=(S.PAD_S, 0))

    def _build_parameters_card(self):
        card = Card(self.left, "4 · Parameters")
        card.pack(fill="x", pady=(0, S.PAD_M))
        b = card.body
        grid = ctk.CTkFrame(b, fg_color="transparent")
        grid.pack(fill="x")
        for c in (0, 1):
            grid.grid_columnconfigure(c, weight=1, uniform="p")
        self.workers_field = LabeledEntry(grid, "Number of workers", "", on_change=self._on_change)
        self.chunk_field = LabeledEntry(grid, "Chunk size", "", placeholder="auto (same for all modes)", on_change=self._on_change)
        self.rep_field = LabeledEntry(grid, "Repetitions", "3", on_change=self._on_change)
        self.seed_field = LabeledEntry(grid, "Random seed", "42", on_change=self._on_change)
        for i, f in enumerate((self.workers_field, self.chunk_field, self.rep_field, self.seed_field)):
            f.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, S.PAD_S) if i % 2 == 0 else (S.PAD_S, 0))
            self._lockables.append(f)
        sched = ctk.CTkFrame(b, fg_color="transparent")
        sched.pack(fill="x", pady=(S.PAD_XS, 0))
        self._label(sched, "Scheduling").pack(side="left", padx=(0, S.PAD_M))
        self.sched_var = ctk.StringVar(value="dynamic")
        self.sched_radios = {}
        for value, text in (("dynamic", "Dynamic"), ("static", "Static")):
            rb = ctk.CTkRadioButton(sched, text=text, variable=self.sched_var, value=value, font=S.font(13),
                                    command=lambda: self._on_change(rebuild_params=True),
                                    fg_color=S.ACCENT, hover_color=S.ACCENT_HOVER)
            rb.pack(side="left", padx=(0, S.PAD_M))
            self.sched_radios[value] = rb
            self._lockables.append(rb)
        self.sched_note = self._label(b, "", wrap=560)
        self.sched_note.pack(fill="x")
        self.name_field = LabeledEntry(b, "Experiment name (optional)", "", on_change=None)
        self.name_field.pack(fill="x", pady=(S.PAD_S, 0))
        self._lockables.append(self.name_field)
        self.params_title = self._label(b, "Engine-specific parameters", muted=False, size=13)
        self.params_title.pack(fill="x", pady=(S.PAD_M, 0))
        self.params_box = ctk.CTkFrame(b, fg_color="transparent")
        self.params_box.pack(fill="x")
        self.adv_btn = ctk.CTkButton(b, text="▸ Advanced / fault injection", anchor="w", height=28,
                                     fg_color="transparent", hover_color=S.BG_HOVER, text_color=S.TEXT_MUTED,
                                     command=self._toggle_advanced, font=S.font(12))
        self.adv_box = ctk.CTkFrame(b, fg_color="transparent")
        self._adv_open = False

    def _build_run_panel(self):
        r = self.right
        r.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(r, text="Run", font=S.font(15, "bold"), text_color=S.TEXT, anchor="w").grid(
            row=0, column=0, sticky="ew", padx=S.PAD_M, pady=(S.PAD_M, S.PAD_XS))
        self.summary = self._label(r, "", wrap=S.RIGHT_PANEL_WIDTH - 2 * S.PAD_M, muted=False)
        self.summary.grid(row=1, column=0, sticky="ew", padx=S.PAD_M)
        self.problems = self._label(r, "", wrap=S.RIGHT_PANEL_WIDTH - 2 * S.PAD_M)
        self.problems.grid(row=2, column=0, sticky="ew", padx=S.PAD_M, pady=(S.PAD_S, 0))
        self.start_btn = ctk.CTkButton(r, text="▶  Start Experiment", height=42, font=S.font(14, "bold"),
                                       fg_color=S.ACCENT, hover_color=S.ACCENT_HOVER, command=self.start)
        self.start_btn.grid(row=3, column=0, sticky="ew", padx=S.PAD_M, pady=(S.PAD_M, S.PAD_XS))
        both = ctk.CTkFrame(r, fg_color="transparent")
        both.grid(row=4, column=0, sticky="ew", padx=S.PAD_M)
        both.grid_columnconfigure((0, 1), weight=1, uniform="b")
        self.stop_btn = ctk.CTkButton(both, text="■  Stop", height=34, fg_color=S.DANGER, hover_color=S.DANGER_HOVER,
                                      command=self.stop, state="disabled", font=S.font(13))
        self.stop_btn.grid(row=0, column=0, sticky="ew", padx=(0, S.PAD_XS))
        self.reset_btn = ctk.CTkButton(both, text="↺  Reset", height=34, fg_color=S.NEUTRAL_BTN,
                                       hover_color=S.NEUTRAL_BTN_HOVER, command=self.reset, font=S.font(13))
        self.reset_btn.grid(row=0, column=1, sticky="ew", padx=(S.PAD_XS, 0))
        ctk.CTkFrame(r, height=1, fg_color=S.BORDER).grid(row=5, column=0, sticky="ew", padx=S.PAD_M, pady=S.PAD_M)
        self.state_label = ctk.CTkLabel(r, text="Idle", font=S.font(14, "bold"), text_color=S.TEXT_MUTED, anchor="w")
        self.state_label.grid(row=6, column=0, sticky="ew", padx=S.PAD_M)
        self.progress = ctk.CTkProgressBar(r, height=8, progress_color=S.ACCENT, fg_color=S.BG_INPUT)
        self.progress.set(0)
        self.progress.grid(row=7, column=0, sticky="ew", padx=S.PAD_M, pady=S.PAD_S)
        self.state_detail = self._label(r, "Configure an experiment and press Start.",
                                        wrap=S.RIGHT_PANEL_WIDTH - 2 * S.PAD_M)
        self.state_detail.grid(row=8, column=0, sticky="ew", padx=S.PAD_M)

    # ================================================================== engine / mode handling
    @property
    def engine(self):
        return self._engines.get(self._engine_key) if getattr(self, "_engine_key", None) else None

    def _on_engine_label(self, label):
        for e in self._available:
            if e.label == label:
                self._select_engine(e.key)
                return

    def select_engine(self, key):
        """Public helper (also used by tests): choose an available engine by key."""
        self._select_engine(key)

    def _select_engine(self, key, initial=False):
        info = self._engines[key]
        self._engine_key = key
        self.engine_seg.set(info.label)
        self.engine_desc.configure(text=info.description)
        # algorithm
        if info.algorithms:
            self.algo_fixed.pack_forget()
            self.algo_menu.configure(values=[label for _, label in info.algorithms])
            self.algo_var.set(info.algorithms[0][1])
            self.algo_menu.pack(fill="x")
        else:
            self.algo_menu.pack_forget()
            self.algo_fixed.configure(text="Operation: " + info.fixed_operation)
            self.algo_fixed.pack(fill="x")
        # dataset
        self.size_field.set_label(info.size_label)
        self.size_field.set(_fmt_size(info.size_default))
        for btn in self.preset_buttons:
            btn.destroy()
        self.preset_buttons = []
        for n in info.size_presets:
            btn = ctk.CTkButton(self.preset_row, text=_fmt_size(n), width=84, height=26, font=S.font(11),
                                fg_color=S.BG_INPUT, hover_color=S.NEUTRAL_BTN_HOVER,
                                command=lambda v=n: self.size_field.set(_fmt_size(v)))
            btn.pack(side="left", padx=(0, S.PAD_XS))
            self.preset_buttons.append(btn)
        self.dataset_info.configure(text=self.controller.adapter.describe_builtin_dataset(key))
        self.file_info.configure(text=self._default_file_text(key), text_color=S.TEXT_MUTED)   # never keep another engine's file
        # mode
        if self.mode_var.get() not in info.modes:
            self.mode_var.set(info.modes[0])
        for mode, rb in self.mode_radios.items():
            rb.configure(state="normal" if mode in info.modes else "disabled")
        self.mode_note.configure(text="" if len(info.modes) == len(MODES) else
                                 f"{info.label} only supports: " + ", ".join(MODE_LABELS[m] for m in info.modes))
        # generic params
        self.workers_field.set(str(min(4, os.cpu_count() or 1)))
        self.chunk_field.set("")
        self.rep_field.set("3")
        self.seed_field.set("42")
        self.name_field.set("")
        self.sched_var.set("dynamic")
        self._rebuild_params(reset_values=True)
        self._apply_capabilities()
        if not initial:
            self._on_change()

    def _algorithm_key(self):
        info = self.engine
        if not info or not info.algorithms:
            return None
        for key, label in info.algorithms:
            if label == self.algo_var.get():
                return key
        return None

    def _apply_capabilities(self):
        """Enable only the inputs the backend honours for this engine / mode."""
        info = self.engine
        if info is None:
            return
        sequential = self.mode_var.get() == "sequential"
        self.workers_field.set_enabled(not sequential and not self._busy())
        if sequential:
            self.workers_field.set("1")
        elif self.workers_field.get() == "1" and not self._busy():
            self.workers_field.set(str(min(4, os.cpu_count() or 1)))
        self.workers_field.set_help("Sequential mode always uses one worker." if sequential else "")
        self.chunk_field.set_enabled(info.supports_chunk_size and not self._busy())
        self.chunk_field.set_help("" if info.supports_chunk_size else f"{info.label} does not use chunk size.")
        sched_ok = info.supports_scheduling and not sequential
        for rb in self.sched_radios.values():
            rb.configure(state="normal" if sched_ok and not self._busy() else "disabled")
        self.sched_note.configure(text="" if sched_ok else (
            f"{info.label} does not take a scheduling policy." if not info.supports_scheduling
            else "Scheduling applies to parallel modes only."))

    def _rebuild_params(self, reset_values=False):
        info = self.engine
        old = {} if reset_values else {k: w.get() for k, w in self._param_widgets.items()}
        stale = set(map(id, self._param_widgets.values()))
        self._lockables = [w for w in self._lockables if id(w) not in stale]
        for child in list(self.params_box.winfo_children()) + list(self.adv_box.winfo_children()):
            child.destroy()
        self._param_widgets = {}
        specs = self.controller.adapter.get_supported_parameters(
            info.key, self._algorithm_key(), self.mode_var.get()) if info else []
        std = [s for s in specs if not s.advanced]
        adv = [s for s in specs if s.advanced]
        self.params_title.configure(text="Engine-specific parameters" if std else "Engine-specific parameters: none")
        for parent, group in ((self.params_box, std), (self.adv_box, adv)):
            for i, spec in enumerate(group):
                placeholder = "" if spec.default is None else str(spec.default)
                f = LabeledEntry(parent, spec.label, old.get(spec.key, ""), placeholder=placeholder or "optional",
                                 help_text=spec.help or ("Blank = backend default"
                                                         + (f" ({placeholder})" if placeholder else "")),
                                 on_change=self._on_change)
                f.pack(fill="x", pady=(0, S.PAD_XS))
                self._param_widgets[spec.key] = f
                self._lockables.append(f)
        if adv:
            self.adv_btn.pack(fill="x", pady=(S.PAD_S, 0))
            if self._adv_open:
                self.adv_box.pack(fill="x")
        else:
            self.adv_btn.pack_forget()
            self.adv_box.pack_forget()

    def _toggle_advanced(self):
        self._adv_open = not self._adv_open
        self.adv_btn.configure(text=("▾" if self._adv_open else "▸") + " Advanced / fault injection")
        if self._adv_open:
            self.adv_box.pack(fill="x")
        else:
            self.adv_box.pack_forget()

    def _show_no_engines(self):
        self.engine_desc.configure(text="No engine is available. See the notes below.", text_color=S.DANGER)
        self.start_btn.configure(state="disabled")

    # ================================================================== dataset file inspection
    def _choose_file(self):
        path = filedialog.askopenfilename(title="Choose a dataset file",
                                          filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if path:
            self.inspect_file(path)

    @staticmethod
    def _default_file_text(engine_key):
        if engine_key == "kmeans":
            return "No file loaded: points are generated. Load an investors CSV to cluster that file instead."
        if engine_key == "graph":
            return ("No file loaded: the graph is generated. Load network_edges.csv or network_nodes.csv "
                    "(both must be in the same folder) to use that network.")
        if engine_key:
            return "This engine always uses its built-in data; a file can only be inspected, not used."
        return "No file loaded."

    def _apply_file(self, info):
        """Puts a loaded file into the run's parameters. True = the run will really use it."""
        updates = info.get("param_updates") or {}
        if not info.get("ok") or not updates:
            return False
        if any(key not in self._param_widgets for key in updates):
            return False
        for key, value in updates.items():
            self._param_widgets[key].set(value)
        if info.get("data_size"):
            self.size_field.set(_fmt_size(info["data_size"]))
        return True

    def inspect_file(self, path):
        info = self.controller.adapter.inspect_dataset(path, getattr(self, "_engine_key", None))
        lines = [f"{info['name']} - {info['kind'] or 'unknown'}"]
        if info["rows"] is not None:
            lines.append(f"{info['rows']:,} rows · {len(info['columns'])} columns")
        elif info["columns"]:
            lines.append(f"{len(info['columns'])} columns (file too large to count rows quickly)")
        lines += [f"Error: {e}" for e in info["errors"]] + [f"Note: {w}" for w in info["warnings"]]
        if self._apply_file(info):
            lines.append(f"This file WILL be used by the run ({self.size_field.get()} "
                         f"{self.engine.size_label.lower() if self.engine else 'items'}; lower the number to use only the first rows).")
        elif info["ok"]:
            lines.append("Inspected only - this engine cannot use a dataset file, so the run will use its own data.")
        self.file_info.configure(text="\n".join(lines), text_color=S.SUCCESS if info["ok"] else S.DANGER)
        self.ctx.notify(("Dataset file loaded." if info.get("used_by_backend") else "Dataset file looks valid.")
                        if info["ok"] else "Dataset file has problems.", "info" if info["ok"] else "error")
        return info

    # ================================================================== form / validation
    def collect_form(self):
        return {"engine": getattr(self, "_engine_key", None), "algorithm": self._algorithm_key(),
                "mode": self.mode_var.get(), "data_size": self.size_field.get(),
                "n_workers": self.workers_field.get(), "chunk_size": self.chunk_field.get(),
                "scheduling": self.sched_var.get(), "repetitions": self.rep_field.get(),
                "seed": self.seed_field.get(), "name": self.name_field.get(),
                "params": {k: w.get() for k, w in self._param_widgets.items()}}

    def _on_change(self, rebuild_params=False):
        if self._building:
            return
        if rebuild_params:
            self._rebuild_params()
        self._apply_capabilities()
        self._schedule_validation()

    def _schedule_validation(self):
        if self._validate_job is not None:
            try:
                self.after_cancel(self._validate_job)
            except Exception:       # noqa: BLE001
                pass
        self._validate_job = self.after(DEBOUNCE_MS, self.validate_now)

    def _field_map(self):
        m = {"data_size": self.size_field, "n_workers": self.workers_field, "chunk_size": self.chunk_field,
             "repetitions": self.rep_field, "seed": self.seed_field}
        m.update({f"param:{k}": w for k, w in self._param_widgets.items()})
        return m

    def validate_now(self):
        """Validate the current form, show inline errors, update the summary. Returns the ValidationResult."""
        self._validate_job = None
        form = self.collect_form()
        result = self.controller.validate(form)
        fields = self._field_map()
        for name, widget in fields.items():
            widget.set_error(result.errors.get(name))
        self.algo_error.configure(text=result.errors.get("algorithm", ""))
        if result.errors.get("algorithm"):
            self.algo_error.pack(fill="x")
        else:
            self.algo_error.pack_forget()
        loose = [f"{k}: {v}" if k not in fields and k not in ("_form", "mode", "algorithm") else v
                 for k, v in result.errors.items() if k not in fields and k != "algorithm"]
        info = self.engine
        self.cards["engine"].set_value(info.label if info else "-",
                                       self.algo_var.get() if info and info.algorithms else
                                       (info.fixed_operation.replace(" (fixed)", "") if info else ""))
        self.cards["mode"].set_value(MODE_LABELS.get(form["mode"], "-"),
                                     f"{form['scheduling']} scheduling" if info and info.supports_scheduling
                                     and form["mode"] != "sequential" else "")
        self.cards["size"].set_value(form["data_size"] or "-", info.size_label if info else "")
        self.cards["workers"].set_value(form["n_workers"] or "-", f"{form['repetitions']} repetition(s)")
        if result.ok:
            self.problems.configure(text="\n".join("⚠ " + w for w in result.warnings) or "✓ Configuration is valid.",
                                    text_color=S.WARNING if result.warnings else S.SUCCESS)
        else:
            n = len(result.errors)
            self.problems.configure(text=f"✗ {n} problem{'s' if n != 1 else ''} to fix"
                                         + ("\n" + "\n".join(loose) if loose else ""), text_color=S.DANGER)
        self.summary.configure(text=self._summary_text(form) if result.ok else "")
        self.last_validation = result
        return result

    def _summary_text(self, form):
        info = self.engine
        parts = [f"{info.label}" + (f" · {self.algo_var.get()}" if info.algorithms else ""),
                 f"{MODE_LABELS[form['mode']]}, {form['n_workers']} worker(s)",
                 f"{info.size_label}: {form['data_size']}",
                 f"{form['repetitions']} repetition(s), seed {form['seed']}"]
        return "\n".join(parts)

    # ================================================================== actions
    def start(self):
        result = self.validate_now()
        if not result.ok:
            self.ctx.notify("Fix the highlighted fields before starting.", "error")
            return None
        start = self.controller.start_experiment(self.collect_form())
        if not start.ok:
            self.ctx.notify(start.message, "error")
            return start
        for w in start.warnings:
            self.ctx.notify(w, "warning")
        return start

    def stop(self):
        result = self.controller.stop_experiment()
        self.ctx.notify(result.message, "info" if result.ok else "warning")
        return result

    def reset(self):
        if self.controller.is_busy:
            self.ctx.notify("Cannot reset while an experiment is running.", "warning")
            return
        self.file_info.configure(text=self._default_file_text(getattr(self, "_engine_key", None)),
                                 text_color=S.TEXT_MUTED)
        if self._available:
            self._building = True
            self._select_engine(self._available[0].key, initial=True)
            self.mode_var.set("sequential")
            self._building = False
            self._apply_capabilities()
            self.validate_now()
        self._set_idle_status("Configuration reset.")

    # ================================================================== run state
    def _busy(self):
        return self.controller.is_busy

    def _set_locked(self, locked):
        state = "disabled" if locked else "normal"
        for w in self._lockables:
            try:
                if isinstance(w, LabeledEntry):
                    w.set_enabled(not locked)
                else:
                    w.configure(state=state)
            except Exception:       # noqa: BLE001 - widget rebuilt meanwhile
                pass
        self.inspect_btn.configure(state=state)
        self.reset_btn.configure(state=state)
        self.start_btn.configure(state="disabled" if locked or not self._available else "normal")
        if not locked:
            for mode, rb in self.mode_radios.items():
                rb.configure(state="normal" if self.engine and mode in self.engine.modes else "disabled")
            self._apply_capabilities()

    def _sync_run_state(self):
        busy = self.controller.is_busy
        self._set_locked(busy)
        self.stop_btn.configure(state="normal" if busy else "disabled")

    def _set_idle_status(self, text, color=S.TEXT_MUTED, label="Idle"):
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress.set(0)
        self.state_label.configure(text=label, text_color=color)
        self.state_detail.configure(text=text)

    def _on_event(self, p):
        ev = p["event"]
        if ev == Events.EXPERIMENT_STARTED:
            self._run_supports_progress = p["supports_progress"]
            self._set_locked(True)
            self.stop_btn.configure(state="normal" if p["supports_stop"] else "disabled")
            self.state_label.configure(text="Running", text_color=S.SUCCESS)
            if p["supports_progress"]:
                self.progress.configure(mode="determinate")
                self.progress.set(0)
                detail = "Waiting for the first progress report from the engine…"
            else:
                self.progress.configure(mode="indeterminate")
                self.progress.start()
                detail = "This engine does not report progress; it is running."
            self.state_detail.configure(text=f"{detail}\n{p['stop_note']}")
        elif ev == Events.EXPERIMENT_PROGRESS and p.get("progress") is not None:
            self.progress.set(max(0.0, min(1.0, float(p["progress"]))))
            self.state_detail.configure(text=(
                f"{p.get('completed_tasks')}/{p.get('total_tasks')} tasks done · "
                f"{p.get('failed_tasks') or 0} failed · {p.get('elapsed') or 0:.1f}s elapsed"))
        elif ev == Events.EXPERIMENT_STATUS_CHANGED:
            if p["status"] == "stopping":
                self.state_label.configure(text="Stopping…", text_color=S.WARNING)
                self.stop_btn.configure(state="disabled")
        elif ev == Events.EXPERIMENT_COMPLETED:
            self._finish_run()
            self.progress.set(1)
            exp = p.get("experiment") or {}
            times = [r["execution_time"] for r in exp.get("records", [])]
            avg = f"{sum(times) / len(times):.3f}s average execution time" if times else "no timing recorded"
            self._set_idle_status(f"Stored as {p['experiment_id']} · {avg}. Open Results to review.",
                                  S.SUCCESS if p["status"] == "completed" else S.WARNING,
                                  "Completed" if p["status"] == "completed" else "Partially completed")
            self.progress.set(1)
        elif ev == Events.EXPERIMENT_FAILED:
            self._finish_run()
            self._set_idle_status(str(p.get("error")), S.DANGER, "Failed")
        elif ev == Events.EXPERIMENT_STOPPED:
            self._finish_run()
            self._set_idle_status("The experiment was stopped; partial data may be stored.", S.WARNING, "Stopped")

    def _finish_run(self):
        self._set_locked(False)
        self.stop_btn.configure(state="disabled")
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self._schedule_validation()

    def on_show(self):
        self._schedule_validation()

    def destroy(self):
        if self._validate_job is not None:
            try:
                self.after_cancel(self._validate_job)
            except Exception:       # noqa: BLE001
                pass
            self._validate_job = None
        super().destroy()
