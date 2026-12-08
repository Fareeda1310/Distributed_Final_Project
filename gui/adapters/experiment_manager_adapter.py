"""Adapter between the GUI and the project's real Experiment Manager.

The GUI never talks to ``experiment_manager`` (or any engine) directly: it goes
through ``ExperimentManagerAdapter``. The adapter

* lists the engines and tells, by PROBING the real registry and imports, which
  ones are really usable (it never pretends an engine works);
* describes the algorithms / parameters each engine supports (static metadata,
  because the Experiment Manager has no introspection API);
* validates a configuration with the manager's own ``ExperimentConfig.validate()``
  plus field-level checks that give the GUI one message per input field;
* runs experiments by calling ``ExperimentManager.run`` (no execution logic is
  duplicated here) and exposes status / results / history from its JSON store.

IMPORTANT (import order): ``experiment_manager`` imports ``monte_carlo`` first,
which limits BLAS threads. Never import numpy / pandas before it.
"""

import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:           # lets `python gui/main.py` work from anywhere
    sys.path.insert(0, str(PROJECT_ROOT))

import experiment_manager  # noqa: E402,F401  (must come before numpy; see module docstring)
from experiment_manager import ExperimentConfig, ExperimentManager  # noqa: E402
from experiment_manager import runners as _runners  # noqa: E402

MODES = ("sequential", "multiprocessing", "distributed")
MIN_RECOMMENDED_REPETITIONS = 3     # P8
MODE_LABELS = {"sequential": "Sequential", "multiprocessing": "Multiprocessing",
               "distributed": "Distributed (Dask)"}
SCHEDULING = ("dynamic", "static")

def _is_placeholder(runner):
    """A runner is a "not connected" placeholder only when it says so itself (``runner.not_connected = True``).

    The adapter used to compare the registered K-Means runner with ``runners.run_kmeans`` and call it a stub when
    they were the same object. ``run_kmeans`` is now the real runner, so that test was always true and K-Means was
    reported unavailable (and could not be started from the GUI) although the engine works.
    """
    return bool(getattr(runner, "not_connected", False))


class AdapterError(RuntimeError):
    """The backend could not be reached or returned something unreadable."""


# ====================================================================== metadata types
@dataclass(frozen=True)
class ParamSpec:
    """One engine-specific entry of ``ExperimentConfig.params``."""
    key: str
    label: str
    kind: str                    # "int" | "float" | "int_list"
    default: object = None       # shown as placeholder; blank input = key not sent (backend default)
    minimum: float = None
    help: str = ""
    advanced: bool = False       # shown in the collapsible "advanced / fault injection" box
    when: dict = field(default_factory=dict)   # applies only if form fields match, e.g. {"algorithm": "bfs"}
    modes: tuple = ()            # applies only in these modes (empty = all)
    exclusive_minimum: bool = False


@dataclass
class EngineInfo:
    key: str
    label: str
    available: bool
    reason: str                  # why it is unavailable ("" when available)
    description: str
    algorithms: list             # [(key, label)]; empty = engine has a single fixed operation
    fixed_operation: str         # label shown when `algorithms` is empty
    modes: list                  # execution modes the backend accepts for this engine
    size_label: str              # what "data size" means for this engine
    size_default: int
    size_presets: list
    supports_scheduling: bool
    supports_chunk_size: bool
    params: list                 # list[ParamSpec]
    dataset_note: str


@dataclass
class ValidationResult:
    ok: bool
    errors: dict = field(default_factory=dict)      # field name -> message ("_form" = not tied to a field)
    warnings: list = field(default_factory=list)


@dataclass
class StopSupport:
    supported: bool
    granularity: str             # "task" | "repetition" | "none"
    note: str


# ====================================================================== static catalogue
_CATALOGUE = {
    "kmeans": dict(
        label="K-Means",
        description="K-Means clustering of investor profiles (sequential / multiprocessing / Dask).",
        algorithms=[], fixed_operation="K-Means clustering (fixed)",
        modes=list(MODES), size_label="Number of points", size_default=100_000,
        size_presets=[10_000, 100_000, 1_000_000], supports_scheduling=False, supports_chunk_size=True,
        # PROVISIONAL: the real runner does not exist yet, so these keys are a proposal for whoever
        # registers it. They are only shown once the engine is genuinely available.
        params=[ParamSpec("n_clusters", "Number of clusters (k)", "int", 5, 2),
                ParamSpec("max_iterations", "Max iterations", "int", 100, 1),
                ParamSpec("tolerance", "Convergence tolerance", "float", 1e-4, 0, exclusive_minimum=True),
                ParamSpec("dataset_path", "Dataset file (optional)", "str", None, None,
                          help="Investors CSV (filled by 'Load dataset file'). Blank = generated synthetic data.")],
        dataset_note="Generated synthetic investors, or an investors CSV chosen with 'Load dataset file' (the first N rows are used).",
        module="kmeans_engine"),
    "graph": dict(
        label="Graph Analytics",
        description="PageRank, degree centrality, BFS and shortest path on a generated synthetic graph.",
        algorithms=[("pagerank", "PageRank"), ("degree", "Degree centrality"),
                    ("bfs", "BFS"), ("shortest_path", "Shortest path")],
        fixed_operation="", modes=list(MODES), size_label="Number of nodes", size_default=5_000,
        size_presets=[5_000, 20_000, 100_000], supports_scheduling=True, supports_chunk_size=True,
        params=[ParamSpec("avg_degree", "Average degree", "int", 10, 1,
                          help="Average number of edges per generated node."),
                ParamSpec("n_sources", "BFS source nodes", "int", 50, 1, when={"algorithm": "bfs"}),
                ParamSpec("n_pairs", "Shortest-path pairs", "int", 50, 1, when={"algorithm": "shortest_path"}),
                ParamSpec("kill_worker_after", "Kill a worker after (s)", "float", None, 0.0,
                          modes=("distributed",), exclusive_minimum=True,
                          help="PageRank / degree / BFS: terminates one worker N seconds in."),
                ParamSpec("task_delay", "Demo task delay (s)", "float", 0.0, 0.0, modes=("distributed",),
                          help="Slows each task so the failure is visible. Keep 0 for benchmarks."),
                ParamSpec("balance_edges", "Balance chunks by edges (0/1)", "int", 0, 0, modes=("distributed",),
                          help="Load balancing for PageRank / degree: equal work instead of equal node counts."),
                ParamSpec("dataset_dir", "Dataset folder (optional)", "str", None, None,
                          help="Folder with network_nodes.csv and network_edges.csv; replaces the generated graph.")],
        dataset_note="A random synthetic graph is generated from the node count and seed, unless a dataset is loaded.",
        module="graph_analytics"),
    "monte_carlo": dict(
        label="Monte Carlo",
        description="Portfolio risk simulation: average return, probability of loss, VaR, worst cases.",
        algorithms=[], fixed_operation="Portfolio risk simulation (fixed)",
        modes=list(MODES), size_label="Number of simulations", size_default=100_000,
        size_presets=[100_000, 1_000_000, 10_000_000], supports_scheduling=True, supports_chunk_size=True,
        params=[ParamSpec("retries", "Task retries (Dask)", "int", 3, 0,
                          help="Re-run a task after an error or worker loss."),
                ParamSpec("skew", "Workload skew", "float", 0.0, 0.0,
                          help="> 0 makes some chunks heavier (load-balancing experiments)."),
                ParamSpec("fail_chunks", "Fail chunk ids", "int_list", None, None, advanced=True,
                          help="Comma-separated chunk ids that fail on purpose (fault injection)."),
                ParamSpec("kill_worker_after", "Kill a worker after (s)", "float", None, 0.0, advanced=True,
                          modes=("distributed",), exclusive_minimum=True,
                          help="Distributed + dynamic scheduling only: terminates one worker N seconds in.")],
        dataset_note="Market model from data/market_asset_parameters.csv and data/market_daily_returns.csv.",
        module="monte_carlo"),
    "fault_tolerance": dict(
        label="Fault Tolerance Demo",
        description="Failure-recovery demo on sample tasks (distributed mode only).",
        algorithms=[], fixed_operation="Fault-tolerant task run (fixed)",
        modes=["distributed"], size_label="Number of tasks", size_default=50,
        size_presets=[20, 50, 200], supports_scheduling=True, supports_chunk_size=False,
        params=[ParamSpec("max_retries", "Max retries", "int", 3, 0),
                ParamSpec("timeout", "Timeout (s)", "float", 60, 0.0, exclusive_minimum=True),
                ParamSpec("kill_worker_after", "Kill a worker after (s)", "float", None, 0.0,
                          advanced=True, exclusive_minimum=True)],
        dataset_note="Built-in sample tasks (no dataset).",
        module="fault_tolerance"),
}

# Order shown in the GUI.
ENGINE_ORDER = ("kmeans", "graph", "monte_carlo", "fault_tolerance")

# Things the Experiment Manager / engines cannot do today. Shown in the integration guide and
# available at runtime through ``adapter.known_gaps()`` so nothing is hidden from the user.
BACKEND_GAPS = (
    "Dataset files: K-Means (params.dataset_path) and Graph (params.dataset_dir) can load a file chosen in the "
    "GUI; Monte Carlo always loads data/market_*.csv, so a file for it can only be inspected.",
    "fault_tolerance: the package lives in the folder 'fault tolerance/fault_tolerance' (note the space); the "
    "adapter and the runner put that folder on sys.path on demand. The engine records no CPU / memory figures "
    "(it is not wrapped by performance.profile_call).",
    "K-Means and the graph engine report start-up, task times and per-worker busy time; the sequential modes have "
    "no workers, so they record no per-worker data.",
    "The graph runner never calls progress_cb, so graph runs have no progress information (the GUI shows the "
    "real state: 'running').",
    "The graph runner ignores `scheduling`, and fault_tolerance ignores `chunk_size`; the GUI disables those "
    "inputs for these engines.",
    "ExperimentManager.run only creates the experiment id when it finishes, so the GUI tracks an in-flight run "
    "by its own run_id; the stored experiment id arrives with the completion event.",
    "Stop is cooperative (a stop_event): Monte Carlo and fault_tolerance honour it per task; the graph runner "
    "only checks it between repetitions, so a single-repetition graph run cannot be interrupted.",
    "The manager persists an experiment only when it ends; there is no status API for a run in progress.",
)


def _module_importable(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _count_data_rows(path, limit_bytes=300 * 1024 * 1024):
    """Number of lines after the header, or None when the file is too large to scan quickly."""
    if os.path.getsize(path) > limit_bytes:
        return None
    lines = 0
    last_byte = b"\n"
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            lines += block.count(b"\n")
            last_byte = block[-1:]
    if last_byte != b"\n" and lines or (last_byte != b"\n" and os.path.getsize(path) > 0):
        lines += 1
    return max(lines - 1, 0)


# ====================================================================== adapter
class ExperimentManagerAdapter:
    def __init__(self, results_dir=None, manager=None):
        self.results_dir = str(results_dir or (PROJECT_ROOT / "results"))
        self._manager = manager

    @property
    def manager(self):
        if self._manager is None:
            try:
                self._manager = ExperimentManager(self.results_dir)
            except OSError as exc:
                raise AdapterError(f"cannot open the results folder {self.results_dir!r}: {exc}") from exc
        return self._manager

    # ------------------------------------------------------------ engines
    def _probe(self, key):
        """(available, reason) from the REAL registry and import system."""
        meta = _CATALOGUE[key]
        runner = _runners.ENGINES.get(key)
        if runner is None:
            return False, "Not registered in the Experiment Manager."
        if _is_placeholder(runner):
            return False, f"The {meta['label']} runner registered in experiment_manager/runners.py is a 'not connected' placeholder."
        if key == "fault_tolerance":
            _runners._ensure_fault_tolerance_importable()      # the package sits in the folder 'fault tolerance/'
        missing = [m for m in (meta["module"], "performance") if not _module_importable(m)]
        if missing:
            hint = (" It is stored in the folder 'fault tolerance/', which is not on the import path."
                    if "fault_tolerance" in missing else "")
            return False, f"Python package '{missing[0]}' cannot be imported.{hint}"
        return True, ""

    def list_engines(self, only_available=False):
        engines = []
        for key in ENGINE_ORDER:
            available, reason = self._probe(key)
            if only_available and not available:
                continue
            meta = _CATALOGUE[key]
            modes = list(meta["modes"])
            if not _module_importable("dask"):
                modes = [m for m in modes if m != "distributed"]
            engines.append(EngineInfo(
                key=key, label=meta["label"], available=available, reason=reason,
                description=meta["description"], algorithms=list(meta["algorithms"]),
                fixed_operation=meta["fixed_operation"], modes=modes, size_label=meta["size_label"],
                size_default=meta["size_default"], size_presets=list(meta["size_presets"]),
                supports_scheduling=meta["supports_scheduling"],
                supports_chunk_size=meta["supports_chunk_size"], params=list(meta["params"]),
                dataset_note=meta["dataset_note"]))
        return engines

    def get_engine(self, key):
        for info in self.list_engines():
            if info.key == key:
                return info
        return None

    def get_supported_algorithms(self, engine_key):
        info = self.get_engine(engine_key)
        return list(info.algorithms) if info else []

    def get_supported_parameters(self, engine_key, algorithm=None, mode=None):
        """ParamSpecs that apply to this engine / algorithm / mode."""
        info = self.get_engine(engine_key)
        if info is None:
            return []
        selected = []
        for spec in info.params:
            if spec.when and any((algorithm if k == "algorithm" else None) != v for k, v in spec.when.items()):
                continue
            if spec.modes and mode not in spec.modes:
                continue
            selected.append(spec)
        return selected

    def known_gaps(self):
        return list(BACKEND_GAPS)

    # ------------------------------------------------------------ validation
    @staticmethod
    def _parse_int(raw, name, errors, minimum=1, allow_blank=False):
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            if allow_blank:
                return None
            errors[name] = "Required."
            return None
        try:
            text = str(raw).strip().replace(",", "").replace("_", "")
            if isinstance(raw, float) and not raw.is_integer():
                raise ValueError
            value = int(float(text)) if ("e" in text.lower() and "." not in text) else int(text)
        except (ValueError, OverflowError):
            errors[name] = "Enter a whole number."
            return None
        if value < minimum:
            errors[name] = f"Must be at least {minimum}."
            return None
        return value

    @staticmethod
    def _parse_param(spec, raw, errors):
        """Returns (present, value). Blank = not sent, backend default applies."""
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return False, None
        name = f"param:{spec.key}"
        text = str(raw).strip()
        if spec.kind == "str":
            return True, text.strip('"')
        try:
            if spec.kind == "int":
                value = int(text.replace(",", ""))
            elif spec.kind == "float":
                value = float(text)
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError
            elif spec.kind == "int_list":
                value = [int(p) for p in text.replace(";", ",").split(",") if p.strip()]
                if any(v < 0 for v in value):
                    errors[name] = "Chunk ids must be 0 or greater."
                    return False, None
                return True, value
            else:
                raise ValueError
        except ValueError:
            errors[name] = {"int": "Enter a whole number.", "float": "Enter a number.",
                            "int_list": "Enter whole numbers separated by commas."}.get(spec.kind, "Invalid value.")
            return False, None
        if spec.minimum is not None:
            bad = value <= spec.minimum if spec.exclusive_minimum else value < spec.minimum
            if bad:
                errors[name] = (f"Must be greater than {spec.minimum:g}." if spec.exclusive_minimum
                                else f"Must be at least {spec.minimum:g}.")
                return False, None
        return True, value

    def validate_config(self, form):
        """Validate raw form input (strings are fine).

        Returns ``(ValidationResult, ExperimentConfig | None)``. The config is only built when ``ok``.
        ``form`` keys: engine, algorithm, mode, data_size, n_workers, chunk_size, scheduling,
        repetitions, seed, name, params (dict of raw values by ParamSpec.key).
        """
        errors, warnings = {}, []
        engine_key = form.get("engine")
        info = self.get_engine(engine_key)
        if info is None:
            return ValidationResult(False, {"engine": "Choose an engine."}), None
        if not info.available:
            return ValidationResult(False, {"engine": f"{info.label} is not available: {info.reason}"}), None

        mode = form.get("mode")
        if mode not in MODES:
            errors["mode"] = "Choose an execution mode."
        elif mode not in info.modes:
            errors["mode"] = f"{info.label} does not support {MODE_LABELS[mode]}."

        algorithm = form.get("algorithm") or None
        if info.algorithms:
            if algorithm not in [a for a, _ in info.algorithms]:
                errors["algorithm"] = "Choose an algorithm."
        else:
            algorithm = None

        data_size = self._parse_int(form.get("data_size"), "data_size", errors, 1)
        repetitions = self._parse_int(form.get("repetitions"), "repetitions", errors, 1)
        seed = self._parse_int(form.get("seed"), "seed", errors, 0)
        sequential = mode == "sequential"
        n_workers = 1 if sequential else self._parse_int(form.get("n_workers"), "n_workers", errors, 1)
        chunk_size = None
        if info.supports_chunk_size:
            chunk_size = self._parse_int(form.get("chunk_size"), "chunk_size", errors, 1, allow_blank=True)

        scheduling = form.get("scheduling") or "dynamic"
        if scheduling not in SCHEDULING:
            errors["scheduling"] = "Choose static or dynamic."

        params, specs = {}, self.get_supported_parameters(engine_key, algorithm, mode)
        raw_params = form.get("params") or {}
        for spec in specs:
            present, value = self._parse_param(spec, raw_params.get(spec.key), errors)
            if present:
                params[spec.key] = value

        for spec in info.params:            # a value given for a parameter that does not apply here is an error,
            raw = raw_params.get(spec.key)  # never silently dropped
            if spec.modes and mode not in spec.modes and raw not in (None, "") and str(raw).strip():
                errors[f"param:{spec.key}"] = "Only applies to " + ", ".join(MODE_LABELS[m] for m in spec.modes) + " mode."

        # constraints that the engines enforce later (surfaced now instead of as a failed experiment)
        if "kill_worker_after" in params and scheduling == "static" and info.supports_scheduling:
            errors["param:kill_worker_after"] = "Needs dynamic scheduling (static tasks cannot be recovered)."
        if "kill_worker_after" in params and mode != "distributed":
            errors["param:kill_worker_after"] = "Only applies to Distributed (Dask) mode."

        if errors:
            return ValidationResult(False, errors, warnings), None

        cpu = os.cpu_count() or 1
        if not sequential and n_workers > cpu:
            warnings.append(f"{n_workers} workers is more than the {cpu} CPU cores on this machine.")
        if chunk_size and chunk_size >= data_size:
            warnings.append("Chunk size is not smaller than the data size: there will be a single chunk "
                            "and no parallelism.")
        if engine_key == "monte_carlo" and sequential and data_size >= 10_000_000:
            warnings.append("10M+ simulations in Sequential mode can take several minutes.")
        if engine_key == "graph" and data_size >= 100_000:
            warnings.append("Large graphs use a lot of memory, especially with several workers.")
        if repetitions < MIN_RECOMMENDED_REPETITIONS:
            warnings.append(f"Only {repetitions} repetition(s): use at least {MIN_RECOMMENDED_REPETITIONS} so the "
                            "median / min-max of the execution time is meaningful.")
        if engine_key == "kmeans" and chunk_size is None:
            # P8: the same chunk size in every mode, otherwise speedup compares different work splits
            chunk_size = _runners.default_kmeans_chunk_size(data_size)
            warnings.append(f"Chunk size left blank: {chunk_size:,} is used for every mode. For a fair speedup "
                            "comparison run Sequential, Multiprocessing and Distributed with the same chunk size "
                            "and the same repetitions.")
        if repetitions > 1 and engine_key == "graph" and mode != "sequential":
            warnings.append("Each repetition restarts the worker pool/cluster.")

        config = ExperimentConfig(
            engine=engine_key, mode=mode, data_size=data_size, n_workers=n_workers, chunk_size=chunk_size,
            scheduling=scheduling if info.supports_scheduling else "dynamic", repetitions=repetitions,
            seed=seed, algorithm=algorithm, params=params, name=(form.get("name") or "").strip())
        try:
            config.validate()              # the manager's own rules have the final word
        except ValueError as exc:
            return ValidationResult(False, {"_form": str(exc)}, warnings), None
        return ValidationResult(True, {}, warnings), config

    # ------------------------------------------------------------ capabilities
    def stop_support(self, config):
        """What "Stop" can really do for this configuration (honest, per engine)."""
        if (config.engine == "graph" and config.mode == "distributed"
                and (config.algorithm or "pagerank") in ("pagerank", "degree", "bfs")):
            return StopSupport(True, "task", "Stops the distributed run and cancels unfinished tasks.")
        if config.engine == "graph":
            if config.repetitions > 1:
                return StopSupport(True, "repetition",
                                   "The graph engine can only stop between repetitions; the current "
                                   "repetition runs to its end.")
            return StopSupport(False, "none",
                               "A single-repetition graph run cannot be interrupted (the engine does not "
                               "check for stop requests while it runs).")
        return StopSupport(True, "task", "Stops after the tasks that are currently running finish.")

    def supports_progress(self, engine_key):
        """True when the engine's runner calls progress_cb (graph: distributed mode only)."""
        return engine_key in ("monte_carlo", "fault_tolerance", "graph")

    # ------------------------------------------------------------ running
    def submit_experiment(self, config, progress_cb=None, stop_event=None):
        """Run ``config`` through ``ExperimentManager.run`` (BLOCKING; call it from a worker thread).

        Returns the experiment dict. Engine errors do not raise: they come back as
        ``status == "failed"`` with ``error`` set (manager behaviour).
        """
        return self.manager.run(config, progress_cb=progress_cb, stop_event=stop_event)

    # ------------------------------------------------------------ status / results / history
    def get_experiment_result(self, experiment_id):
        """Full stored experiment dict (config, status, records, fault_events, wall_time, error)."""
        try:
            return self.manager.load(experiment_id)
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            raise AdapterError(f"cannot read experiment {experiment_id!r}: {exc}") from exc

    def get_experiment_status(self, experiment_id):
        exp = self.get_experiment_result(experiment_id)
        if exp is None:
            return None
        return {"id": exp["id"], "status": exp["status"], "error": exp.get("error"),
                "created_at": exp["created_at"], "wall_time": exp.get("wall_time")}

    def get_history(self):
        """One short row per stored experiment, newest first (see ExperimentManager.list_experiments)."""
        for attempt in range(2):          # a file may be mid-write while a run finishes
            try:
                return self.manager.list_experiments()
            except (json.JSONDecodeError, OSError) as exc:
                if attempt:
                    raise AdapterError(f"cannot read the experiment history: {exc}") from exc
                time.sleep(0.1)

    def delete_experiment(self, experiment_id):
        try:
            self.manager.delete(experiment_id)
        except FileNotFoundError:
            return False
        return True

    def compare(self, ids=None):
        """Same as ``manager.compare(ids)`` (``None`` = this session's experiments, ``[]`` = nothing), but the records
        pass through ``comparison_input`` first so ``analysis.build_comparison`` never calls ``fillna("-")`` on a
        float64 column (Pandas4Warning on pandas 3.1; an error under ``-W error``). The result is identical."""
        from performance import analysis
        from ..services.results_model import comparison_input
        if ids is None:
            ids = list(self.manager.session_ids)
        return analysis.build_comparison(comparison_input(self.manager.records(ids)) if ids != [] else [])

    def export_csv(self, path, ids=None):
        return self.manager.export_csv(path, ids)

    def export_pdf(self, path, ids=None):
        """Write the Performance PDF report (``gui.reports``) for ``ids`` (default: every stored experiment).

        The report is built by the GUI's own ``gui.reports`` package. ``manager.export_pdf`` is deliberately
        not used: its charts label workers with ``str(worker_id)[-6:]`` (``pid-16460`` -> ``-16460``) and it
        has no baseline-provenance or N/A handling. An unreadable experiment file aborts the export with an
        ``AdapterError`` naming the file, rather than silently producing a report with a hole in it.
        """
        from .. import reports            # lazy: pulls in matplotlib / pandas only when a PDF is requested
        try:
            if ids is None:
                experiments = self.manager.all_experiments()
                # the manager skips unreadable files (and keeps them untouched); a report must not silently omit them
                skipped = list(getattr(self.manager, "load_errors", None) or [])
                if skipped:
                    detail = "; ".join(f"{e.get('file')}: {e.get('error')}" for e in skipped)
                    raise AdapterError(f"cannot read the stored experiments for the report: {detail}")
            else:
                experiments = [self.manager.load(i) for i in ids]
        except FileNotFoundError as exc:
            raise AdapterError(f"experiment not found: {exc.filename or exc}") from exc
        # ExperimentLoadError (a ValueError) is what the manager raises for a corrupted file
        except (ValueError, OSError, KeyError) as exc:
            raise AdapterError(f"cannot read the stored experiments for the report: {exc}") from exc
        engines = {e.key: e for e in self.list_engines()}
        return reports.export_pdf_report(experiments, path, engines=engines)

    # ------------------------------------------------------------ datasets
    def describe_builtin_dataset(self, engine_key, form=None):
        """Plain-language description of the data the backend will really use."""
        info = self.get_engine(engine_key)
        if info is None:
            return ""
        form = form or {}
        lines = [info.dataset_note]
        if engine_key == "monte_carlo":
            try:
                assets = _count_data_rows(PROJECT_ROOT / "data" / "market_asset_parameters.csv")
                days = _count_data_rows(PROJECT_ROOT / "data" / "market_daily_returns.csv")
                lines.append(f"Market data found: {assets} assets, {days} trading days.")
            except OSError:
                lines.append("Warning: the market data files in data/ could not be read.")
        elif engine_key == "graph":
            lines.append("Generated for every run unless you load network_nodes.csv / network_edges.csv.")
        return "\n".join(lines)

    def inspect_dataset(self, path, engine_key=None):
        """Inspect a local CSV file. For K-Means and Graph the result carries ``param_updates`` that make the run use it
        (``used_by_backend`` True); for the other engines the file is inspected only."""
        result = {"ok": False, "path": str(path), "name": os.path.basename(str(path)), "size_bytes": None,
                  "rows": None, "columns": [], "kind": None, "compatible_engines": [], "errors": [],
                  "warnings": [], "used_by_backend": False}
        try:
            if not os.path.isfile(path):
                result["errors"].append("File not found.")
                return result
            result["size_bytes"] = os.path.getsize(path)
            if result["size_bytes"] == 0:
                result["errors"].append("The file is empty.")
                return result
            if not str(path).lower().endswith((".csv", ".txt")):
                result["warnings"].append("Only CSV files are recognised; the extension is unusual.")
            with open(path, "r", encoding="utf-8-sig", newline="") as handle:
                header = handle.readline().strip()
            columns = [c.strip().strip('"') for c in header.split(",")] if header else []
            if len(columns) < 2:
                result["errors"].append("No comma-separated header row was found.")
                return result
            result["columns"] = columns
            result["rows"] = _count_data_rows(path)
            if result["rows"] == 0:
                result["errors"].append("The file has a header but no data rows.")
        except UnicodeDecodeError:
            result["errors"].append("The file is not valid UTF-8 text.")
            return result
        except OSError as exc:
            result["errors"].append(f"Cannot read the file: {exc}")
            return result

        cols = set(columns)
        if {"source", "target"} <= cols:
            result["kind"], result["compatible_engines"] = "graph edge list", ["graph"]
        elif "annual_expected_return" in cols and "asset_id" in cols:
            result["kind"], result["compatible_engines"] = "market asset parameters", ["monte_carlo"]
        elif "date" in cols and len(columns) > 2:
            result["kind"], result["compatible_engines"] = "market daily returns", ["monte_carlo"]
        elif "node_id" in cols:
            result["kind"], result["compatible_engines"] = "graph node list", ["graph"]
        elif "investor_id" in cols:
            result["kind"], result["compatible_engines"] = "investor profiles", ["kmeans"]
        else:
            result["kind"] = "generic table"
            result["warnings"].append("The columns do not match any dataset this project's engines use.")
        if engine_key and result["compatible_engines"] and engine_key not in result["compatible_engines"]:
            result["errors"].append(f"This looks like a {result['kind']}, which the selected engine does not use "
                                    f"(it is for: {', '.join(result['compatible_engines'])}).")
        if not result["errors"] and engine_key == "kmeans" and "kmeans" in result["compatible_engines"]:
            result["param_updates"] = {"dataset_path": str(path)}
            result["data_size"] = result["rows"]
        elif not result["errors"] and engine_key == "graph" and "graph" in result["compatible_engines"]:
            folder = os.path.dirname(os.path.abspath(path))
            nodes_file, edges_file = (os.path.join(folder, n) for n in ("network_nodes.csv", "network_edges.csv"))
            if not (os.path.isfile(nodes_file) and os.path.isfile(edges_file)):
                result["errors"].append("The graph needs network_nodes.csv AND network_edges.csv in the same folder.")
            else:
                result["param_updates"] = {"dataset_dir": folder}
                result["data_size"] = _count_data_rows(nodes_file)
        result["used_by_backend"] = bool(result.get("param_updates")) and not result["errors"]
        result["ok"] = not result["errors"]
        return result
