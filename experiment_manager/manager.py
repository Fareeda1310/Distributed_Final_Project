"""
Experiment Manager: the one place that runs experiments on any engine, in any
mode, and records the configuration and the results of every experiment.

    manager = ExperimentManager("results")
    exp = manager.run(ExperimentConfig(engine="monte_carlo", mode="multiprocessing",
                                       data_size=1_000_000, n_workers=4))
    manager.list_experiments()            # history (GUI screen 6)
    manager.export_csv("history.csv")
    manager.export_pdf("report.pdf")

Every experiment is saved as one JSON file: <results_dir>/experiments/<id>.json

Reliability rules (Phase 2):
  * ids are collision-resistant (timestamp + full UUID4); old ids still load;
  * running an experiment never modifies the ExperimentConfig it was given;
  * files are written atomically (temp file + replace), so a crash keeps the old file;
  * an unreadable / corrupted file is logged and skipped, never deleted, and never
    prevents the other experiments from loading (see ``manager.load_errors``);
  * every experiment keeps a result summary, the seed, the dataset checksum (where the
    engine has one) and the execution configuration, not only performance metrics.
"""

import copy
import json
import logging
import os
import platform
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime

from . import fault_summary, runners

logger = logging.getLogger("experiment_manager")

MODES = ("sequential", "multiprocessing", "distributed")
SCHEDULING = ("dynamic", "static")
RUN_STATUSES = ("completed", "partial", "failed", "cancelled")
SCHEMA_VERSION = 2          # 1 = Phase 1 files (no schema_version key)


@dataclass
class ExperimentConfig:
    engine: str                      # monte_carlo | graph | kmeans | fault_tolerance
    mode: str = "sequential"         # sequential | multiprocessing | distributed
    data_size: int = 100_000         # simulations / graph nodes / points / tasks
    n_workers: int = 2
    chunk_size: int = None           # None = engine default
    scheduling: str = "dynamic"      # dynamic | static
    repetitions: int = 1
    seed: int = 42
    algorithm: str = None            # graph only: pagerank | degree | bfs | shortest_path
    params: dict = field(default_factory=dict)   # engine specific (n_clusters, kill_worker_after ...)
    name: str = ""

    def validate(self):
        """Raises ValueError for a configuration that makes no sense (before running)."""
        def positive_int(name, value):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if self.engine not in runners.ENGINES:
            raise ValueError(f"unknown engine {self.engine!r}; available: {sorted(runners.ENGINES)}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.scheduling not in SCHEDULING:
            raise ValueError(f"scheduling must be one of {SCHEDULING}")
        for name in ("data_size", "n_workers", "repetitions"):
            positive_int(name, getattr(self, name))
        if self.chunk_size is not None:
            positive_int("chunk_size", self.chunk_size)
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.engine == "graph" and (self.algorithm or "pagerank") not in runners.GRAPH_ALGORITHMS:
            raise ValueError(f"graph algorithm must be one of {runners.GRAPH_ALGORITHMS}")


class ExperimentLoadError(ValueError):
    """A history file exists but is corrupted, incomplete or not an experiment."""


def _json_default(obj):
    """Lets json save numpy numbers / arrays, sets and anything else unusual."""
    if hasattr(obj, "tolist"):          # numpy scalars and arrays
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=str)
    return str(obj)


def _replace(tmp, path):
    """os.replace with a few retries (on Windows another program may hold the file briefly)."""
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def _atomic_write_json(path, obj):
    """Write JSON so that ``path`` is always either the old or the complete new file.

    The text is produced first (a serialisation error touches nothing), written to a
    temporary file next to the target, flushed to disk, then moved over the target.
    """
    text = json.dumps(obj, indent=2, default=_json_default)
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"          # not ".json": never listed as history
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _normalize(exp):
    """Check a loaded experiment and add the keys older (Phase 1) files do not have.

    Raises ValueError if it is not usable. Nothing is written back to disk.
    """
    if not isinstance(exp, dict):
        raise ValueError("the file does not contain a JSON object")
    missing = [k for k in ("id", "config", "records", "status") if k not in exp]
    if missing:
        raise ValueError(f"required keys missing: {missing}")
    if not (isinstance(exp["id"], str) and isinstance(exp["config"], dict)
            and isinstance(exp["records"], list) and isinstance(exp["status"], str)):
        raise ValueError("id / config / records / status have the wrong type")
    exp.setdefault("schema_version", 1)
    exp.setdefault("name", exp["id"])
    exp["created_at"] = str(exp.get("created_at") or "")
    exp.setdefault("error", None)
    exp["fault_events"] = exp.get("fault_events") or []
    exp.setdefault("events_truncated", 0)
    if "fault_summary" not in exp:              # Phase 1 / 2 file: count from its events (None = no events)
        exp["fault_summary"] = fault_summary.summarize_events(exp["fault_events"])
    exp.setdefault("wall_time", None)
    exp.setdefault("execution_config", None)
    exp.setdefault("result_summary", None)
    return exp


def _record_time(rec):
    t = rec.get("execution_time") if isinstance(rec, dict) else None
    return t if isinstance(t, (int, float)) and not isinstance(t, bool) else None


class ExperimentManager:
    def __init__(self, results_dir="results"):
        self.results_dir = results_dir
        self.dir = os.path.join(results_dir, "experiments")
        os.makedirs(self.dir, exist_ok=True)
        self.load_errors = []       # files skipped by the last history read: {"file", "error"}

    # ------------------------------------------------------------------ running
    def run(self, config, progress_cb=None, stop_event=None):
        """Run all repetitions, save the experiment, return it as a dict.

        ``config`` is never modified. Errors inside an engine never crash the caller:
        the experiment is saved with status "failed" and the error message. An invalid
        configuration raises ValueError before anything is run or saved.
        """
        config.validate()
        return self._execute(config, progress_cb, stop_event)

    def _new_id(self):
        while True:
            exp_id = f"exp_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex}"
            if not os.path.exists(self._path(exp_id)):
                return exp_id

    def _execute(self, config, progress_cb, stop_event):
        exp_id = self._new_id()
        cfg = copy.deepcopy(config)          # engines work on a private copy
        cfg.name = config.name or exp_id
        exp = {"schema_version": SCHEMA_VERSION, "id": exp_id, "name": cfg.name,
               "created_at": datetime.now().isoformat(timespec="microseconds"),
               "config": asdict(config), "status": "running", "error": None,
               "records": [], "fault_events": [], "events_truncated": 0, "fault_summary": None,
               "wall_time": None, "execution_config": None, "result_summary": None}

        runner = runners.ENGINES[cfg.engine]
        statuses, runs, interrupted, t0 = [], [], False, time.perf_counter()
        all_events = []                      # events of EVERY repetition, each tagged with its repetition

        for rep in range(1, cfg.repetitions + 1):
            if stop_event is not None and stop_event.is_set():
                statuses.append("cancelled")
                break
            try:
                out = self._checked(runner(copy.deepcopy(cfg), progress_cb, stop_event))
            except KeyboardInterrupt:
                exp["error"] = exp["error"] or "interrupted (KeyboardInterrupt)"
                statuses.append("cancelled")
                interrupted = True
                break
            except Exception as exc:        # noqa: BLE001  (engine error -> failed experiment)
                error = f"{type(exc).__name__}: {exc}"
                exp["error"] = exp["error"] or error
                runs.append({"repetition": rep, "status": "failed", "error": error, "summary": None})
                statuses.append("failed")
                break

            statuses.append(out["status"])
            runs.append({"repetition": rep, "status": out["status"], "error": out["error"],
                         "summary": out["summary"]})
            if out["status"] in ("completed", "partial"):
                exp["records"].append(out["record"])
            all_events.extend(fault_summary.tag_events(out["fault_events"], rep))
            if out["status"] == "failed":       # reported (not raised): later repetitions still run
                exp["error"] = exp["error"] or out["error"] or "the engine reported status 'failed'"
            if out["status"] == "cancelled":
                break

        exp["fault_summary"] = fault_summary.summarize_events(all_events)       # counts everything, also what is cut
        exp["fault_events"], exp["events_truncated"] = fault_summary.cap_events(all_events)
        exp["wall_time"] = time.perf_counter() - t0
        exp["status"] = self._overall_status(statuses, cfg.repetitions)
        exp["execution_config"] = self._execution_config(cfg, exp["records"])
        exp["result_summary"] = self._result_summary(cfg, runs, exp["records"])
        try:
            self._save(exp)
        except Exception as exc:            # noqa: BLE001  (keep the result usable in memory)
            logger.error("could not save experiment %s: %s", exp_id, exc)
            exp["save_error"] = f"{type(exc).__name__}: {exc}"
        if interrupted:
            raise KeyboardInterrupt
        return exp

    @staticmethod
    def _checked(out):
        """Validate what an engine runner returned (ValueError -> the experiment fails)."""
        if not isinstance(out, dict):
            raise ValueError(f"the engine runner returned {type(out).__name__}, expected a dict")
        status, record = out.get("status"), out.get("record")
        if status not in RUN_STATUSES:
            raise ValueError(f"the engine runner returned an unknown status {status!r}")
        if status in ("completed", "partial") and not isinstance(record, dict):
            raise ValueError(f"the engine reported {status!r} but returned no run record")
        summary = out.get("summary")
        return {"status": status, "record": record, "error": out.get("error"),
                "fault_events": out.get("fault_events") or [],
                "summary": summary if isinstance(summary, dict) else None}

    @staticmethod
    def _overall_status(statuses, repetitions):
        if "cancelled" in statuses:
            return "cancelled"
        if statuses and all(s == "failed" for s in statuses):
            return "failed"
        if "failed" in statuses or "partial" in statuses:
            return "partial"
        return "completed" if len(statuses) == repetitions else "partial"

    @staticmethod
    def _execution_config(cfg, records):
        """What was requested, what the engine actually used, and where it ran."""
        first = records[0] if records else {}
        effective = {k: first.get(k) for k in ("mode", "n_workers", "chunk_size", "scheduling", "n_tasks")}
        return {"requested": asdict(cfg), "effective": effective if records else None,
                "seed": cfg.seed, "repetitions": cfg.repetitions,
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "cpu_count": os.cpu_count()}}

    @staticmethod
    def _result_summary(cfg, runs, records):
        """Per-repetition algorithm summaries (compact; never the raw dataset)."""
        checksum = None
        for run in runs:
            checksum = checksum or (run["summary"] or {}).get("dataset_checksum")
        for rec in records:
            checksum = checksum or (rec.get("extra") or {}).get("dataset_checksum")
        return {"engine": cfg.engine, "algorithm": cfg.algorithm, "seed": cfg.seed,
                "dataset_checksum": checksum, "runs": runs}

    def run_async(self, config, progress_cb=None, on_finish=None):
        """Run in a background thread so the GUI stays responsive.

        Returns (thread, stop_event); the GUI's Stop button calls stop_event.set().
        """
        stop_event = threading.Event()

        def target():
            exp = self.run(config, progress_cb, stop_event)
            if on_finish:
                on_finish(exp)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        return thread, stop_event

    def run_many(self, configs, progress=None, stop_event=None):
        """Run several configurations one after another.

        Returns one experiment dict per configuration, in the same order. Experiments
        are independent: an invalid configuration or a failing engine only fails its own
        experiment (saved with status "failed" and the error). Once ``stop_event`` is set
        the experiment in progress ends as "cancelled" and every remaining configuration
        is returned (and saved) as "cancelled" without being run.
        """
        configs = list(configs)
        experiments = []
        for i, cfg in enumerate(configs, 1):
            cancelled = stop_event is not None and stop_event.is_set()
            if progress and not cancelled:
                try:
                    progress(i, len(configs), cfg)
                except Exception as exc:        # noqa: BLE001  (a GUI callback must not kill the batch)
                    logger.warning("progress callback failed: %s", exc)
            try:
                cfg.validate()
                experiments.append(self._execute(cfg, None, stop_event))
            except KeyboardInterrupt:
                raise
            except Exception as exc:            # noqa: BLE001
                experiments.append(self._failed_experiment(cfg, exc))
        return experiments

    def _failed_experiment(self, config, exc):
        """A saved "failed" experiment for a configuration that could not even start."""
        exp_id = self._new_id()
        cfg = {f.name: getattr(config, f.name, None) for f in fields(ExperimentConfig)}
        cfg["params"] = cfg["params"] if isinstance(cfg["params"], dict) else {}
        error = f"{type(exc).__name__}: {exc}"
        exp = {"schema_version": SCHEMA_VERSION, "id": exp_id, "name": cfg["name"] or exp_id,
               "created_at": datetime.now().isoformat(timespec="microseconds"),
               "config": cfg, "status": "failed", "error": error, "records": [],
               "fault_events": [], "events_truncated": 0, "fault_summary": None,
               "wall_time": 0.0, "execution_config": None,
               "result_summary": {"engine": cfg["engine"], "algorithm": cfg["algorithm"],
                                  "seed": cfg["seed"], "dataset_checksum": None,
                                  "runs": [{"repetition": 1, "status": "failed", "error": error,
                                            "summary": None}]}}
        try:
            self._save(exp)
        except Exception as save_exc:           # noqa: BLE001
            logger.error("could not save experiment %s: %s", exp_id, save_exc)
            exp["save_error"] = f"{type(save_exc).__name__}: {save_exc}"
        return exp

    # ------------------------------------------------------------------ history
    def _path(self, exp_id):
        return os.path.join(self.dir, f"{exp_id}.json")

    def _save(self, exp):
        _atomic_write_json(self._path(exp["id"]), exp)

    @staticmethod
    def _read(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            raise
        except (OSError, ValueError) as exc:    # JSONDecodeError / UnicodeDecodeError are ValueErrors
            raise ExperimentLoadError(f"cannot read {path}: {type(exc).__name__}: {exc}") from exc
        try:
            return _normalize(data)
        except ValueError as exc:
            raise ExperimentLoadError(f"{path}: {exc}") from exc

    def load(self, exp_id):
        """One experiment. FileNotFoundError if it does not exist, ExperimentLoadError
        (a ValueError) if its file is corrupted."""
        return self._read(self._path(exp_id))

    def delete(self, exp_id):
        os.remove(self._path(exp_id))

    def _skip(self, path, exc):
        logger.warning("skipping unreadable experiment file %s: %s", path, exc)
        self.load_errors.append({"file": path, "error": str(exc)})

    def all_experiments(self):
        """Full experiments, newest first.

        Corrupted files are skipped with a warning (logger "experiment_manager") and
        listed in ``self.load_errors``; they are never deleted or modified.
        """
        self.load_errors = []
        exps = []
        for name in sorted(os.listdir(self.dir)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(self.dir, name)
            try:
                exps.append(self._read(path))
            except (ExperimentLoadError, FileNotFoundError) as exc:
                self._skip(path, exc)
        return sorted(exps, key=lambda e: (e["created_at"], e["id"]), reverse=True)

    def _experiments(self, ids=None):
        """All experiments, or the listed ones (a missing / corrupted id is skipped with a warning)."""
        if ids is None:
            return self.all_experiments()
        self.load_errors, exps = [], []
        for exp_id in ids:
            try:
                exps.append(self.load(exp_id))
            except (ExperimentLoadError, FileNotFoundError) as exc:
                self._skip(self._path(exp_id), exc)
        return exps

    def list_experiments(self):
        """One short row per experiment (for the history table)."""
        rows = []
        for e in self.all_experiments():
            c = e["config"]
            times = [t for t in map(_record_time, e["records"]) if t is not None]
            engine = c.get("engine")
            rows.append({"id": e["id"], "name": e["name"], "created_at": e["created_at"],
                         "engine": engine if not c.get("algorithm") else f"{engine}/{c['algorithm']}",
                         "mode": c.get("mode"), "n_workers": c.get("n_workers"),
                         "data_size": c.get("data_size"), "chunk_size": c.get("chunk_size"),
                         "status": e["status"],
                         "avg_time": sum(times) / len(times) if times else None, "error": e["error"]})
        return rows

    def records(self, ids=None):
        """All run records (optionally of some experiments) for analysis / charts."""
        return [r for e in self._experiments(ids) for r in e["records"]]

    def compare(self, ids=None, include=()):
        """DataFrame with speedup / efficiency (Member 6's analysis).

        By default only completed, non-fault-injected experiments are compared, and each
        run is compared with a sequential run of the same workload only (see
        ``comparison``). ``include`` adds categories back: any of "partial", "failed",
        "cancelled", "fault_injected" (a name, a list of names, or "all").
        """
        from . import comparison
        return comparison.build_comparison(self._experiments(ids), include)

    # ------------------------------------------------------------------ export
    def export_csv(self, path, ids=None):
        from .export import export_history_csv
        return export_history_csv(self._experiments(ids), path)

    def export_comparison_csv(self, path, ids=None, include=()):
        from performance import analysis
        return analysis.export_csv(self.compare(ids, include), path)

    def export_pdf(self, path, ids=None, title="Distributed Computing - Performance Report"):
        from .export import export_pdf_report
        return export_pdf_report(self._experiments(ids), path, title)
