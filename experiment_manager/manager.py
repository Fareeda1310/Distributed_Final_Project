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
"""

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import runners

MODES = ("sequential", "multiprocessing", "distributed")
SCHEDULING = ("dynamic", "static")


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


def _json_default(obj):
    """Lets json save numpy numbers and anything else unusual."""
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


class ExperimentManager:
    def __init__(self, results_dir="results"):
        self.results_dir = results_dir
        self.dir = os.path.join(results_dir, "experiments")
        os.makedirs(self.dir, exist_ok=True)
        self.session_ids = []            # experiments run by THIS manager object (current session)

    # ------------------------------------------------------------------ running
    def run(self, config, progress_cb=None, stop_event=None):
        """Run all repetitions, save the experiment, return it as a dict.

        Errors inside an engine never crash the caller: the experiment is saved
        with status "failed" and the error message.
        """
        config.validate()
        exp_id = f"exp_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"
        exp = {"id": exp_id, "name": config.name or exp_id, "created_at": datetime.now().isoformat(timespec="seconds"),
               "config": asdict(config), "status": "running", "error": None,
               "records": [], "fault_events": [], "wall_time": None}
        config.name = exp["name"]
        self.session_ids.append(exp_id)

        runner = runners.ENGINES[config.engine]
        statuses, t0 = [], time.perf_counter()

        for rep in range(config.repetitions):
            if stop_event is not None and stop_event.is_set():
                statuses.append("cancelled")
                break
            try:
                out = runner(config, progress_cb, stop_event)
            except Exception as exc:        # noqa: BLE001  (engine error -> failed experiment)
                exp["error"] = f"{type(exc).__name__}: {exc}"
                statuses.append("failed")
                break
            statuses.append(out["status"])
            if out["status"] in ("completed", "partial"):
                exp["records"].append(out["record"])
            if out["fault_events"]:
                exp["fault_events"] = out["fault_events"]
            if out["status"] == "cancelled":
                break

        exp["wall_time"] = time.perf_counter() - t0
        exp["status"] = self._overall_status(statuses, config.repetitions)
        self._save(exp)
        return exp

    @staticmethod
    def _overall_status(statuses, repetitions):
        if "cancelled" in statuses:
            return "cancelled"
        if statuses and all(s == "failed" for s in statuses):
            return "failed"
        if "failed" in statuses or "partial" in statuses:
            return "partial"
        return "completed" if len(statuses) == repetitions else "partial"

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
        """Run several configurations one after another."""
        experiments = []
        for i, cfg in enumerate(configs, 1):
            if stop_event is not None and stop_event.is_set():
                break
            if progress:
                progress(i, len(configs), cfg)
            experiments.append(self.run(cfg, stop_event=stop_event))
        return experiments

    # ------------------------------------------------------------------ history
    def _path(self, exp_id):
        return os.path.join(self.dir, f"{exp_id}.json")

    def _save(self, exp):
        with open(self._path(exp["id"]), "w", encoding="utf-8") as f:
            json.dump(exp, f, indent=2, default=_json_default)

    def load(self, exp_id):
        with open(self._path(exp_id), encoding="utf-8") as f:
            return json.load(f)

    def delete(self, exp_id):
        os.remove(self._path(exp_id))

    def all_experiments(self):
        """Full experiments, newest first."""
        names = [n for n in os.listdir(self.dir) if n.endswith(".json")]
        exps = [self.load(n[:-5]) for n in names]
        return sorted(exps, key=lambda e: e["created_at"], reverse=True)

    def list_experiments(self):
        """One short row per experiment (for the history table)."""
        rows = []
        for e in self.all_experiments():
            c, times = e["config"], [r["execution_time"] for r in e["records"]]
            rows.append({"id": e["id"], "name": e["name"], "created_at": e["created_at"],
                         "engine": c["engine"] if not c.get("algorithm") else f"{c['engine']}/{c['algorithm']}",
                         "mode": c["mode"], "n_workers": c["n_workers"], "data_size": c["data_size"],
                         "chunk_size": c["chunk_size"], "status": e["status"],
                         "avg_time": sum(times) / len(times) if times else None, "error": e["error"]})
        return rows

    def records(self, ids=None):
        """All run records (optionally of some experiments) for analysis / charts."""
        exps = self.all_experiments() if ids is None else [self.load(i) for i in ids]
        return [r for e in exps for r in e["records"]]

    def compare(self, ids=None, include_history=False):
        """DataFrame with speedup / efficiency (Member 6's analysis).

        Default: the experiments of the CURRENT SESSION only, so runs from other days or machines
        are never mixed into a speedup. Pass ``ids`` for chosen experiments or
        ``include_history=True`` for everything saved. Partial / fault-injected runs are excluded
        by ``analysis.build_comparison`` (see ``df.attrs["excluded"]``)."""
        from performance import analysis
        if ids is None and not include_history:
            ids = list(self.session_ids)
        return analysis.build_comparison(self.records(ids) if ids != [] else [])

    # ------------------------------------------------------------------ export
    def export_csv(self, path, ids=None):
        from .export import export_history_csv
        exps = self.all_experiments() if ids is None else [self.load(i) for i in ids]
        return export_history_csv(exps, path)

    def export_comparison_csv(self, path, ids=None):
        from performance import analysis
        return analysis.export_csv(self.compare(ids), path)

    def export_pdf(self, path, ids=None, title="Distributed Computing - Performance Report"):
        from .export import export_pdf_report
        exps = self.all_experiments() if ids is None else [self.load(i) for i in ids]
        return export_pdf_report(exps, path, title)
