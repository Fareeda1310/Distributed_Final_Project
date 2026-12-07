"""Phase 2 tests: Experiment Manager reliability. Run:  python -m pytest experiment_manager -v

Most tests use a small fake engine ("p2_fake") with scripted behaviour, so timings,
statuses and failures are exact and the tests are fast. The result-summary tests use
the real K-Means / Monte Carlo / graph / fault-tolerance engines.
"""

import copy
import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime

import pytest

import experiment_manager                       # noqa: F401  (imports monte_carlo before numpy)
from experiment_manager import ExperimentConfig, ExperimentManager, register_engine
from experiment_manager import manager as manager_module
from experiment_manager.manager import ExperimentLoadError
from performance import make_record

LEGACY_FILE = os.path.join(os.path.dirname(__file__), "data", "phase1_experiment.json")


# ---------------------------------------------------------------- a scripted fake engine
_CALLS, _CTL, _NAMES = {}, {}, iter(range(10 ** 9))


def _p2_fake(cfg, progress_cb=None, stop_event=None):
    """Behaviour is scripted per config NAME (see ``fake``) so that ``params`` - which are part
    of what makes two runs comparable - stay under the test's control.
    controls: time, status, script (status per repetition), raise, no_record, bad_status,
    not_dict, mutate, summary, events, error."""
    p = _CTL.get(cfg.name, {})
    if p.get("mutate"):                                  # a misbehaving engine edits its config
        cfg.params["touched"] = True
        cfg.params["nested"].append("x")
        cfg.name = "renamed-by-engine"
    if p.get("raise") == "interrupt":
        raise KeyboardInterrupt
    if p.get("raise"):
        raise RuntimeError(p["raise"])
    if p.get("not_dict"):
        return None
    status = p.get("status", "completed")
    if "script" in p:
        n = _CALLS[cfg.name] = _CALLS.get(cfg.name, 0) + 1
        status = p["script"][n - 1]
    if p.get("bad_status"):
        status = "weird"
    record = None if p.get("no_record") else make_record(
        "p2_fake", cfg.mode, 1 if cfg.mode == "sequential" else cfg.n_workers, cfg.data_size,
        p.get("time", 1.0), experiment=cfg.name,
        chunk_size=cfg.chunk_size, scheduling=cfg.scheduling)
    out = {"record": record, "status": status, "fault_events": p.get("events", [])}
    if "summary" in p:
        out["summary"] = p["summary"]
    if "error" in p:
        out["error"] = p["error"]
    return out


register_engine("p2_fake", _p2_fake)


def fake(mode="sequential", workers=1, size=1000, seed=42, repetitions=1, params=None, **controls):
    """A config for the fake engine. ``controls`` script its behaviour (stored under a unique
    name); ``params`` are the real engine parameters (shared, not copied, on purpose)."""
    name = f"fake-{next(_NAMES)}"
    _CTL[name] = controls
    return ExperimentConfig(engine="p2_fake", mode=mode, n_workers=workers, data_size=size, seed=seed,
                            repetitions=repetitions, name=name, params={} if params is None else params)


def km(mode="sequential", workers=1, size=2_000, **kw):
    params = kw.pop("params", {"n_clusters": 3, "max_iterations": 50})
    return ExperimentConfig(engine="kmeans", mode=mode, n_workers=workers, data_size=size, params=params, **kw)


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(str(tmp_path / "results"))


def files(manager, suffix):
    return [n for n in os.listdir(manager.dir) if n.endswith(suffix)]


# ================================================================ 1. result persistence
def test_kmeans_summary_survives_save_and_load(manager):
    exp = manager.run(km(seed=7, name="persist"))
    reloaded = ExperimentManager(manager.results_dir).load(exp["id"])       # "restart"

    summary = reloaded["result_summary"]
    run = summary["runs"][0]
    assert summary["engine"] == "kmeans" and summary["seed"] == 7
    assert run["status"] == "completed" and run["repetition"] == 1
    s = run["summary"]
    assert s["n_clusters"] == 3 and s["converged"] is True and s["inertia"] > 0
    assert sum(s["cluster_sizes"]) == 2_000 and len(s["centroids"]) == 3
    assert s["seed"] == 7 and s["tolerance"] == pytest.approx(1e-4)
    # dataset checksum is kept both at the top of the summary and in the engine summary
    assert summary["dataset_checksum"] and summary["dataset_checksum"] == s["dataset_checksum"]
    # execution configuration: what was asked for, what was used, where
    ec = reloaded["execution_config"]
    assert ec["requested"]["data_size"] == 2_000 and ec["seed"] == 7
    assert ec["effective"]["mode"] == "sequential" and ec["effective"]["n_workers"] == 1
    assert ec["environment"]["python"]
    assert reloaded["schema_version"] == manager_module.SCHEMA_VERSION and reloaded["status"] == "completed"


def test_summary_does_not_store_raw_data(manager):
    exp = manager.run(km(size=20_000))
    size = os.path.getsize(manager._path(exp["id"]))
    assert size < 60_000                                       # 20k points, but a small file
    text = open(manager._path(exp["id"]), encoding="utf-8").read()
    assert '"labels"' not in text and '"features"' not in text


def test_monte_carlo_summary_is_saved(manager):
    cfg = ExperimentConfig(engine="monte_carlo", data_size=20_000, seed=5)
    exp = manager.run(cfg)
    s = manager.load(exp["id"])["result_summary"]["runs"][0]["summary"]
    assert s["statistics_available"] is True and s["n_simulations"] == 20_000
    assert {"mean_return", "std_return", "probability_of_loss", "var", "expected_shortfall"} <= set(s)
    assert manager.load(exp["id"])["result_summary"]["seed"] == 5


@pytest.mark.parametrize("algorithm, expected", [
    ("pagerank", {"iterations_run", "converged", "top_nodes"}),
    ("degree", {"max_degree", "mean_degree", "top_nodes"}),
    ("bfs", {"num_sources", "total_visited"}),
    ("shortest_path", {"num_pairs", "paths_found"}),
])
def test_graph_summary_is_saved(manager, algorithm, expected):
    exp = manager.run(ExperimentConfig(engine="graph", algorithm=algorithm, data_size=300))
    assert exp["status"] == "completed"
    s = manager.load(exp["id"])["result_summary"]["runs"][0]["summary"]
    assert s["algorithm"] == algorithm and s["num_nodes"] == 300 and expected <= set(s)


def test_fault_tolerance_summary_is_saved(manager):
    exp = manager.run(ExperimentConfig(engine="fault_tolerance", mode="distributed", data_size=6, n_workers=2))
    assert exp["status"] == "completed"
    s = manager.load(exp["id"])["result_summary"]["runs"][0]["summary"]
    assert s["n_tasks"] == 6 and s["completed_tasks"] == 6 and s["lost_tasks"] == 0
    assert len(s["results_checksum"]) == 16


def test_summary_is_identical_for_every_mode(manager):
    """The saved summary lets a reader check that the modes computed the same thing."""
    seq = manager.run(km(seed=7))["result_summary"]
    par = manager.run(km(mode="multiprocessing", workers=2, chunk_size=500, seed=7))["result_summary"]
    dist = manager.run(km(mode="distributed", workers=2, chunk_size=500, seed=7))["result_summary"]
    assert seq["dataset_checksum"] == par["dataset_checksum"] == dist["dataset_checksum"]
    a, b, c = (r["runs"][0]["summary"] for r in (seq, par, dist))
    assert a["cluster_sizes"] == b["cluster_sizes"] == c["cluster_sizes"]
    assert a["inertia"] == pytest.approx(b["inertia"], rel=1e-8) == pytest.approx(c["inertia"], rel=1e-8)


def test_custom_engine_summary_and_missing_summary(manager):
    with_summary = manager.run(fake(summary={"answer": 42}))
    without = manager.run(fake())
    assert manager.load(with_summary["id"])["result_summary"]["runs"][0]["summary"] == {"answer": 42}
    assert manager.load(without["id"])["result_summary"]["runs"][0]["summary"] is None   # still fine


def test_failed_run_keeps_error_in_summary(manager):
    exp = manager.run(fake(**{"raise": "boom"}))
    run = manager.load(exp["id"])["result_summary"]["runs"][0]
    assert exp["status"] == "failed" and run["status"] == "failed" and "boom" in run["error"]


# ================================================================ 2. unique ids
class _FrozenTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 6, 10, 0, 0)


def test_ids_do_not_collide_within_one_second(manager, monkeypatch):
    monkeypatch.setattr(manager_module, "datetime", _FrozenTime)          # identical timestamps
    ids = [manager.run(fake())["id"] for _ in range(300)]
    assert len(set(ids)) == 300
    assert len(files(manager, ".json")) == 300
    assert all(len(i.rsplit("_", 1)[1]) == 32 for i in ids)               # full UUID4 hex


def test_new_id_never_reuses_an_existing_file(manager, monkeypatch):
    monkeypatch.setattr(manager_module, "datetime", _FrozenTime)
    first, second = uuid.UUID(int=1), uuid.UUID(int=2)
    taken = os.path.join(manager.dir, f"exp_20261206_100000_{first.hex}.json")
    open(taken, "w").write("{}")
    sequence = iter([first, second])
    monkeypatch.setattr(manager_module.uuid, "uuid4", lambda: next(sequence))
    assert manager._new_id().endswith(second.hex)


def test_ids_of_a_batch_are_unique_with_a_shared_config(manager):
    cfg = fake()
    exps = manager.run_many([cfg] * 10)
    assert len({e["id"] for e in exps}) == 10


def test_phase1_history_file_still_loads(manager):
    shutil.copy(LEGACY_FILE, os.path.join(manager.dir, "exp_20261206_000725_549b.json"))
    legacy = manager.load("exp_20261206_000725_549b")                    # old short id format
    assert legacy["status"] == "completed" and legacy["name"] == "phase1-legacy"
    assert legacy["schema_version"] == 1 and legacy["result_summary"] is None and legacy["execution_config"] is None
    assert legacy["records"][0]["extra"]["inertia"] > 0                  # old metadata still there
    assert [r["id"] for r in manager.list_experiments()] == ["exp_20261206_000725_549b"]
    assert not manager.compare().empty
    manager.export_csv(os.path.join(manager.results_dir, "h.csv"))
    manager.export_pdf(os.path.join(manager.results_dir, "r.pdf"))
    new = manager.run(km())                                              # old and new coexist
    assert {r["id"] for r in manager.list_experiments()} == {"exp_20261206_000725_549b", new["id"]}


def test_list_experiments_keeps_phase1_columns(manager):
    manager.run(fake())
    assert set(manager.list_experiments()[0]) == {
        "id", "name", "created_at", "engine", "mode", "n_workers", "data_size", "chunk_size",
        "status", "avg_time", "error"}


# ================================================================ 3. configuration immutability
def test_run_does_not_modify_the_config(manager):
    cfg = ExperimentConfig(engine="p2_fake", params={"nested": ["a"], "level": {"deep": [1]}})
    before = copy.deepcopy(cfg)
    exp = manager.run(cfg)
    assert cfg == before and cfg.name == "" and cfg.params == {"nested": ["a"], "level": {"deep": [1]}}
    assert exp["name"] == exp["id"]                          # the experiment still gets a name
    assert exp["records"][0]["experiment"] == exp["id"]


def test_engine_that_mutates_its_config_cannot_change_the_original(manager):
    cfg = fake(repetitions=2, params={"nested": ["a"]}, mutate=True)
    before = copy.deepcopy(cfg)
    exp = manager.run(cfg)
    assert exp["status"] == "completed"
    assert cfg == before and cfg.params["nested"] == ["a"] and cfg.name.startswith("fake-")
    assert "touched" not in cfg.params
    # ... and repetition 2 did not see repetition 1's edits either
    assert exp["config"]["params"]["nested"] == ["a"]


def test_same_config_object_run_twice_gets_independent_names(manager):
    cfg = ExperimentConfig(engine="p2_fake")
    a, b = manager.run(cfg), manager.run(cfg)
    assert a["name"] == a["id"] and b["name"] == b["id"] and a["name"] != b["name"]
    assert cfg.name == ""


def test_configs_sharing_a_params_dict_stay_independent(manager):
    shared = {"nested": ["a"]}
    exps = manager.run_many([fake(params=shared, mutate=True) for _ in range(3)])
    assert all(e["status"] == "completed" for e in exps)
    assert shared == {"nested": ["a"]}                        # three engines "mutated" it, none succeeded


def test_real_engine_leaves_config_untouched(manager):
    cfg = km(seed=3)
    before = copy.deepcopy(cfg)
    manager.run(cfg)
    assert cfg == before


# ================================================================ 4. atomic persistence
def test_save_leaves_a_complete_file_and_no_temp_files(manager):
    exp = manager.run(fake())
    assert files(manager, ".tmp") == [] and files(manager, ".json") == [exp["id"] + ".json"]
    assert json.load(open(manager._path(exp["id"]), encoding="utf-8"))["id"] == exp["id"]


def test_failed_replace_keeps_the_previous_file(manager, monkeypatch):
    exp = manager.run(fake(time=1.0))
    path = manager._path(exp["id"])
    original = open(path, "rb").read()

    def broken_replace(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", broken_replace)
    changed = dict(manager.load(exp["id"]), status="failed")
    with pytest.raises(OSError):
        manager._save(changed)
    assert open(path, "rb").read() == original               # old data intact
    assert files(manager, ".tmp") == []                      # no temp file left behind
    assert manager.load(exp["id"])["status"] == "completed"


def test_interrupt_during_write_keeps_the_previous_file(manager, monkeypatch):
    exp = manager.run(fake())
    path = manager._path(exp["id"])
    original = open(path, "rb").read()

    def interrupted(fd):
        raise KeyboardInterrupt
    monkeypatch.setattr(os, "fsync", interrupted)            # "Ctrl-C" while the temp file is written
    with pytest.raises(KeyboardInterrupt):
        manager._save(dict(manager.load(exp["id"]), name="new name"))
    assert open(path, "rb").read() == original and files(manager, ".tmp") == []


def test_first_save_interrupted_leaves_no_partial_file(manager, monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        manager._save({"id": "exp_x", "config": {}, "records": [], "status": "completed"})
    assert os.listdir(manager.dir) == []


def test_serialisation_error_touches_nothing(manager, monkeypatch):
    exp = manager.run(fake())
    original = open(manager._path(exp["id"]), "rb").read()
    monkeypatch.setattr(manager_module.json, "dumps", lambda *a, **k: (_ for _ in ()).throw(TypeError("x")))
    with pytest.raises(TypeError):
        manager._save(dict(exp))
    assert open(manager._path(exp["id"]), "rb").read() == original and files(manager, ".tmp") == []


def test_run_survives_a_save_failure(manager, monkeypatch, caplog):
    monkeypatch.setattr(os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("read-only disk")))
    with caplog.at_level(logging.ERROR, logger="experiment_manager"):
        exp = manager.run(fake())
    assert exp["status"] == "completed" and "read-only disk" in exp["save_error"]   # result not lost
    assert "could not save" in caplog.text and files(manager, ".tmp") == []


def test_replace_is_retried_when_the_file_is_briefly_locked(manager, monkeypatch):
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("locked by another program")
        return real(src, dst)
    monkeypatch.setattr(os, "replace", flaky)
    exp = manager.run(fake())
    assert "save_error" not in exp and len(calls) == 3 and manager.load(exp["id"])["status"] == "completed"


def test_numpy_values_are_saved(manager):
    import numpy as np
    exp = manager.run(fake(summary={"scalar": np.float64(1.5), "array": np.arange(3), "n": np.int64(4)}))
    assert manager.load(exp["id"])["result_summary"]["runs"][0]["summary"] == {
        "scalar": 1.5, "array": [0, 1, 2], "n": 4}


# ================================================================ 5. corrupted history
def _corrupt_files(manager):
    bad = {
        "truncated.json": b'{"id": "exp_a", "config": {"engine": "p2_fa',
        "empty.json": b"",
        "list.json": b"[1, 2, 3]",
        "missing_keys.json": json.dumps({"id": "exp_b", "status": "completed"}).encode(),
        "wrong_types.json": json.dumps({"id": "exp_c", "config": [], "records": {}, "status": 1}).encode(),
        "binary.json": b"\xff\xfe\x00\x80garbage",
    }
    for name, content in bad.items():
        with open(os.path.join(manager.dir, name), "wb") as f:
            f.write(content)
    return bad


def test_corrupted_files_do_not_stop_valid_history_from_loading(manager, caplog):
    good = [manager.run(fake()) for _ in range(3)]
    bad = _corrupt_files(manager)
    open(os.path.join(manager.dir, "exp_half.json.1234abcd.tmp"), "w").write('{"half')   # leftover temp file

    with caplog.at_level(logging.WARNING, logger="experiment_manager"):
        loaded = manager.all_experiments()
    assert {e["id"] for e in loaded} == {e["id"] for e in good}
    assert len(manager.list_experiments()) == 3 and not manager.compare().empty

    assert {os.path.basename(e["file"]) for e in manager.load_errors} == set(bad)    # nothing hidden
    assert all(e["error"] for e in manager.load_errors)
    for name in bad:
        assert name in caplog.text
    assert sum(r.levelno == logging.WARNING for r in caplog.records) >= len(bad)


def test_corrupted_files_are_never_deleted_or_changed(manager):
    bad = _corrupt_files(manager)
    manager.run(fake())
    manager.all_experiments(); manager.list_experiments(); manager.compare()
    for name, content in bad.items():
        assert open(os.path.join(manager.dir, name), "rb").read() == content


def test_loading_a_corrupted_experiment_directly_is_a_clear_error(manager):
    _corrupt_files(manager)
    with pytest.raises(ExperimentLoadError) as info:
        manager.load("truncated")
    assert "truncated.json" in str(info.value)
    assert isinstance(info.value, ValueError)                 # old code catching ValueError still works
    with pytest.raises(FileNotFoundError):
        manager.load("does_not_exist")


def test_explicit_ids_skip_a_corrupted_one_with_a_warning(manager, caplog):
    a, b = manager.run(fake()), manager.run(fake())
    open(manager._path(b["id"]), "w").write("{broken")
    with caplog.at_level(logging.WARNING, logger="experiment_manager"):
        assert len(manager.records([a["id"], b["id"], "missing_id"])) == 1
    assert b["id"] in caplog.text and "missing_id" in caplog.text
    assert len(manager.load_errors) == 2


def test_exports_work_with_corrupted_files_present(manager, tmp_path):
    manager.run(fake()); _corrupt_files(manager)
    manager.export_csv(str(tmp_path / "h.csv"))
    manager.export_comparison_csv(str(tmp_path / "c.csv"))
    manager.export_pdf(str(tmp_path / "r.pdf"))
    assert open(str(tmp_path / "r.pdf"), "rb").read(4) == b"%PDF"


# ================================================================ 6. batch reliability
def test_run_many_mixed_success_and_failure(manager):
    configs = [
        fake(time=1.0),                                                   # 0 ok
        km(params={"n_clusters": 5000}, size=1000),                       # 1 engine rejects it -> failed
        ExperimentConfig(engine="p2_fake", data_size=-5),                 # 2 invalid configuration
        fake(**{"raise": "engine crashed"}),                              # 3 raises
        fake(no_record=True),                                             # 4 "completed" without a record
        fake(bad_status=True),                                            # 5 unknown status
        fake(not_dict=True),                                              # 6 returns garbage
        fake(status="failed", error="all chunks failed"),                 # 7 reports failure, no exception
        fake(status="partial", time=3.0),                                 # 8 partial
        fake(time=2.0),                                                   # 9 ok
    ]
    exps = manager.run_many(configs)

    assert [e["status"] for e in exps] == ["completed", "failed", "failed", "failed", "failed",
                                            "failed", "failed", "failed", "partial", "completed"]
    assert len(exps) == len(configs) and len({e["id"] for e in exps}) == len(configs)
    assert "n_clusters" in exps[1]["error"] and "ValueError" in exps[2]["error"]
    assert "engine crashed" in exps[3]["error"] and "no run record" in exps[4]["error"]
    assert "unknown status" in exps[5]["error"] and "expected a dict" in exps[6]["error"]
    assert exps[7]["error"] == "all chunks failed"
    for i in (1, 2, 3, 4, 5, 6, 7):
        assert exps[i]["records"] == [] or exps[i]["status"] == "partial"
    # the good experiments are untouched by their failing neighbours
    assert [r["execution_time"] for r in exps[0]["records"]] == [1.0]
    assert [r["execution_time"] for r in exps[9]["records"]] == [2.0]
    assert exps[0]["records"][0]["experiment"] == exps[0]["name"]
    # every result was saved under its own id with the same status
    for e in exps:
        assert manager.load(e["id"])["status"] == e["status"]
    assert len(files(manager, ".json")) == len(configs)


def test_no_experiment_claims_completed_after_a_failure(manager):
    for cfg in (fake(**{"raise": "x"}), fake(status="failed"), fake(no_record=True),
                fake(status="cancelled"), fake(status="partial")):
        assert manager.run(cfg)["status"] != "completed"


def test_run_many_returns_a_cancelled_result_for_every_unstarted_config(manager):
    stop = threading.Event()
    seen = []

    def progress(i, total, cfg):
        seen.append(i)
        if i == 3:
            stop.set()                                         # the user presses Stop

    exps = manager.run_many([fake() for _ in range(5)], progress=progress, stop_event=stop)
    assert [e["status"] for e in exps] == ["completed", "completed", "cancelled", "cancelled", "cancelled"]
    assert seen == [1, 2, 3]                                   # no "running i/n" for cancelled ones
    assert len({e["id"] for e in exps}) == 5
    assert all(manager.load(e["id"])["status"] == e["status"] for e in exps)


def test_run_many_cancel_before_start_and_empty_batch(manager):
    stop = threading.Event(); stop.set()
    assert [e["status"] for e in manager.run_many([fake(), fake()], stop_event=stop)] == ["cancelled"] * 2
    assert manager.run_many([]) == []


def test_cancelled_experiment_keeps_the_repetitions_that_finished(manager):
    exp = manager.run(fake(repetitions=3, script=["completed", "cancelled", "completed"]))
    assert exp["status"] == "cancelled" and len(exp["records"]) == 1     # repetition 1 finished, 2 was cancelled
    assert [r["status"] for r in exp["result_summary"]["runs"]] == ["completed", "cancelled"]   # 3 never ran


def test_failure_in_a_later_repetition_makes_the_experiment_partial(manager):
    exp = manager.run(fake(repetitions=3, script=["completed", "failed", "completed"]))
    assert exp["status"] == "partial" and exp["error"] and len(exp["records"]) == 2


def test_keyboard_interrupt_saves_a_cancelled_experiment_and_propagates(manager):
    with pytest.raises(KeyboardInterrupt):
        manager.run(fake(**{"raise": "interrupt"}))
    saved = manager.list_experiments()
    assert len(saved) == 1 and saved[0]["status"] == "cancelled" and "interrupted" in saved[0]["error"]


def test_progress_callback_errors_do_not_kill_the_batch(manager, caplog):
    def bad_progress(i, total, cfg):
        raise RuntimeError("GUI closed")
    with caplog.at_level(logging.WARNING, logger="experiment_manager"):
        exps = manager.run_many([fake(), fake()], progress=bad_progress)
    assert [e["status"] for e in exps] == ["completed", "completed"] and "GUI closed" in caplog.text


def test_run_still_raises_for_an_invalid_config(manager):
    with pytest.raises(ValueError):
        manager.run(ExperimentConfig(engine="p2_fake", data_size=0))
    assert manager.list_experiments() == []                    # nothing saved for a rejected config


def test_real_engines_in_one_batch(manager):
    exps = manager.run_many([km(), km(params={"n_clusters": 9999}), km(mode="multiprocessing", workers=2)])
    assert [e["status"] for e in exps] == ["completed", "failed", "completed"]
    assert exps[2]["result_summary"]["runs"][0]["summary"]["n_clusters"] == 3


# ================================================================ 7./8. comparison
def _history(manager):
    """seq 10 s and mp 5 s are the clean pair; every other experiment is in an excluded category."""
    return {
        "seq": manager.run(fake(time=10.0)),
        "mp": manager.run(fake("multiprocessing", 2, time=5.0)),
        "partial": manager.run(fake("multiprocessing", 4, time=3.0, status="partial")),
        "failed": manager.run(fake("multiprocessing", 8, **{"raise": "boom"})),
        "cancelled": manager.run(fake("multiprocessing", 3, repetitions=2, time=4.0,
                                      script=["completed", "cancelled"])),
        "fault": manager.run(fake("multiprocessing", 5, time=2.0, params={"kill_worker_after": 1.0})),
        "fault_events": manager.run(fake("multiprocessing", 6, time=2.5, events=[{"event": "task_failed"}])),
    }


def _rows(df):
    return {(r["mode"], int(r["n_workers"])): r for _, r in df.iterrows()}


def test_compare_uses_only_completed_experiments_by_default(manager):
    _history(manager)
    df = manager.compare()
    assert set(_rows(df)) == {("sequential", 1), ("multiprocessing", 2)}     # nothing else
    mp = _rows(df)[("multiprocessing", 2)]
    assert mp["speedup"] == pytest.approx(2.0) and mp["efficiency"] == pytest.approx(1.0)


def test_status_of_the_history_is_what_the_test_expects(manager):
    h = _history(manager)
    assert {k: v["status"] for k, v in h.items()} == {
        "seq": "completed", "mp": "completed", "partial": "partial", "failed": "failed",
        "cancelled": "cancelled", "fault": "completed", "fault_events": "completed"}


@pytest.mark.parametrize("include, extra_workers", [
    ("partial", {4}), (["partial"], {4}), ("fault_injected", {5, 6}),
    (("partial", "fault_injected"), {4, 5, 6}), ("failed", set()), (["cancelled"], {3}),
    ("all", {3, 4, 5, 6}), ((), set()), (None, set()),
])
def test_include_adds_the_requested_categories(manager, include, extra_workers):
    _history(manager)
    workers = {w for (m, w) in _rows(manager.compare(include=include)) if m == "multiprocessing"}
    assert workers == {2} | extra_workers


def test_cancelled_experiment_with_finished_repetitions_only_appears_when_included(manager):
    h = _history(manager)
    assert h["cancelled"]["status"] == "cancelled" and len(h["cancelled"]["records"]) == 1
    assert 3 not in {w for (_, w) in _rows(manager.compare())}
    assert 3 in {w for (_, w) in _rows(manager.compare(include="cancelled"))}


def test_an_experiment_needs_all_of_its_categories_included(manager):
    exp = manager.run(fake("multiprocessing", 7, params={"kill_worker_after": 1.0}, time=1.0, status="partial"))
    manager.run(fake(time=10.0))
    assert exp["status"] == "partial"
    for include, expected in ((("partial",), False), (("fault_injected",), False),
                              (("partial", "fault_injected"), True)):
        assert (("multiprocessing", 7) in _rows(manager.compare(include=include))) is expected


def test_unknown_include_category_is_rejected(manager):
    manager.run(fake())
    with pytest.raises(ValueError):
        manager.compare(include=["partials"])
    with pytest.raises(ValueError):
        manager.compare(include="completed")


def test_compare_with_ids_and_include(manager):
    h = _history(manager)
    ids = [h["seq"]["id"], h["partial"]["id"]]
    assert set(_rows(manager.compare(ids))) == {("sequential", 1)}
    rows = _rows(manager.compare(ids, include="partial"))
    assert rows[("multiprocessing", 4)]["speedup"] == pytest.approx(10.0 / 3.0)


def test_fault_injected_run_never_becomes_the_baseline_by_default(manager):
    manager.run(fake(time=10.0))
    manager.run(fake(params={"kill_worker_after": 1.0}, time=0.5))   # a (fake) very fast fault run
    manager.run(fake("multiprocessing", 2, time=5.0))
    rows = _rows(manager.compare())
    assert rows[("multiprocessing", 2)]["speedup"] == pytest.approx(2.0)      # against 10 s, not 0.5 s


def test_speedup_needs_a_baseline_of_the_same_workload(manager):
    manager.run(fake(time=10.0, seed=1))
    manager.run(fake("multiprocessing", 2, time=5.0, seed=2))                # other seed
    manager.run(fake("multiprocessing", 4, time=5.0, seed=1))                # same workload
    manager.run(fake("multiprocessing", 3, time=5.0, size=2000))             # other size
    manager.run(fake("multiprocessing", 5, time=5.0, params={"n_clusters": 9}))   # other engine parameters
    rows = _rows(manager.compare())
    assert rows[("multiprocessing", 4)]["speedup"] == pytest.approx(2.0)
    for workers in (2, 3, 5):
        r = rows[("multiprocessing", workers)]
        assert r["speedup"] != r["speedup"] and r["efficiency"] != r["efficiency"]     # NaN, not a guess
    assert rows[("multiprocessing", 4)]["comparison_group"] == rows[("sequential", 1)]["comparison_group"]
    assert rows[("multiprocessing", 2)]["comparison_group"] != rows[("sequential", 1)]["comparison_group"]


def test_real_kmeans_with_different_parameters_is_not_compared(manager):
    manager.run(km(seed=7))
    manager.run(km(mode="multiprocessing", workers=2, chunk_size=500, seed=7))
    manager.run(km(mode="multiprocessing", workers=2, chunk_size=500, seed=7, params={"n_clusters": 4}))
    df = manager.compare()
    mp = df[df["mode"] == "multiprocessing"]
    assert mp["speedup"].notna().sum() == 1 and df["comparison_group"].nunique() == 2


def test_compare_ignores_invalid_records_safely(manager, caplog):
    manager.run(fake(time=10.0))
    manager.run(fake("multiprocessing", 2, time=5.0))
    good = manager.run(fake("multiprocessing", 4, time=4.0))
    broken = manager.load(good["id"])
    template = broken["records"][0]
    broken["id"] = "exp_20260101_000000_" + "0" * 32
    broken["records"] = [
        {**template, "execution_time": 0}, {**template, "execution_time": -1.0},
        {**template, "execution_time": None}, {**template, "execution_time": "fast"},
        {**template, "execution_time": float("nan")}, {**template, "execution_time": float("inf")},
        {**template, "n_workers": 0}, {**template, "n_workers": None}, {**template, "mode": "gpu"},
        {**template, "data_size": None}, "not a record", None, {},
        {k: v for k, v in template.items() if k != "execution_time"},
    ]
    manager._save(broken)
    with caplog.at_level(logging.WARNING, logger="experiment_manager"):
        df = manager.compare()
    assert set(_rows(df)) == {("sequential", 1), ("multiprocessing", 2), ("multiprocessing", 4)}
    assert df["speedup"].notna().all() and (df["efficiency"] > 0).all()
    assert "ignored 14 record(s)" in caplog.text


def test_records_missing_optional_fields_are_still_compared(manager):
    exp = manager.run(fake(time=10.0))
    seq = manager.load(exp["id"])
    seq["records"] = [{"engine": "p2_fake", "mode": "sequential", "n_workers": 1,
                       "data_size": 1000, "execution_time": 10.0}]          # an old, minimal record
    manager._save(seq)
    manager.run(fake("multiprocessing", 2, time=5.0))
    assert _rows(manager.compare())[("multiprocessing", 2)]["speedup"] == pytest.approx(2.0)


def test_compare_with_nothing_to_compare_is_an_empty_frame(manager):
    assert manager.compare().empty
    manager.run(fake(**{"raise": "x"}))
    assert manager.compare().empty and manager.compare(include="all").empty


def test_comparison_csv_and_pdf_follow_the_same_rules(manager, tmp_path):
    _history(manager)
    default_csv = manager.export_comparison_csv(str(tmp_path / "a.csv"))
    all_csv = manager.export_comparison_csv(str(tmp_path / "b.csv"), include="all")
    assert len(open(default_csv).read().strip().splitlines()) == 1 + 2
    assert len(open(all_csv).read().strip().splitlines()) == 1 + 6
    pdf = manager.export_pdf(str(tmp_path / "r.pdf"))
    assert open(pdf, "rb").read(4) == b"%PDF"


def test_export_history_csv_still_lists_every_experiment(manager, tmp_path):
    _history(manager)
    lines = open(manager.export_csv(str(tmp_path / "h.csv")), encoding="utf-8").read().strip().splitlines()
    assert len(lines) == 1 + 7                                   # history keeps failed / partial / ...


def test_export_history_csv_has_fault_tolerance_columns(manager, tmp_path):
    import csv
    clean = manager.run(fake())
    faulty = manager.run(fake("distributed", 2, params={"kill_worker_after": 1.0}, time=1.0,
                              events=[{"event": "worker_killed"}, {"event": "worker_lost"}]))
    path = manager.export_csv(str(tmp_path / "f.csv"), ids=[clean["id"], faulty["id"]])
    with open(path, encoding="utf-8", newline="") as handle:
        rows = {r["id"]: r for r in csv.DictReader(handle)}
    cols = list(rows[clean["id"]])
    # Phase 3 appended retries / recoveries / failures after the Phase-2 fault columns (order kept)
    assert cols[-8:-3] == ["retried_tasks", "lost_tasks", "worker_failures", "fault_injected", "fault_events"]
    assert cols[-3:] == ["retries", "recoveries", "failures"]
    assert rows[clean["id"]]["fault_injected"] == "False" and rows[clean["id"]]["fault_events"] == "0"
    assert rows[faulty["id"]]["fault_events"] == "2"

