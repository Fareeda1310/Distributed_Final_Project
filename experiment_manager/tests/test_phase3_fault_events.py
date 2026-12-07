"""Phase 3 / P2 tests: fault events of ALL repetitions are kept, tagged and summarised."""

import json
import os

import pytest

import experiment_manager                       # noqa: F401
from experiment_manager import ExperimentConfig, ExperimentManager, register_engine
from experiment_manager import fault_summary as fsum
from performance import make_record

LEGACY_FILE = os.path.join(os.path.dirname(__file__), "data", "phase1_experiment.json")
_SCRIPT = {}                    # config name -> {repetition number: [events]}
_COUNT = {}


def _ev(name, category=None, **info):
    e = {"event": name, "time": 0.1, **info}
    if category:
        e["category"] = category
    return e


def _p3_fake(cfg, progress_cb=None, stop_event=None):
    n = _COUNT[cfg.name] = _COUNT.get(cfg.name, 0) + 1
    record = make_record("p3_fake", cfg.mode, 1 if cfg.mode == "sequential" else cfg.n_workers,
                         cfg.data_size, 1.0, experiment=cfg.name)
    return {"record": record, "status": "completed",
            "fault_events": _SCRIPT.get(cfg.name, {}).get(n, [])}


register_engine("p3_fake", _p3_fake)


def cfg_for(name, script, repetitions=3):
    _SCRIPT[name] = script
    return ExperimentConfig(engine="p3_fake", mode="sequential", n_workers=1, data_size=100,
                            seed=1, repetitions=repetitions, name=name)


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(str(tmp_path / "results"))


def test_events_of_all_repetitions_are_kept_and_numbered(manager):
    script = {1: [_ev("task_failed", task_id=0), _ev("task_rescheduled", task_id=0)],
              3: [_ev("worker_lost"), _ev("recovery_summary", recovered=2)]}
    exp = manager.run(cfg_for("p3-three-reps", script))
    reps = [e["repetition"] for e in exp["fault_events"]]
    assert reps == [1, 1, 3, 3]
    assert [e["event"] for e in exp["fault_events"]] == [
        "task_failed", "task_rescheduled", "worker_lost", "recovery_summary"]
    assert exp["events_truncated"] == 0


def test_fault_summary_totals_and_by_repetition(manager):
    script = {1: [_ev("task_failed"), _ev("task_rescheduled")],
              3: [_ev("worker_lost"), _ev("recovery_summary", recovered=2), _ev("task_gave_up")]}
    s = manager.run(cfg_for("p3-summary", script))["fault_summary"]
    assert (s["retries"], s["recoveries"], s["failures"], s["workers_lost"]) == (1, 1, 2, 1)
    assert s["recovered_tasks"] == 2
    by = {r["repetition"]: r for r in s["by_repetition"]}
    assert set(by) == {1, 3} and by[1]["retries"] == 1 and by[3]["workers_lost"] == 1


def test_category_in_event_wins_over_name_table(manager):
    exp = manager.run(cfg_for("p3-cat", {1: [_ev("custom", category="retry")]}, repetitions=1))
    assert exp["fault_summary"]["retries"] == 1


def test_no_events_means_summary_none(manager):
    exp = manager.run(cfg_for("p3-none", {}, repetitions=2))
    assert exp["fault_events"] == [] and exp["fault_summary"] is None


def test_events_are_capped_but_summary_counts_everything(manager, monkeypatch):
    monkeypatch.setattr(fsum, "MAX_FAULT_EVENTS", 5)
    script = {1: [_ev("task_rescheduled") for _ in range(8)]}
    exp = manager.run(cfg_for("p3-cap", script, repetitions=1))
    assert len(exp["fault_events"]) == 5 and exp["events_truncated"] == 3
    assert exp["fault_summary"]["retries"] == 8


def test_runner_event_dicts_are_not_mutated(manager):
    events = [_ev("task_failed")]
    manager.run(cfg_for("p3-mut", {1: events}, repetitions=1))
    assert "repetition" not in events[0]


def test_saved_json_roundtrip(manager):
    exp = manager.run(cfg_for("p3-save", {2: [_ev("task_failed")]}, repetitions=2))
    loaded = manager.load(exp["id"])
    assert loaded["fault_events"][0]["repetition"] == 2
    assert loaded["fault_summary"]["failures"] == 1 and loaded["events_truncated"] == 0


def test_phase1_file_loads_with_none_summary(manager):
    os.makedirs(manager.dir, exist_ok=True)
    data = json.load(open(LEGACY_FILE))
    with open(os.path.join(manager.dir, data["id"] + ".json"), "w") as f:
        json.dump(data, f)
    loaded = manager.load(data["id"])
    assert loaded["fault_summary"] is None and loaded["events_truncated"] == 0


def test_old_file_with_events_gets_summary_computed(manager):
    os.makedirs(manager.dir, exist_ok=True)
    data = json.load(open(LEGACY_FILE))
    data["fault_events"] = [{"event": "task_rescheduled", "time": 1}, {"event": "worker_lost", "time": 2}]
    with open(os.path.join(manager.dir, data["id"] + ".json"), "w") as f:
        json.dump(data, f)
    s = manager.load(data["id"])["fault_summary"]
    assert s["retries"] == 1 and s["workers_lost"] == 1
    assert s["by_repetition"][0]["repetition"] == 1      # old events: assumed repetition 1


# ---------------------------------------------------------------- P4: CSV and PDF
def _csv_rows(manager, tmp_path, ids):
    import csv
    path = manager.export_csv(str(tmp_path / "p4.csv"), ids=ids)
    with open(path, encoding="utf-8", newline="") as handle:
        return {r["id"]: r for r in csv.DictReader(handle)}


def test_csv_has_totals_over_all_repetitions(manager, tmp_path):
    script = {1: [_ev("task_rescheduled")], 3: [_ev("task_rescheduled"), _ev("task_failed"),
                                                _ev("recovery_summary", recovered=1)]}
    exp = manager.run(cfg_for("p4-csv", script))
    row = _csv_rows(manager, tmp_path, [exp["id"]])[exp["id"]]
    assert (row["retries"], row["recoveries"], row["failures"]) == ("2", "1", "1")   # sums, not means
    assert list(row)[-3:] == ["retries", "recoveries", "failures"]


def test_csv_blank_when_no_fault_data(manager, tmp_path):
    exp = manager.run(cfg_for("p4-blank", {}, repetitions=1))
    row = _csv_rows(manager, tmp_path, [exp["id"]])[exp["id"]]
    assert row["retries"] == "" and row["recoveries"] == "" and row["failures"] == ""


def test_csv_old_experiment_without_summary_key(manager, tmp_path):
    from experiment_manager.export import export_history_csv
    exp = manager.run(cfg_for("p4-old", {1: [_ev("task_rescheduled")]}, repetitions=1))
    exp = {k: v for k, v in exp.items() if k != "fault_summary"}
    import csv
    path = export_history_csv([exp], str(tmp_path / "old.csv"))
    row = next(csv.DictReader(open(path, encoding="utf-8", newline="")))
    assert row["retries"] == "1"


def _pdf_text(path):
    pypdf = pytest.importorskip("pypdf")
    return " ".join(p.extract_text() for p in pypdf.PdfReader(path).pages)


def test_pdf_has_indicators_table_and_na(manager, tmp_path):
    pytest.importorskip("reportlab")
    faulty = manager.run(cfg_for("p4-pdf-faulty", {1: [_ev("task_rescheduled"), _ev("worker_lost")]}, 1))
    pdf = manager.export_pdf(str(tmp_path / "r.pdf"), ids=[faulty["id"]])
    text = _pdf_text(pdf)
    assert "Fault tolerance indicators" in text and "Recoveries" in text
    assert "p4-pdf-faulty" in text and "task_rescheduled" in text


def test_pdf_event_list_is_capped_with_note(manager, tmp_path):
    pytest.importorskip("reportlab")
    exp = manager.run(cfg_for("p4-pdf-many", {1: [_ev("task_rescheduled") for _ in range(60)]}, 1))
    text = _pdf_text(manager.export_pdf(str(tmp_path / "m.pdf"), ids=[exp["id"]]))
    assert "20 more event(s) not shown" in text
