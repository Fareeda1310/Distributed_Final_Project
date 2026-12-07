"""Phase 3 / P5: fault-tolerance experiment end to end, with REAL worker kills.

ExperimentManager (3 repetitions, a real worker killed in each) -> events of every repetition kept and numbered (P2)
-> CSV and both PDF reports show the indicators (P4). Also: the SIGTERM fallback used where SIGKILL does not exist
(Windows) recovers exactly like SIGKILL.  Slow on one core:  python -m pytest -m "not slow"  skips them.
"""

import csv
import signal
import types

import pytest

import experiment_manager                       # noqa: F401
from experiment_manager import ExperimentConfig, ExperimentManager

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def manager(tmp_path_factory):
    return ExperimentManager(str(tmp_path_factory.mktemp("p5_results")))


@pytest.fixture(scope="module")
def experiment(manager):
    cfg = ExperimentConfig(engine="fault_tolerance", mode="distributed", n_workers=2, data_size=12, seed=1,
                           repetitions=3, name="p5-ft",
                           params={"kill_worker_after": 0.5, "fail_tasks": {"0": 1}, "max_retries": 3,
                                   "retry_base_delay": 0.05, "timeout": 120})
    return manager.run(cfg)


def test_events_of_all_repetitions_are_kept_and_categorised(experiment):
    events = experiment["fault_events"]
    assert experiment["status"] == "completed"
    for rep in (1, 2, 3):
        names = {e["event"] for e in events if e.get("repetition") == rep}
        assert {"worker_killed", "task_failed", "task_rescheduled"} <= names, (rep, names)
    assert all(e["category"] and e["schema"] == 1 for e in events)
    delays = [e["delay"] for e in events if e["event"] == "task_rescheduled"]
    assert delays and all(d == pytest.approx(0.05) for d in delays)          # back-off really configured


def test_summary_counts_every_repetition(experiment):
    s = experiment["fault_summary"]
    assert s["retries"] >= 3 and s["failures"] >= 3 and s["recoveries"] >= 3
    assert [r["repetition"] for r in s["by_repetition"]] == [1, 2, 3]
    assert all(r["retries"] >= 1 for r in s["by_repetition"])
    assert experiment["records"][0]["extra"]["event_counts"]["retry"] >= 1   # runner passes the counts on


def test_csv_and_both_pdfs_show_the_indicators(manager, experiment, tmp_path):
    path = manager.export_csv(str(tmp_path / "p5.csv"), ids=[experiment["id"]])
    row = next(csv.DictReader(open(path, encoding="utf-8", newline="")))
    s = experiment["fault_summary"]
    assert int(row["retries"]) == s["retries"] and int(row["recoveries"]) == s["recoveries"]
    assert int(row["failures"]) == s["failures"] and row["fault_injected"] == "True"

    pypdf = pytest.importorskip("pypdf")

    def text(p):
        return "\n".join(page.extract_text() for page in pypdf.PdfReader(str(p)).pages)

    old = manager.export_pdf(str(tmp_path / "manager.pdf"), ids=[experiment["id"]])
    assert "Fault tolerance indicators" in text(old)
    from gui import reports
    gui_pdf = reports.export_pdf_report(manager._experiments([experiment["id"]]), str(tmp_path / "gui.pdf"))
    assert "Fault tolerance indicators" in text(gui_pdf)


def test_sigterm_fallback_recovers_like_sigkill(monkeypatch):
    """Where ``signal.SIGKILL`` does not exist (Windows) the engine kills with SIGTERM: same recovery."""
    from distributed_infrastructure import close_cluster, create_cluster
    from fault_tolerance import FaultTolerantRunner, engine
    from fault_tolerance.sample_tasks import slow_square

    monkeypatch.setattr(engine, "signal", types.SimpleNamespace(SIGTERM=signal.SIGTERM))   # no SIGKILL attribute
    cluster, client = create_cluster(n_workers=2)
    try:
        report = FaultTolerantRunner(client, timeout=120).run(slow_square, list(range(12)), kill_worker_after=0.5)
    finally:
        close_cluster(cluster, client)
    names = [e["event"] for e in report["events"]]
    assert "worker_killed" in names and "recovery_summary" in names
    assert report["status"] == "completed" and report["results"] == [i * i for i in range(12)]
    assert report["recovered_task_ids"] or report["worker_failures"] >= 1
