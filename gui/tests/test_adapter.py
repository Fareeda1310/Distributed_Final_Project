"""Adapter tests run against the REAL Experiment Manager and engines (no mocks)."""

import pytest

from gui.adapters.experiment_manager_adapter import ExperimentManagerAdapter
from gui.tests.conftest import GRAPH_FORM, MC_FORM


def test_engine_detection_matches_real_backend(adapter):
    engines = {e.key: e for e in adapter.list_engines()}
    assert engines["graph"].available and engines["monte_carlo"].available
    # K-Means and the fault-tolerance demo are real, registered engines: they must be usable from the GUI
    # (regression: K-Means was reported as a "not connected stub" and fault_tolerance as "not importable").
    assert engines["kmeans"].available, engines["kmeans"].reason
    assert engines["fault_tolerance"].available, engines["fault_tolerance"].reason
    assert [e.key for e in adapter.list_engines(only_available=True)] == [
        "kmeans", "graph", "monte_carlo", "fault_tolerance"]


def test_algorithms_and_parameters(adapter):
    assert [a for a, _ in adapter.get_supported_algorithms("graph")] == ["pagerank", "degree", "bfs", "shortest_path"]
    assert adapter.get_supported_algorithms("monte_carlo") == []
    keys = lambda **kw: [p.key for p in adapter.get_supported_parameters(**kw)]      # noqa: E731
    assert {"avg_degree", "n_sources", "dataset_dir"} <= set(keys(engine_key="graph", algorithm="bfs"))
    assert "avg_degree" in keys(engine_key="graph", algorithm="degree") and "n_sources" not in keys(engine_key="graph", algorithm="degree")
    assert "kill_worker_after" not in keys(engine_key="monte_carlo", mode="sequential")
    assert "kill_worker_after" in keys(engine_key="monte_carlo", mode="distributed")


def test_valid_config_is_built(adapter):
    result, cfg = adapter.validate_config(GRAPH_FORM)
    assert result.ok and cfg.engine == "graph" and cfg.data_size == 2000 and cfg.n_workers == 1
    result, cfg = adapter.validate_config({**MC_FORM, "mode": "multiprocessing", "n_workers": "2",
                                           "data_size": "1,000,000", "params": {"retries": "5"}})
    assert result.ok and cfg.data_size == 1_000_000 and cfg.params == {"retries": 5} and cfg.n_workers == 2


@pytest.mark.parametrize("patch,field", [
    ({"data_size": "abc"}, "data_size"), ({"data_size": "0"}, "data_size"), ({"data_size": ""}, "data_size"),
    ({"mode": "multiprocessing", "n_workers": "0"}, "n_workers"),
    ({"repetitions": "-1"}, "repetitions"), ({"seed": "-5"}, "seed"), ({"chunk_size": "x"}, "chunk_size"),
    ({"mode": "warp"}, "mode"), ({"params": {"retries": "-2"}}, "param:retries"),
    ({"params": {"skew": "abc"}}, "param:skew"),
    ({"mode": "multiprocessing", "n_workers": "2", "params": {"kill_worker_after": "3"}}, "param:kill_worker_after"),
])
def test_invalid_input_reports_the_right_field(adapter, patch, field):
    result, cfg = adapter.validate_config({**MC_FORM, **patch})
    assert not result.ok and cfg is None and field in result.errors


def test_missing_and_unavailable_engines_are_rejected(adapter):
    for key in ("does_not_exist", None):
        result, cfg = adapter.validate_config({**MC_FORM, "engine": key})
        assert not result.ok and cfg is None and "engine" in result.errors


def test_a_placeholder_runner_is_reported_unavailable(adapter, monkeypatch):
    """A runner that marks itself ``not_connected`` is still reported as such (the honest-probe behaviour stays)."""
    from experiment_manager import runners

    def placeholder(cfg, progress_cb=None, stop_event=None):
        raise runners.EngineNotAvailable("not connected")
    placeholder.not_connected = True
    monkeypatch.setitem(runners.ENGINES, "kmeans", placeholder)
    info = {e.key: e for e in adapter.list_engines()}["kmeans"]
    assert not info.available and "placeholder" in info.reason


def test_kmeans_and_fault_tolerance_validate_from_the_form(adapter):
    result, cfg = adapter.validate_config(dict(engine="kmeans", mode="multiprocessing", data_size="5000",
                                               n_workers="2", repetitions="1", seed="42", params={}))
    assert result.ok and cfg.engine == "kmeans" and cfg.n_workers == 2
    result, cfg = adapter.validate_config(dict(engine="fault_tolerance", mode="distributed", data_size="10",
                                               n_workers="2", repetitions="1", seed="42", params={}))
    assert result.ok and cfg.engine == "fault_tolerance"


def test_graph_requires_algorithm_and_warnings(adapter):
    assert "algorithm" in adapter.validate_config({**GRAPH_FORM, "algorithm": None})[0].errors
    result, _ = adapter.validate_config({**MC_FORM, "chunk_size": "50000", "data_size": "1000"})
    assert result.ok and any("single chunk" in w for w in result.warnings)


def test_stop_support_is_honest(adapter):
    _, graph1 = adapter.validate_config(GRAPH_FORM)
    _, graph3 = adapter.validate_config({**GRAPH_FORM, "repetitions": "3"})
    _, mc = adapter.validate_config(MC_FORM)
    assert not adapter.stop_support(graph1).supported
    assert adapter.stop_support(graph3).granularity == "repetition"
    assert adapter.stop_support(mc).granularity == "task"
    assert adapter.supports_progress("monte_carlo") and adapter.supports_progress("graph")


def test_submit_status_result_history_with_real_engine(adapter):
    assert adapter.get_history() == []
    _, cfg = adapter.validate_config(GRAPH_FORM)
    exp = adapter.submit_experiment(cfg)
    assert exp["status"] == "completed" and exp["records"] and exp["records"][0]["execution_time"] > 0
    assert adapter.get_experiment_status(exp["id"])["status"] == "completed"
    assert adapter.get_experiment_result(exp["id"])["config"]["algorithm"] == "degree"
    history = adapter.get_history()
    assert [h["id"] for h in history] == [exp["id"]] and history[0]["engine"] == "graph/degree"
    assert adapter.get_experiment_result("missing") is None and adapter.get_experiment_status("missing") is None
    assert adapter.delete_experiment(exp["id"]) and not adapter.delete_experiment(exp["id"])


def test_monte_carlo_reports_progress_through_callback(adapter):
    _, cfg = adapter.validate_config(MC_FORM)
    calls = []
    exp = adapter.submit_experiment(cfg, progress_cb=calls.append)
    assert exp["status"] == "completed" and calls and "progress" in calls[-1] and calls[-1]["progress"] == 1.0


def test_dataset_inspection(adapter, tmp_path):
    ok = adapter.inspect_dataset("data/financial_analytics_dataset/network_edges.csv", "graph")
    assert ok["ok"] and ok["kind"] == "graph edge list" and ok["rows"] > 0
    assert ok["used_by_backend"] and ok["param_updates"]["dataset_dir"].endswith("financial_analytics_dataset")
    assert ok["data_size"] == 20000          # the node count of network_nodes.csv, not the edge count
    km = adapter.inspect_dataset("data/financial_analytics_dataset/investors.csv", "kmeans")
    assert km["ok"] and km["used_by_backend"] and km["param_updates"]["dataset_path"].endswith("investors.csv")
    assert not adapter.inspect_dataset("data/financial_analytics_dataset/investors.csv", "graph")["ok"]
    mc = adapter.inspect_dataset("data/market_asset_parameters.csv", "monte_carlo")
    assert mc["ok"] and not mc["used_by_backend"]          # Monte Carlo has no dataset parameter
    wrong = adapter.inspect_dataset("data/financial_analytics_dataset/network_edges.csv", "monte_carlo")
    assert not wrong["ok"] and wrong["errors"]
    assert not adapter.inspect_dataset(tmp_path / "nope.csv")["ok"]
    empty = tmp_path / "e.csv"; empty.write_text("")
    assert "empty" in adapter.inspect_dataset(empty)["errors"][0]
    hdr = tmp_path / "h.csv"; hdr.write_text("a,b\n")
    assert not adapter.inspect_dataset(hdr)["ok"]
    binary = tmp_path / "b.csv"; binary.write_bytes(b"\xff\xfe\x00\x81" * 10)
    assert not adapter.inspect_dataset(binary)["ok"]


def test_known_gaps_documented(adapter):
    gaps = " ".join(adapter.known_gaps())
    assert "dataset" in gaps and "K-Means" in gaps and "progress" in gaps
