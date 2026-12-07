"""P8: every mode of a K-Means experiment must use the same chunk size, and the GUI asks for >= 3 repetitions."""
import pytest

from experiment_manager import runners
from gui.adapters.experiment_manager_adapter import ExperimentManagerAdapter

KM_FORM = dict(engine="kmeans", mode="sequential", data_size="100000", chunk_size="", repetitions="3",
               seed="42", n_workers="3", params={})


@pytest.fixture()
def adapter(tmp_path):
    return ExperimentManagerAdapter(str(tmp_path))


def test_default_chunk_is_independent_of_mode_and_workers():
    assert runners.default_kmeans_chunk_size(100_000) == 5_000
    assert runners.default_kmeans_chunk_size(10_000) == 1_000
    assert runners.default_kmeans_chunk_size(500) == 500          # never above the data size
    assert runners.default_kmeans_chunk_size(1_000_000) == 50_000


def test_blank_chunk_resolves_to_the_same_value_in_every_mode(adapter):
    chunks = set()
    for mode, workers in (("sequential", "1"), ("multiprocessing", "5"), ("distributed", "3")):
        result, cfg = adapter.validate_config({**KM_FORM, "mode": mode, "n_workers": workers})
        assert result.ok, result.errors
        chunks.add(cfg.chunk_size)
    assert chunks == {5_000}


def test_explicit_chunk_is_kept(adapter):
    _, cfg = adapter.validate_config({**KM_FORM, "chunk_size": "20000"})
    assert cfg.chunk_size == 20_000


def test_fewer_than_three_repetitions_warns_but_is_allowed(adapter):
    result, cfg = adapter.validate_config({**KM_FORM, "repetitions": "1"})
    assert result.ok and cfg.repetitions == 1
    assert any("at least 3" in w for w in result.warnings)
    result3, _ = adapter.validate_config({**KM_FORM, "repetitions": "3"})
    assert not any("at least 3" in w for w in result3.warnings)
