"""A dataset file chosen in the GUI is really used by the K-Means and graph runs."""
import os

import pytest

from experiment_manager import ExperimentConfig, ExperimentManager

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "financial_analytics_dataset")
INVESTORS = os.path.abspath(os.path.join(DATA, "investors.csv"))
GRAPH_DIR = os.path.abspath(DATA)


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(str(tmp_path))


def kmeans(**kw):
    return ExperimentConfig(engine="kmeans", mode="sequential", data_size=2000, **kw)


def test_kmeans_uses_the_chosen_file(manager):
    synthetic = manager.run(kmeans(params={"n_clusters": 3}))
    from_file = manager.run(kmeans(params={"n_clusters": 3, "dataset_path": INVESTORS}))
    assert from_file["status"] == "completed", from_file["error"]
    assert from_file["records"][0]["data_size"] == 2000
    # different data -> different checksum (it is a real file, not the generated points)
    assert (from_file["records"][0]["extra"]["dataset_checksum"]
            != synthetic["records"][0]["extra"]["dataset_checksum"])
    again = manager.run(kmeans(params={"n_clusters": 3, "dataset_path": INVESTORS}))
    assert again["records"][0]["extra"]["dataset_checksum"] == from_file["records"][0]["extra"]["dataset_checksum"]


def test_kmeans_file_errors_are_reported(manager):
    missing = manager.run(kmeans(params={"dataset_path": "/no/such/file.csv"}))
    assert missing["status"] == "failed" and "not found" in missing["error"]
    too_many = manager.run(ExperimentConfig(engine="kmeans", mode="sequential", data_size=5_000_000,
                                            params={"dataset_path": INVESTORS}))
    assert too_many["status"] == "failed" and "rows" in too_many["error"]


def test_graph_records_the_real_node_count(manager):
    exp = manager.run(ExperimentConfig(engine="graph", mode="sequential", algorithm="degree", data_size=5000,
                                       params={"dataset_dir": GRAPH_DIR}))
    assert exp["status"] == "completed", exp["error"]
    assert exp["records"][0]["data_size"] == 20000          # the file's size, not the 5000 typed in the form
