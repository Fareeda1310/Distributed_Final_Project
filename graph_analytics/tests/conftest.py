"""
Shared fixtures for the graph_analytics tests (Member 3).

* ``shared_dask_client`` - one 2-worker local Dask cluster per test module, built and closed with
  Member 5's ``create_cluster`` / ``close_cluster`` (their code is only used, never modified).
  Module scope because starting worker processes is slow. Tests are skipped, not faked, when
  Dask / psutil / ``distributed_infrastructure`` cannot be imported.
* ``restore_kernel`` - yields the ``graph_analytics.pagerank`` module so a test may call
  ``set_kernel(...)``; afterwards the kernel AND the ``GRAPH_ANALYTICS_KERNEL`` environment variable
  (inherited by spawned workers) are put back exactly as they were, so no test leaks its kernel
  choice into later tests.

The project-root ``conftest.py`` (``client`` fixture for ``test_cluster.py``) is unchanged.
"""

import os

import pytest


@pytest.fixture(scope="module")
def shared_dask_client():
    pytest.importorskip("dask.distributed", reason="Dask is not installed (pip install -r requirements.txt)")
    pytest.importorskip("psutil", reason="psutil is required by Member 5's infrastructure")
    infra = pytest.importorskip("distributed_infrastructure",
                                reason="Member 5's distributed_infrastructure package is not importable")
    cluster, client = infra.create_cluster(n_workers=2)
    try:
        yield client
    finally:
        infra.close_cluster(cluster, client)


@pytest.fixture
def restore_kernel():
    from graph_analytics import pagerank as pr_module

    original_kernel = pr_module.get_kernel()
    env_name = pr_module.KERNEL_ENV_VAR
    original_env = os.environ.get(env_name)      # None if it was not set
    try:
        yield pr_module
    finally:
        pr_module.set_kernel(original_kernel)    # restores the module-level kernel (and rewrites the env var)
        if original_env is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = original_env

