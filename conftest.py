"""
Shared pytest configuration for the project.

``test_cluster.py`` contains tests that take a ``client`` argument
(``test_task_scheduler_edge_cases`` and ``test_scheduler_additions``).
When those files are run through ``main()`` the client is created by hand, but
under pytest there was no fixture named ``client`` ("fixture 'client' not
found"). This fixture provides it, built with Member 5's own utilities
(``create_cluster`` / ``close_cluster``).

The cluster is created lazily (only if a test asks for ``client``) and is
shared by all tests of a module, because starting worker processes is slow.
Two workers are needed: ``test_scheduler_additions`` checks that static
scheduling reaches every worker.

Having this file in the project root also puts the root on ``sys.path`` so that
``distributed_infrastructure`` and ``graph_analytics`` import correctly when
pytest is run from any sub-directory.
"""

import pytest

from distributed_infrastructure import close_cluster, create_cluster


@pytest.fixture(scope="module")
def client():
    cluster, dask_client = create_cluster(n_workers=2)
    try:
        yield dask_client
    finally:
        close_cluster(cluster, dask_client)
