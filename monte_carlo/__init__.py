"""
Monte Carlo Engine (Member 4)
=============================

Large-scale Monte Carlo portfolio risk simulation with three execution modes:
sequential, multiprocessing and Dask distributed.

Fair timing needs every process (sequential, pool worker, Dask worker) to use ONE
BLAS thread. That is enforced at run time with threadpoolctl (see threads.py), which
works even if numpy was imported earlier. The environment variables below are only an
extra safety net for the case where this package is imported before numpy.
"""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from .config import *  # noqa: E402,F401,F403
from .market_model import (  # noqa: E402
    MarketModel,
    load_market_data,
    generate_synthetic_market,
    save_market_data,
    analytic_moments,
)
from .engine import (  # noqa: E402
    SimulationConfig,
    run_simulation,
    run_sequential,
    run_multiprocessing,
    run_distributed,
    flatten_result,
    compare_results,
    ExperimentError,
)
from .monitoring import ResourceMonitor  # noqa: E402
from .threads import blas_thread_info, max_blas_threads  # noqa: E402
