"""
Monte Carlo Engine (Member 4)
=============================

Large-scale Monte Carlo portfolio risk simulation with three execution modes:
sequential, multiprocessing and Dask distributed.

IMPORTANT: this package must be imported BEFORE numpy so that the BLAS thread
limits below are applied. Otherwise one "sequential" process could silently use
several cores and the speed-up comparison between the modes would be unfair.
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
