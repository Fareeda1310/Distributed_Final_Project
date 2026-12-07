"""
Experiment Manager (Member 7).

monte_carlo must be imported BEFORE numpy so that its BLAS thread limits apply
(otherwise the "sequential" mode could silently use several cores).
"""

try:
    import monte_carlo      # noqa: F401
except ImportError:         # running without the Monte Carlo engine
    monte_carlo = None

from . import fault_summary      # noqa: F401
from .manager import ExperimentConfig, ExperimentManager
from .runners import EngineNotAvailable, register_engine

__all__ = ["ExperimentConfig", "ExperimentManager", "EngineNotAvailable", "register_engine"]
