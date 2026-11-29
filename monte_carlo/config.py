"""Default settings of the Monte Carlo engine."""

import os

# Project layout: <project>/data/*.csv
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_PARAMS_CSV = os.path.join(_ROOT, "data", "market_asset_parameters.csv")
DEFAULT_RETURNS_CSV = os.path.join(_ROOT, "data", "market_daily_returns.csv")

# Portfolio / market model
DEFAULT_INITIAL_VALUE = 1_000_000.0     # portfolio value at t = 0 (USD)
DEFAULT_HORIZON_DAYS = 21               # investment horizon (1 trading month)
TRADING_DAYS_PER_YEAR = 252
DEFAULT_CONFIDENCE_LEVELS = (0.95, 0.99)

# Simulation / chunking
DEFAULT_SEED = 42
DEFAULT_MC_CHUNK_SIZE = 100_000         # simulations per task
MAX_BATCH_SIZE = 50_000                 # simulations generated at once inside a task (bounds RAM)
WORST_CASE_COUNT = 10                   # number of worst outcomes kept

# Histogram used to merge VaR / Expected Shortfall across chunks
HIST_BINS = 10_000
HIST_SIGMA_SPAN = 12.0                  # range = mean +/- 12 std of the portfolio return

EXECUTION_MODES = ("sequential", "multiprocessing", "distributed")
SCHEDULING_MODES = ("dynamic", "static")
