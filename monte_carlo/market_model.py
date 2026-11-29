"""
Market model for the Monte Carlo engine.

Model (correlated geometric Brownian motion, exact over the horizon T):

    r_i = (mu_i - sigma_i^2 / 2) * T + sqrt(T) * sigma_i * (L z)_i      z ~ N(0, I)
    V_T = V_0 * sum_i  w_i * exp(r_i)                                  (portfolio value)
    R   = V_T / V_0 - 1                                                (portfolio return)

* mu_i, sigma_i, w_i  come from  market_asset_parameters.csv
* the correlation matrix (L L^T = corr) is estimated from market_daily_returns.csv
* T = horizon_days / 252

Because the terminal distribution of GBM is known exactly, no daily time-stepping is
needed, and the mean / std of R have closed-form values (see ``analytic_moments``),
which the tests use to validate all three execution modes.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_PARAMS_CSV,
    DEFAULT_RETURNS_CSV,
    DEFAULT_INITIAL_VALUE,
    DEFAULT_HORIZON_DAYS,
    TRADING_DAYS_PER_YEAR,
)

_REQUIRED_PARAM_COLUMNS = (
    "asset_id",
    "annual_expected_return",
    "annual_volatility",
    "portfolio_weight",
)


@dataclass(frozen=True)
class MarketModel:
    """Static description of the market and the portfolio (no horizon yet)."""

    asset_ids: tuple
    weights: np.ndarray            # (d,) portfolio weights, normalised to sum to 1
    mu: np.ndarray                 # (d,) annual expected returns
    sigma: np.ndarray              # (d,) annual volatilities
    corr: np.ndarray               # (d, d) correlation matrix (positive definite)
    initial_prices: np.ndarray = field(default=None)   # (d,) optional, informational

    @property
    def n_assets(self):
        return len(self.asset_ids)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def _nearest_correlation(corr, eps=1e-8):
    """Clip negative eigenvalues so the matrix is positive definite (Cholesky-safe)."""
    corr = (corr + corr.T) / 2.0
    values, vectors = np.linalg.eigh(corr)
    values = np.clip(values, eps, None)
    fixed = (vectors * values) @ vectors.T
    d = np.sqrt(np.diag(fixed))
    fixed = fixed / np.outer(d, d)
    np.fill_diagonal(fixed, 1.0)
    return (fixed + fixed.T) / 2.0


def _validate_params(params):
    missing = [c for c in _REQUIRED_PARAM_COLUMNS if c not in params.columns]
    if missing:
        raise ValueError(f"Parameters file is missing columns: {missing}")

    if params.empty:
        raise ValueError("Parameters file is empty")

    if params["asset_id"].duplicated().any():
        raise ValueError("Duplicate asset_id values in parameters file")

    numeric = params[list(_REQUIRED_PARAM_COLUMNS[1:])]

    if numeric.isna().any().any():
        raise ValueError("Parameters file contains missing values")

    if (params["annual_volatility"] <= 0).any():
        raise ValueError("annual_volatility must be positive for every asset")

    if (params["portfolio_weight"] < 0).any():
        raise ValueError("portfolio_weight cannot be negative (long-only portfolio)")

    if params["portfolio_weight"].sum() <= 0:
        raise ValueError("portfolio_weight must sum to a positive value")


def load_market_data(params_csv=DEFAULT_PARAMS_CSV, returns_csv=DEFAULT_RETURNS_CSV):
    """
    Build a MarketModel from the two project CSV files.

    Args:
        params_csv: asset parameters (expected return, volatility, weight ...).
        returns_csv: historical daily returns (``date`` + one column per asset).
            Used only to estimate the correlation matrix. If None the assets are
            treated as uncorrelated.
    """

    params = pd.read_csv(params_csv)
    _validate_params(params)

    asset_ids = tuple(params["asset_id"].astype(str))
    weights = params["portfolio_weight"].to_numpy(dtype=float)
    weights = weights / weights.sum()          # the file sums to 1.000001

    mu = params["annual_expected_return"].to_numpy(dtype=float)
    sigma = params["annual_volatility"].to_numpy(dtype=float)

    prices = (
        params["initial_price_usd"].to_numpy(dtype=float)
        if "initial_price_usd" in params.columns else None
    )

    if returns_csv is None:
        corr = np.eye(len(asset_ids))
    else:
        returns = pd.read_csv(returns_csv)

        if "date" in returns.columns:
            returns = returns.drop(columns=["date"])

        missing = [a for a in asset_ids if a not in returns.columns]

        if missing:
            raise ValueError(f"Daily returns file has no column for assets: {missing[:5]}")

        returns = returns[list(asset_ids)]       # same asset order as the parameters

        if returns.isna().any().any():
            raise ValueError("Daily returns file contains missing values")

        if len(returns) < 2:
            raise ValueError("Need at least two daily observations to estimate correlations")

        corr = np.corrcoef(returns.to_numpy(dtype=float), rowvar=False)
        corr = np.atleast_2d(corr)
        corr = _nearest_correlation(corr)

    return MarketModel(asset_ids, weights, mu, sigma, corr, prices)


# ----------------------------------------------------------------------------
# Synthetic data (GUI: "Generate synthetic datasets")
# ----------------------------------------------------------------------------

def generate_synthetic_market(n_assets=30, n_days=1000, seed=0, n_factors=3):
    """
    Create a random but realistic market (same schema as the provided CSV files).

    Correlations come from a small number of common factors, so assets move together
    like a real market. Returns (MarketModel, params_dataframe, returns_dataframe).
    """

    if n_assets < 1 or n_days < 2:
        raise ValueError("n_assets must be >= 1 and n_days must be >= 2")

    rng = np.random.default_rng(seed)

    sectors = ["Technology", "Healthcare", "Finance", "Energy", "Consumer"]
    asset_ids = [f"AST{i + 1:03d}" for i in range(n_assets)]

    mu = rng.uniform(0.04, 0.14, n_assets)
    sigma = rng.uniform(0.13, 0.32, n_assets)
    prices = rng.uniform(50.0, 230.0, n_assets)

    raw_w = rng.dirichlet(np.full(n_assets, 0.6))
    weights = raw_w / raw_w.sum()

    loadings = rng.normal(0.0, 1.0, (n_assets, n_factors))
    cov_unit = loadings @ loadings.T + np.diag(rng.uniform(0.5, 1.5, n_assets))
    d = np.sqrt(np.diag(cov_unit))
    corr = cov_unit / np.outer(d, d)

    # Daily returns drawn from the same model, so the files are self-consistent.
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_days, n_assets)) @ chol.T
    daily = (mu - 0.5 * sigma ** 2) / TRADING_DAYS_PER_YEAR \
        + z * sigma / np.sqrt(TRADING_DAYS_PER_YEAR)

    params_df = pd.DataFrame({
        "asset_id": asset_ids,
        "sector": [sectors[i % len(sectors)] for i in range(n_assets)],
        "annual_expected_return": mu.round(6),
        "annual_volatility": sigma.round(6),
        "initial_price_usd": prices.round(6),
        "portfolio_weight": weights.round(6),
    })

    dates = pd.bdate_range("2022-01-03", periods=n_days).strftime("%Y-%m-%d")
    returns_df = pd.DataFrame(daily.round(7), columns=asset_ids)
    returns_df.insert(0, "date", dates)

    model = MarketModel(
        tuple(asset_ids),
        weights,
        mu,
        sigma,
        _nearest_correlation(np.corrcoef(daily, rowvar=False)) if n_assets > 1 else np.eye(1),
        prices,
    )

    return model, params_df, returns_df


def save_market_data(params_df, returns_df, params_csv, returns_csv):
    """Write a synthetic market to CSV files (loadable with ``load_market_data``)."""

    params_df.to_csv(params_csv, index=False)
    returns_df.to_csv(returns_csv, index=False)


# ----------------------------------------------------------------------------
# Closed-form reference values
# ----------------------------------------------------------------------------

def analytic_moments(market, horizon_days=DEFAULT_HORIZON_DAYS):
    """
    Exact mean and standard deviation of the portfolio return R = V_T / V_0 - 1.

        E[e^{r_i}]            = exp(mu_i T)
        Cov(e^{r_i}, e^{r_j}) = exp((mu_i + mu_j) T) * (exp(rho_ij sigma_i sigma_j T) - 1)

    These are the "ground truth" values the simulation must converge to.
    """

    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")

    T = horizon_days / TRADING_DAYS_PER_YEAR
    w = market.weights

    mean_growth = np.exp(market.mu * T)                       # E[e^{r_i}]
    mean = float(w @ mean_growth) - 1.0

    cross = np.exp(np.outer(market.sigma, market.sigma) * market.corr * T) - 1.0
    cov = np.outer(mean_growth, mean_growth) * cross
    variance = float(w @ cov @ w)

    return {"mean_return": mean, "std_return": float(np.sqrt(max(variance, 0.0)))}
