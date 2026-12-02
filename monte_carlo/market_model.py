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

    def __post_init__(self):
        d = len(self.asset_ids)

        for name in ("weights", "mu", "sigma"):
            arr = np.asarray(getattr(self, name), dtype=float)

            if arr.shape != (d,):
                raise ValueError(f"{name} must have one value per asset ({d}), got shape {arr.shape}")

            if not np.isfinite(arr).all():
                raise ValueError(f"{name} contains NaN / infinite values")

        if d == 0:
            raise ValueError("A market needs at least one asset")

        if (self.sigma <= 0).any():
            raise ValueError("sigma must be positive")

        if (self.weights < 0).any() or abs(float(self.weights.sum()) - 1.0) > 1e-6:
            raise ValueError("weights must be non-negative and sum to 1")

        _validate_correlation(np.asarray(self.corr, dtype=float), self.asset_ids)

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


def _read_csv(path, what):
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"{what} file is empty: {path}") from None

    if frame.empty:
        raise ValueError(f"{what} file has no data rows: {path}")

    return frame


def _validate_params(params):
    missing = [c for c in _REQUIRED_PARAM_COLUMNS if c not in params.columns]
    if missing:
        raise ValueError(f"Parameters file is missing columns: {missing}")

    if params["asset_id"].isna().any() or params["asset_id"].duplicated().any():
        raise ValueError("asset_id values must be present and unique")

    numeric_columns = list(_REQUIRED_PARAM_COLUMNS[1:]) + (
        ["initial_price_usd"] if "initial_price_usd" in params.columns else [])

    for column in numeric_columns:
        values = pd.to_numeric(params[column], errors="coerce").to_numpy(dtype=float)

        # NaN, +inf and -inf are all rejected here (np.isfinite is False for each of them)
        bad = ~np.isfinite(values)
        if bad.any():
            ids = list(params["asset_id"][bad].astype(str))[:5]
            raise ValueError(
                f"Column '{column}' contains missing / non-numeric / infinite values "
                f"(assets: {ids})")

        params[column] = values

    if (params["annual_volatility"] <= 0).any():
        raise ValueError("annual_volatility must be positive for every asset")

    if (params["annual_volatility"] > 5.0).any():
        raise ValueError("annual_volatility above 500 % is not a realistic input (check the units)")

    if (params["annual_expected_return"] <= -1.0).any():
        raise ValueError("annual_expected_return must be greater than -100 %")

    if (params["portfolio_weight"] < 0).any():
        raise ValueError("portfolio_weight cannot be negative (long-only portfolio)")

    if params["portfolio_weight"].sum() <= 0:
        raise ValueError("portfolio_weight must sum to a positive value")

    if "initial_price_usd" in params.columns and (params["initial_price_usd"] <= 0).any():
        raise ValueError("initial_price_usd must be positive")


def _validate_correlation(corr, asset_ids):
    if not np.isfinite(corr).all():
        raise ValueError("The correlation matrix contains NaN / infinite values")

    if corr.shape != (len(asset_ids), len(asset_ids)):
        raise ValueError(f"Correlation matrix has shape {corr.shape}, expected "
                         f"{(len(asset_ids), len(asset_ids))}")

    if np.abs(corr).max() > 1.0 + 1e-9:
        raise ValueError("Correlation values must be between -1 and 1")


def load_market_data(params_csv=DEFAULT_PARAMS_CSV, returns_csv=DEFAULT_RETURNS_CSV):
    """
    Build a MarketModel from the two project CSV files.

    Args:
        params_csv: asset parameters (expected return, volatility, weight ...).
        returns_csv: historical daily returns (``date`` + one column per asset).
            Used only to estimate the correlation matrix. If None the assets are
            treated as uncorrelated.
    """

    params = _read_csv(params_csv, "Parameters")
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
        returns = _read_csv(returns_csv, "Daily returns")

        if "date" in returns.columns:
            returns = returns.drop(columns=["date"])

        missing = [a for a in asset_ids if a not in returns.columns]

        if missing:
            raise ValueError(f"Daily returns file has no column for assets: {missing[:5]}")

        returns = returns[list(asset_ids)]       # same asset order as the parameters
        values = returns.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

        # checked BEFORE computing the correlation, so bad data can never leak into it
        if not np.isfinite(values).all():
            bad_cols = [asset_ids[j] for j in np.where(~np.isfinite(values).all(axis=0))[0]][:5]
            raise ValueError(f"Daily returns contain missing / non-numeric / infinite values "
                             f"(assets: {bad_cols})")

        if values.shape[0] < 2:
            raise ValueError("Need at least two daily observations to estimate correlations")

        if (values <= -1.0).any():
            raise ValueError("A daily return of -100 % or less is not valid")

        flat = np.where(values.std(axis=0) < 1e-12)[0]

        if flat.size:
            raise ValueError("Daily returns are constant for assets "
                             f"{[asset_ids[j] for j in flat][:5]}: correlation is undefined")

        corr = np.atleast_2d(np.corrcoef(values, rowvar=False))
        _validate_correlation(corr, asset_ids)
        corr = _nearest_correlation(corr)

    _validate_correlation(corr, asset_ids)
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
