"""
Core of the Monte Carlo engine: the function every worker executes, and the
mergeable partial statistics it returns.

Why partial statistics instead of returning every simulated value?
    10,000,000 simulations = 80 MB of floats that would have to travel between
    processes. Instead each task returns a small, mergeable summary:

        n, mean, M2           -> mean and standard deviation (Chan's parallel algorithm)
        n_loss                -> probability of loss
        min / max / worst-k   -> worst-case outcomes (exact)
        histogram (+ sums)    -> VaR and Expected Shortfall (error <= one bin width)

Reproducibility:
    Chunk ``i`` always uses the random stream SeedSequence(seed, spawn_key=(i,)).
    So for the same seed, number of simulations, chunk size and settings, all three
    modes simulate the same scenarios whichever worker runs a chunk, and a chunk that
    is re-run after a worker failure gives the same result again.
    This holds on one machine / one library build. Across different platforms or
    numpy / BLAS versions the last floating-point digits may differ, so comparisons
    between runs must use a numerical tolerance (the tests use 1e-12) rather than ==.
"""

import os
import time
from dataclasses import dataclass

import numpy as np

from .config import (
    TRADING_DAYS_PER_YEAR,
    MAX_BATCH_SIZE,
    WORST_CASE_COUNT,
    HIST_BINS,
    HIST_SIGMA_SPAN,
)
from .market_model import analytic_moments
from .threads import limit_blas_threads


# ----------------------------------------------------------------------------
# Model handed to the workers (small: a 30x30 matrix is ~7 KB)
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class SimulationModel:
    drift: np.ndarray        # (d,)   (mu - sigma^2/2) * T
    chain_t: np.ndarray      # (d, d) transpose of sqrt(T) * diag(sigma) * L
    weights: np.ndarray      # (d,)
    hist_lo: float
    hist_hi: float
    n_bins: int
    initial_value: float
    horizon_days: int

    @property
    def bin_width(self):
        return (self.hist_hi - self.hist_lo) / self.n_bins


def build_model(market, horizon_days, initial_value, n_bins=HIST_BINS,
                sigma_span=HIST_SIGMA_SPAN):
    """Pre-compute everything the workers need (done once, in the driver)."""

    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive")

    if initial_value <= 0:
        raise ValueError("initial_value must be positive")

    if not np.isfinite(initial_value):
        raise ValueError("initial_value must be finite")

    T = horizon_days / TRADING_DAYS_PER_YEAR

    try:
        chol = np.linalg.cholesky(market.corr)
    except np.linalg.LinAlgError:
        # perfectly correlated assets give a singular matrix; any A with A A^T = corr works
        values, vectors = np.linalg.eigh(market.corr)
        chol = vectors * np.sqrt(np.clip(values, 0.0, None))

    chain = np.sqrt(T) * (market.sigma[:, None] * chol)        # diag(sigma) @ L
    drift = (market.mu - 0.5 * market.sigma ** 2) * T

    moments = analytic_moments(market, horizon_days)
    span = sigma_span * moments["std_return"]

    lo = max(-1.0, moments["mean_return"] - span)              # R can never be below -100 %
    hi = moments["mean_return"] + span

    return SimulationModel(
        drift=np.ascontiguousarray(drift),
        chain_t=np.ascontiguousarray(chain.T),
        weights=np.ascontiguousarray(market.weights),
        hist_lo=float(lo),
        hist_hi=float(hi),
        n_bins=int(n_bins),
        initial_value=float(initial_value),
        horizon_days=int(horizon_days),
    )


# ----------------------------------------------------------------------------
# The task executed by every worker
# ----------------------------------------------------------------------------

def generate_returns(model, n, rng):
    """
    Simulate ``n`` market scenarios and return the portfolio return of each one.
    Scenarios are generated in batches so memory stays small even for huge chunks.
    """

    d = len(model.weights)
    out = np.empty(n)

    for start in range(0, n, MAX_BATCH_SIZE):
        stop = min(start + MAX_BATCH_SIZE, n)

        z = rng.standard_normal((stop - start, d))          # random market shocks
        asset_log_returns = model.drift + z @ model.chain_t  # correlated asset returns
        np.exp(asset_log_returns, out=asset_log_returns)     # growth factor per asset
        out[start:stop] = asset_log_returns @ model.weights - 1.0  # V_T / V_0 - 1

    return out


def partial_statistics(returns, model):
    """Summarise one chunk of portfolio returns into a small mergeable record."""

    n = returns.size
    mean = float(returns.mean())
    m2 = float(np.sum((returns - mean) ** 2))

    k = min(WORST_CASE_COUNT, n)
    worst = np.sort(np.partition(returns, k - 1)[:k]) if k < n else np.sort(returns)

    idx = np.floor((returns - model.hist_lo) / model.bin_width).astype(np.int64)
    n_under = int(np.count_nonzero(idx < 0))                # outside the range: clipped into the end bins
    n_over = int(np.count_nonzero(idx >= model.n_bins))
    np.clip(idx, 0, model.n_bins - 1, out=idx)

    return {
        "n": int(n),
        "mean": mean,
        "m2": m2,
        "n_loss": int(np.count_nonzero(returns < 0.0)),
        "min": float(returns.min()),
        "max": float(returns.max()),
        "worst": worst,
        "n_underflow": n_under,
        "n_overflow": n_over,
        "hist_counts": np.bincount(idx, minlength=model.n_bins),
        "hist_sums": np.bincount(idx, weights=returns, minlength=model.n_bins),
    }


# Set by the multiprocessing pool initializer: a shared counter of tasks running right now.
_ACTIVE_COUNTER = None


def _mark_active(delta):
    counter = _ACTIVE_COUNTER

    if counter is not None:
        with counter.get_lock():
            counter.value += delta


def simulate_chunk(task):
    """
    Execute one task = one chunk of simulations. Runs inside a worker process.

    task = (chunk_id, n_simulations, seed, model, fail)
    Returns a dict with the partial statistics plus timing information, or a dict
    with an "error" entry if the task failed (so one bad task never kills the run).
    """

    chunk_id, n, seed, model, fail = task
    started = time.time()
    t0 = time.perf_counter()
    _mark_active(+1)

    try:
        if fail:
            raise RuntimeError(f"Injected failure in chunk {chunk_id}")

        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(chunk_id,)))
        returns = generate_returns(model, n, rng)
        partial = partial_statistics(returns, model)
        error = None

    except Exception as exc:                              # noqa: BLE001
        partial = None
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _mark_active(-1)

    return {
        "chunk_id": chunk_id,
        "n": n,
        "partial": partial,
        "error": error,
        "task_time": time.perf_counter() - t0,
        "started": started,
        "finished": time.time(),
        "worker": f"pid-{os.getpid()}",
    }


def warm_up(model):
    """
    Run once in every worker process: limit BLAS to one thread (fair speed-up
    comparison) and initialise numpy so start-up cost is not timed as computation.
    Returns the thread count actually in effect, so tests can verify it.
    """

    threads = limit_blas_threads(1)
    rng = np.random.default_rng(0)
    partial_statistics(generate_returns(model, 256, rng), model)
    return {"pid": os.getpid(), "blas_threads": threads}


# ----------------------------------------------------------------------------
# Merging and final statistics (done once, in the driver)
# ----------------------------------------------------------------------------

def merge_partials(partials):
    """
    Combine chunk summaries. Partials are sorted by chunk id first so the result
    does not depend on the order in which workers finished (bit-for-bit
    reproducible across modes). Mean / variance use Chan's parallel algorithm.
    """

    partials = sorted(partials, key=lambda p: p["chunk_id"])

    if not partials:
        raise ValueError("No partial results to merge")

    n = 0
    mean = 0.0
    m2 = 0.0
    n_loss = 0
    n_under = 0
    n_over = 0
    lo = np.inf
    hi = -np.inf
    worst = []
    counts = None
    sums = None

    for item in partials:
        p = item["partial"]
        n_b = p["n"]
        delta = p["mean"] - mean
        total = n + n_b

        mean += delta * n_b / total
        m2 += p["m2"] + delta * delta * n * n_b / total
        n = total

        n_loss += p["n_loss"]
        n_under += p["n_underflow"]
        n_over += p["n_overflow"]
        lo = min(lo, p["min"])
        hi = max(hi, p["max"])
        worst.append(p["worst"])

        if counts is None:
            counts = p["hist_counts"].copy()
            sums = p["hist_sums"].copy()
        else:
            counts += p["hist_counts"]
            sums += p["hist_sums"]

    worst = np.sort(np.concatenate(worst))[:WORST_CASE_COUNT]

    return {
        "n": n,
        "mean": mean,
        "m2": m2,
        "n_loss": n_loss,
        "n_underflow": n_under,
        "n_overflow": n_over,
        "min": lo,
        "max": hi,
        "worst": worst,
        "hist_counts": counts,
        "hist_sums": sums,
    }


def histogram_quantile(merged, model, q):
    """
    q-quantile of the portfolio return and the mean of all returns at or below it
    (Expected Shortfall), both read from the merged histogram.
    """

    counts = merged["hist_counts"]
    sums = merged["hist_sums"]
    n = merged["n"]
    width = model.bin_width

    target = q * n
    cumulative = np.cumsum(counts)
    k = int(np.searchsorted(cumulative, target, side="left"))
    k = min(k, len(counts) - 1)

    before = float(cumulative[k - 1]) if k > 0 else 0.0
    in_bin = float(counts[k])
    fraction = (target - before) / in_bin if in_bin > 0 else 0.0

    quantile = model.hist_lo + (k + fraction) * width

    bin_mean = sums[k] / in_bin if in_bin > 0 else 0.0
    tail_sum = float(sums[:k].sum()) + (target - before) * bin_mean
    tail_mean = tail_sum / target if target > 0 else float("nan")

    # Tails that fall in the clipped end bins are bounded by the exact min / max.
    quantile = float(np.clip(quantile, merged["min"], merged["max"]))

    return quantile, float(tail_mean)


def quantile_is_resolved(merged, model, q):
    """
    False when the q-quantile lies in a CLIPPED end bin (values outside the histogram
    range were counted in bin 0 / the last bin), because then its position inside that
    bin is not known. The exact min / max are still reported separately.
    """

    counts = merged["hist_counts"]
    target = q * merged["n"]
    cumulative = np.cumsum(counts)
    k = min(int(np.searchsorted(cumulative, target, side="left")), len(counts) - 1)

    if k == 0 and merged["n_underflow"] > 0:
        return False

    if k == len(counts) - 1 and merged["n_overflow"] > 0:
        return False

    return True


FINAL_VALUE_PERCENTILES = (5, 25, 50, 75, 95)


def finalize_statistics(merged, model, confidence_levels):
    """
    Turn merged partials into the financial metrics required by the task.

    Exact:        n, mean, std, probability of loss, min / max, worst-10.
    Approximate:  VaR, Expected Shortfall and the percentiles, read from a histogram.
                  Their numerical error is at most ``histogram_bin_width`` (reported in
                  ``var_resolution_usd``) on top of the normal sampling error that
                  shrinks with 1/sqrt(N). Anything that could make them less accurate is
                  listed in ``warnings``.
    Portfolio values are reported as well as returns:  V = V0 * (1 + R).
    """

    n = merged["n"]
    v0 = model.initial_value

    std = float(np.sqrt(merged["m2"] / (n - 1))) if n > 1 else 0.0
    p_loss = merged["n_loss"] / n
    worst = [float(x) for x in merged["worst"]]
    warnings = []

    stats = {
        "n_simulations": int(n),
        "initial_value": float(v0),
        "mean_return": float(merged["mean"]),
        "std_return": std,
        "expected_final_value": float(v0 * (1.0 + merged["mean"])),
        "probability_of_loss": float(p_loss),
        # standard errors: how much the estimates still fluctuate because n is finite
        "se_mean_return": std / np.sqrt(n),
        "se_probability_of_loss": float(np.sqrt(p_loss * (1.0 - p_loss) / n)),
        "worst_return": float(merged["min"]),
        "worst_final_value": float(v0 * (1.0 + merged["min"])),
        "worst_10_returns": worst,
        "worst_10_final_values": [float(v0 * (1.0 + r)) for r in worst],
        "best_return": float(merged["max"]),
        "best_final_value": float(v0 * (1.0 + merged["max"])),
        "var": {},
        "expected_shortfall": {},
        "final_value_percentiles": {},
        "histogram_bin_width": model.bin_width,
        "var_resolution_usd": model.bin_width * v0,
        "histogram_range": [model.hist_lo, model.hist_hi],
        "histogram_underflow": int(merged["n_underflow"]),
        "histogram_overflow": int(merged["n_overflow"]),
        "approximation_note": (
            "VaR, expected shortfall and percentiles are histogram approximations "
            f"(resolution {model.bin_width * v0:,.2f} USD); mean, std, probability of loss "
            "and worst-case values are exact."),
        "warnings": warnings,
    }

    if merged["n_underflow"] or merged["n_overflow"]:
        warnings.append(
            f"{merged['n_underflow']} simulations fell below and {merged['n_overflow']} above "
            f"the histogram range [{model.hist_lo:.4f}, {model.hist_hi:.4f}]; they were counted "
            "in the end bins. Mean, std, min and max are unaffected.")

    for level in confidence_levels:
        if not 0.0 < level < 1.0:
            raise ValueError("Confidence levels must be between 0 and 1")

        quantile, tail_mean = histogram_quantile(merged, model, 1.0 - level)
        key = f"{level:.4g}"

        # VaR / ES are reported as positive LOSS amounts (negative = still a gain).
        stats["var"][key] = {"return": -quantile, "usd": -quantile * v0}
        stats["expected_shortfall"][key] = {"return": -tail_mean, "usd": -tail_mean * v0}

        if not quantile_is_resolved(merged, model, 1.0 - level):
            warnings.append(
                f"VaR at {level:.4g} lies in a clipped histogram end bin and is not reliable; "
                "the exact worst / best values are reported separately.")

        if n * (1.0 - level) < 100:
            warnings.append(
                f"Only {n * (1.0 - level):.0f} simulations fall in the {level:.4g} tail: "
                "VaR / ES have a large sampling error. Use more simulations.")

    for pct in FINAL_VALUE_PERCENTILES:
        quantile, _ = histogram_quantile(merged, model, pct / 100.0)
        stats["final_value_percentiles"][str(pct)] = float(v0 * (1.0 + quantile))

    return stats
