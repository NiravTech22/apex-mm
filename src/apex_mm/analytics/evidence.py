"""Uncertainty and calibration statistics shared by backtests, replay and paper trading."""

import math
from itertools import pairwise

import numpy as np
from scipy import stats

EULER = 0.5772156649015329


def newey_west_se(x, lags: int) -> float:
    """Standard error of the mean with Bartlett weights, for overlapping or correlated data."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 or lags < 0:
        raise ValueError("need two observations and nonnegative lags")
    e = x - x.mean()
    total = float(e @ e)
    for k in range(1, min(lags, n - 1) + 1):
        total += 2 * (1 - k / (lags + 1)) * float(e[k:] @ e[:-k])
    return math.sqrt(max(total, 0.0)) / n


def bootstrap_indices(n: int, block: float, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap (Politis-Romano): geometric blocks with mean length `block`."""
    if n < 1 or block < 1:
        raise ValueError("block length must be at least one")
    start = rng.random((draws, n)) < 1 / block
    start[:, 0] = True
    picks = rng.integers(0, n, (draws, n))
    index = np.empty((draws, n), int)
    index[:, 0] = picks[:, 0]
    for j in range(1, n):
        index[:, j] = np.where(start[:, j], picks[:, j], (index[:, j - 1] + 1) % n)
    return index


def mean_interval(x, block: float = 1, draws: int = 4000, seed: int = 0,
                  alpha: float = 0.05) -> dict:
    x = np.asarray(x, float)
    if len(x) < 2:
        return {"n": len(x), "mean": float(x.mean()) if len(x) else None, "lo": None, "hi": None}
    means = x[bootstrap_indices(len(x), block, draws, np.random.default_rng(seed))].mean(axis=1)
    return {"n": len(x), "mean": float(x.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2))}


def sharpe_statistics(returns, periods: float = 252, block: float = 1, draws: int = 2000,
                      seed: int = 0) -> dict:
    """Annualized Sharpe ratio with a block-bootstrap interval, and the moments it needs."""
    x = np.asarray(returns, float)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return {"sharpe": 0.0, "lo": None, "hi": None, "n": len(x), "skew": 0.0, "kurtosis": 3.0}
    sample = x[bootstrap_indices(len(x), block, draws, np.random.default_rng(seed))]
    sd = sample.std(axis=1, ddof=1)
    draws_sr = np.divide(sample.mean(axis=1), sd, out=np.zeros(draws), where=sd > 0)
    root = math.sqrt(periods)
    return {"sharpe": float(x.mean() / x.std(ddof=1) * root),
            "lo": float(np.quantile(draws_sr, 0.025) * root),
            "hi": float(np.quantile(draws_sr, 0.975) * root), "n": len(x),
            "skew": float(stats.skew(x)), "kurtosis": float(stats.kurtosis(x, fisher=False))}


def expected_max_sharpe(trial_sharpes) -> float:
    """Expected best per-period Sharpe among N skill-less trials (Bailey-Lopez de Prado)."""
    x = np.asarray(trial_sharpes, float)
    n = len(x)
    if n < 2:
        return 0.0
    z = stats.norm.ppf
    return float(x.std(ddof=1) * ((1 - EULER) * z(1 - 1 / n) + EULER * z(1 - 1 / (n * math.e))))


def _spread_term(sharpe, skew, kurtosis) -> float:
    return max(1e-12, 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2)


def deflated_sharpe(sharpe: float, n: int, skew: float, kurtosis: float, trial_sharpes) -> float:
    """P(true per-period Sharpe > what the best of all recorded trials would show by luck)."""
    benchmark = expected_max_sharpe(trial_sharpes)
    return float(stats.norm.cdf((sharpe - benchmark) * math.sqrt(n - 1)
                                / math.sqrt(_spread_term(sharpe, skew, kurtosis))))


def minimum_track_record(sharpe: float, skew: float, kurtosis: float,
                         confidence: float = 0.95) -> float:
    """Observations needed for a per-period Sharpe to exceed zero at the given confidence."""
    if sharpe <= 0:
        return math.inf
    z = stats.norm.ppf(confidence)
    return float(1 + _spread_term(sharpe, skew, kurtosis) * (z / sharpe) ** 2)


def max_drawdown(returns) -> float:
    wealth = np.concatenate([[1.0], np.cumprod(1 + np.asarray(returns, float))])
    return float(np.max(1 - wealth / np.maximum.accumulate(wealth)))


def brier(probabilities, outcomes) -> dict:
    p, y = np.asarray(probabilities, float), np.asarray(outcomes, float)
    if len(p) == 0 or p.shape != y.shape or ((p < 0) | (p > 1)).any():
        raise ValueError("need matching probabilities in [0, 1] and outcomes")
    rows = []
    edges = np.linspace(0, 1, 11)
    for lo, hi in pairwise(edges):
        inside = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if inside.any():
            rows.append({"from": float(lo), "to": float(hi), "n": int(inside.sum()),
                         "predicted": float(p[inside].mean()), "observed": float(y[inside].mean())})
    base = float(y.mean())
    return {"n": len(p), "brier": float(np.mean((p - y) ** 2)),
            "brier_base_rate": base * (1 - base), "reliability": rows}


def interval_coverage(lower, upper, actual) -> dict:
    lower, upper, actual = (np.asarray(v, float) for v in (lower, upper, actual))
    inside = (actual >= lower) & (actual <= upper)
    n = len(inside)
    if n == 0:
        return {"n": 0, "coverage": None, "standard_error": None}
    rate = float(inside.mean())
    return {"n": n, "coverage": rate, "standard_error": math.sqrt(rate * (1 - rate) / n)}
