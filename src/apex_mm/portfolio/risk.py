"""Covariance estimators and portfolio risk measures with analytic checks.

Ledoit-Wolf (2004) shrinks the sample covariance toward mu*I, mu the mean
variance, with the optimal intensity estimated from the data (the formula
scikit-learn uses). EWMA uses decay lambda on demeaned returns, weights
normalised to sum to one. Annualisation uses 252 trading days. VaR and CVaR
are one-day losses as positive fractions of portfolio value.
"""

import math

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

TRADING_DAYS = 252


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(x, float)
    n, p = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / n
    if p == 1:
        return sample, 0.0
    x2 = x**2
    trace = x2.sum(axis=0) / n
    mu = trace.sum() / p
    delta_ = np.sum(sample**2)
    beta_ = np.sum(x2.T @ x2) / n
    beta = (beta_ - delta_) / (p * n)
    delta = (delta_ - 2.0 * mu * trace.sum() + p * mu**2) / p
    beta = min(beta, delta)
    shrinkage = 0.0 if beta == 0 else float(beta / delta)
    return (1 - shrinkage) * sample + shrinkage * mu * np.eye(p), shrinkage


def ewma(x: np.ndarray, lam: float = 0.94) -> np.ndarray:
    x = np.asarray(x, float)
    n = len(x)
    weights = lam ** np.arange(n - 1, -1, -1)
    weights /= weights.sum()
    centred = x - np.average(x, axis=0, weights=weights)
    return (centred * weights[:, None]).T @ centred


def covariance(x: np.ndarray, method: str, lam: float = 0.94) -> tuple[np.ndarray, dict]:
    if method == "ledoit_wolf":
        cov, shrinkage = ledoit_wolf(x)
        return cov, {"method": method, "shrinkage": shrinkage}
    if method == "ewma":
        return ewma(x, lam), {"method": method, "lambda": lam}
    if method == "sample":
        return np.cov(np.asarray(x, float), rowvar=False, ddof=1), {"method": method}
    raise ValueError(f"unknown covariance method {method}")


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> tuple[float, np.ndarray]:
    """Portfolio volatility and Euler contributions w_i (cov w)_i / vol, which sum to vol."""
    w = np.asarray(w, float)
    vol = math.sqrt(float(w @ cov @ w))
    return vol, w * (cov @ w) / vol


def var_cvar_from_sample(returns: np.ndarray, confidence: float) -> tuple[float, float]:
    losses = -np.asarray(returns, float)
    var = float(np.quantile(losses, confidence))
    return var, float(losses[losses >= var].mean())


def var_cvar_normal(mean: float, sd: float, confidence: float) -> tuple[float, float]:
    z = stats.norm.ppf(confidence)
    return float(-mean + sd * z), float(-mean + sd * stats.norm.pdf(z) / (1 - confidence))


def var_cvar_monte_carlo(mean: np.ndarray, cov: np.ndarray, w: np.ndarray, confidence: float,
                         draws: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sample = rng.multivariate_normal(mean, cov, size=draws, method="cholesky") @ w
    return var_cvar_from_sample(sample, confidence)


def drawdowns(returns: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Drawdown series of compounded returns and (peak index, trough index) of the worst."""
    wealth = np.cumprod(1 + np.asarray(returns, float))
    peaks = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    series = wealth / peaks - 1
    trough = int(np.argmin(series))
    peak = int(np.argmax(wealth[: trough + 1])) if series[trough] < 0 else trough
    return series, peak, trough


def correlation_clusters(cov: np.ndarray, names: list[str], threshold: float) -> list[list[str]]:
    """Average-linkage groups whose members correlate at least `threshold` on average."""
    if len(names) < 2:
        return [list(names)]
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    distance = squareform(1 - corr, checks=False)
    labels = fcluster(linkage(distance, "average"), t=1 - threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for name, label in zip(names, labels):
        groups.setdefault(int(label), []).append(name)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g))


def concentration(weights: dict[str, float], top_n: int) -> dict:
    values = sorted(weights.values(), reverse=True)
    hhi = float(sum(v * v for v in values))
    return {"hhi": hhi, "effective_positions": 1 / hhi if hhi else None,
            "top_n": top_n, "top_n_weight": float(sum(values[:top_n])),
            "largest_weight": float(values[0]) if values else None}
