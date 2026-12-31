"""Barrier probabilities under geometric Brownian motion (docs/MATH.md, 3 and 6).

`mu` is the arithmetic drift, so E[S_h] = S exp(mu h) and nu = mu - sigma^2/2 is the log
drift. Monitoring is continuous. A touch is an upper bound on a fill.
"""

import math

import numpy as np
from scipy.special import log_ndtr


def _exp_cdf(exponent: float, z: float) -> float:
    """exp(exponent) * N(z) without overflow."""
    return math.exp(min(0.0, exponent + float(log_ndtr(z)))) if exponent > 0 else (
        math.exp(exponent + float(log_ndtr(z))))


def touch_probability(spot: float, limit: float, mu: float, sigma: float, horizon: float,
                      side: str = "buy") -> float:
    """P(price reaches `limit` by `horizon`): from above for a buy, from below for a sell."""
    if min(spot, limit) <= 0 or sigma < 0 or horizon < 0 or side not in ("buy", "sell"):
        raise ValueError("invalid touch inputs")
    sign = 1 if side == "buy" else -1
    b = sign * math.log(limit / spot)
    if b >= 0:
        return 1.0
    if horizon == 0:
        return 0.0
    nu = sign * (mu - sigma * sigma / 2)
    if sigma == 0:
        return 1.0 if nu * horizon <= b else 0.0
    root = sigma * math.sqrt(horizon)
    p = _exp_cdf(0.0, (b - nu * horizon) / root) + _exp_cdf(
        2 * nu * b / sigma**2, (b + nu * horizon) / root)
    return min(1.0, max(0.0, p))


def value_after_touch(spot: float, limit: float, mu: float, sigma: float, horizon: float,
                      side: str = "buy") -> float:
    """E[S_h | the limit was touched by h].

    By the strong Markov property the price restarts at the limit, so this is
    limit * E[exp(mu (h - T)) | T <= h]. With E[S_h 1{touch}] = S e^{mu h} Q(touch), where Q
    has drift mu + sigma^2, it has a closed form. For mu = 0 it equals `limit` exactly:
    with no edge, a filled order is worth what it cost.
    """
    p = touch_probability(spot, limit, mu, sigma, horizon, side)
    sign = 1 if side == "buy" else -1
    if sign * math.log(limit / spot) >= 0:
        return spot * math.exp(mu * horizon)
    if mu == 0 or p < 1e-12:
        return limit
    tilted = touch_probability(spot, limit, mu + sigma * sigma, sigma, horizon, side)
    return spot * math.exp(mu * horizon) * tilted / p


def _touch_grid(b, nu, sigma: float, horizon: float) -> np.ndarray:
    root = sigma * math.sqrt(horizon)
    first = np.exp(log_ndtr((b - nu * horizon) / root))
    second = np.exp(np.minimum(0.0, 2 * nu * b / sigma**2 + log_ndtr((b + nu * horizon) / root)))
    return np.where(b >= 0, 1.0, np.clip(first + second, 0.0, 1.0))


def touch_grid(spot: float, limits, mus, sigma: float, horizon: float, side: str = "buy"
               ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized `touch_probability` and `value_after_touch`: rows are limits, columns drifts."""
    if sigma <= 0 or horizon <= 0:
        raise ValueError("the grid needs positive volatility and horizon")
    limits, mus = np.asarray(limits, float)[:, None], np.asarray(mus, float)[None, :]
    sign = 1 if side == "buy" else -1
    b = sign * np.log(limits / spot)
    p = _touch_grid(b, sign * (mus - sigma**2 / 2), sigma, horizon)
    tilted = _touch_grid(b, sign * (mus + sigma**2 / 2), sigma, horizon)
    forward = spot * np.exp(mus * horizon)
    value = forward * tilted / np.maximum(p, 1e-300)
    value = np.where((mus == 0) | (p < 1e-12), limits, value)
    return p, np.where(b >= 0, forward, value)


def reach_probability(start: float, target: float, mu: float, sigma: float,
                      horizon: float) -> float:
    """P(wealth reaches `target` >= start by `horizon`)."""
    return touch_probability(start, target, mu, sigma, horizon, "sell")


def bridge_reach_monte_carlo(start: float, target: float, mu: float, sigma: float,
                             horizon: float, steps: int, paths: int, seed: int
                             ) -> tuple[float, float]:
    """Monte Carlo reach probability with a Brownian-bridge correction; (estimate, std error)."""
    rng = np.random.default_rng(seed)
    dt = horizon / steps
    level = math.log(target / start)
    x = np.zeros(paths)
    survive = np.ones(paths)
    for _ in range(steps):
        new = x + (mu - sigma**2 / 2) * dt + sigma * math.sqrt(dt) * rng.standard_normal(paths)
        gap = np.maximum(level - x, 0) * np.maximum(level - new, 0)
        survive *= 1 - np.exp(-2 * gap / (sigma**2 * dt))
        x = new
    hit = 1 - survive
    return float(hit.mean()), float(hit.std(ddof=1) / math.sqrt(paths))
