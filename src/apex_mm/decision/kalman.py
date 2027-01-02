"""Fair value: a random-walk-with-drift log price observed with noise (docs/MATH.md, 1).

    x[t+dt] = x[t] + mu*dt + w,  w ~ N(0, sigma^2*dt);   y[t] = x[t] + v,  v ~ N(0, R)

For daily closes of liquid stocks R is tiny and the filtered value is essentially the
last price. Filtering is not an edge; only a validated drift can be one.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class Filtered:
    mean: np.ndarray  # filtered E[x_t | y_1..t]
    var: np.ndarray
    innovations: np.ndarray  # standardized; the first (diffuse) one is excluded
    log_likelihood: float


def steady_state_gain(q: float, r: float) -> float:
    """Gain of the stationary filter with state noise q and observation noise r per step."""
    if q < 0 or r < 0 or q + r == 0:
        raise ValueError("noise variances must be nonnegative and not both zero")
    if q == 0:
        return 0.0
    prior = (q + math.sqrt(q * q + 4 * q * r)) / 2
    return prior / (prior + r)


def microprice(bid, ask, bid_size, ask_size):
    return (np.multiply(ask, bid_size) + np.multiply(bid, ask_size)) / np.add(bid_size, ask_size)


def kalman(y, dt, sigma: float, r: float, mu: float = 0.0) -> Filtered:
    """Filter observations with the time gap `dt[i]` before each observation (dt[0] unused)."""
    y, dt = np.asarray(y, float), np.asarray(dt, float)
    if y.ndim != 1 or len(y) == 0 or dt.shape != y.shape or not np.isfinite(y).all():
        raise ValueError("observations and time steps must be finite and equally long")
    if (dt[1:] < 0).any() or sigma < 0 or r < 0:
        raise ValueError("time steps and noise levels must be nonnegative")
    n = len(y)
    mean, var, z = np.empty(n), np.empty(n), np.empty(max(0, n - 1))
    m, p, ll = float(y[0]), r, 0.0  # diffuse prior: the first observation sets the level
    mean[0], var[0] = m, p
    for i in range(1, n):
        m += mu * dt[i]
        p += sigma * sigma * dt[i]
        s = p + r
        e = y[i] - m
        if s <= 0:
            raise ValueError("degenerate filter: zero innovation variance")
        gain = p / s
        m += gain * e
        p *= 1 - gain
        mean[i], var[i], z[i - 1] = m, p, e / math.sqrt(s)
        ll -= 0.5 * (math.log(2 * math.pi * s) + e * e / s)
    return Filtered(mean, var, z, ll)


def fit(y, dt) -> dict:
    """Maximum-likelihood sigma and R (training data only). mu is not estimated here."""
    y, dt = np.asarray(y, float), np.asarray(dt, float)
    if len(y) < 10:
        raise ValueError("need at least ten observations to fit the filter")
    diffs = np.diff(y)
    rate = float(np.sum(diffs**2) / np.sum(dt[1:]))
    if rate <= 0:
        raise ValueError("constant prices cannot be fitted")
    scale = math.sqrt(rate)
    lag = float(np.mean(diffs[1:] * diffs[:-1]))
    r0 = max(-lag, 1e-4 * float(np.mean(diffs**2)))

    def loss(theta):
        return -kalman(y, dt, scale * math.exp(theta[0]),
                       r0 * math.exp(theta[1])).log_likelihood

    best = min((optimize.minimize(loss, start, method="L-BFGS-B",
                                  bounds=[(-6, 3), (-18, 8)])
                for start in ([-0.2, 0.0], [0.0, -6.0])), key=lambda o: o.fun)
    sigma, r = scale * math.exp(best.x[0]), r0 * math.exp(best.x[1])
    done = kalman(y, dt, sigma, r)
    return {"sigma": sigma, "R": r, "log_likelihood": done.log_likelihood, "n": len(y),
            "innovation_mean": float(done.innovations.mean()),
            "innovation_sd": float(done.innovations.std(ddof=1)),
            "ljung_box": ljung_box(done.innovations, min(10, len(y) // 5))}


def ljung_box(z, lags: int = 10) -> dict:
    z = np.asarray(z, float)
    n = len(z)
    if not 0 < lags < n:
        raise ValueError("lags must be between 1 and n - 1")
    c = z - z.mean()
    total = float(c @ c)
    if total <= 0:
        raise ValueError("constant series")
    rho = np.array([float(c[k:] @ c[:-k]) / total for k in range(1, lags + 1)])
    q = n * (n + 2) * float(np.sum(rho**2 / (n - np.arange(1, lags + 1))))
    return {"statistic": q, "lags": lags, "p_value": float(stats.chi2.sf(q, lags))}
