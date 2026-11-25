"""Long-only optimizers with position caps (research output; never orders or sizes).

minimum_variance   min w'Sw
risk_parity        equal Euler risk contributions (Spinu's convex form); with binding
                   caps, the closest capped solution in squared contribution error
mean_variance      max w'mu - (risk_aversion/2) w'Sw with Bayes-Stein shrunk mu (Jorion 1986)
black_litterman    mean-variance on a Black-Litterman posterior whose only views are capped
                   insider-signal views; enabled only when the M6 holdout supports the signal
All weights are >= 0, <= max_weight and sum to one.
"""

import numpy as np
from scipy.optimize import minimize

from apex_mm.portfolio.risk import risk_contributions


def _check_caps(n: int, cap: float) -> None:
    if not 0 < cap <= 1 or cap * n < 1 - 1e-12:
        raise ValueError(f"max_weight {cap} is infeasible for {n} assets")


def _slsqp(objective, n: int, cap: float, start=None, jac=None) -> np.ndarray:
    _check_caps(n, cap)
    x0 = np.full(n, 1 / n) if start is None else np.clip(start, 0, cap)
    result = minimize(objective, x0, jac=jac, method="SLSQP", bounds=[(0.0, cap)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                    "jac": lambda w: np.ones_like(w)}],
                      options={"ftol": 1e-15, "maxiter": 2000})
    if not result.success:
        raise ValueError(f"optimizer failed: {result.message}")
    w = np.clip(result.x, 0, cap)
    return w / w.sum()


def minimum_variance(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    scale = float(np.mean(np.diag(cov)))
    c = cov / scale
    return _slsqp(lambda w: w @ c @ w, len(cov), cap, jac=lambda w: 2 * c @ w)


def risk_parity(cov: np.ndarray, cap: float = 1.0) -> tuple[np.ndarray, bool]:
    """Weights and whether caps forced a departure from exactly equal contributions."""
    n = len(cov)
    _check_caps(n, cap)
    scale = float(np.mean(np.diag(cov)))
    c = cov / scale
    budget = np.full(n, 1 / n)
    result = minimize(lambda y: 0.5 * y @ c @ y - budget @ np.log(y),
                      np.full(n, 1.0), jac=lambda y: c @ y - budget / y, method="L-BFGS-B",
                      bounds=[(1e-12, None)] * n, options={"ftol": 1e-15, "gtol": 1e-12})
    w = result.x / result.x.sum()
    if w.max() <= cap + 1e-12:
        return w, False

    def error(weights):
        vol, rc = risk_contributions(weights, c)
        return float(np.sum((rc / vol - budget) ** 2))

    return _slsqp(error, n, cap, start=np.minimum(w, cap)), True


def shrunk_means(x: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, float]:
    """Jorion (1986) Bayes-Stein: shrink sample means toward the minimum-variance mean."""
    t, p = x.shape
    mean = x.mean(axis=0)
    inverse = np.linalg.inv(cov)
    ones = np.ones(p)
    target = float(ones @ inverse @ mean / (ones @ inverse @ ones))
    gap = mean - target
    denominator = (p + 2) + t * float(gap @ inverse @ gap)
    weight = float(min(1.0, (p + 2) / denominator)) if denominator > 0 else 1.0
    return (1 - weight) * mean + weight * target, weight


def mean_variance(mu: np.ndarray, cov: np.ndarray, risk_aversion: float,
                  cap: float = 1.0) -> np.ndarray:
    scale = float(np.mean(np.diag(cov)))
    c, m = cov / scale, np.asarray(mu, float) / scale
    return _slsqp(lambda w: -(w @ m) + 0.5 * risk_aversion * (w @ c @ w), len(cov), cap,
                  jac=lambda w: -m + risk_aversion * c @ w)


def black_litterman_posterior(cov: np.ndarray, reference_weights: np.ndarray,
                              views: dict[int, float], tau: float, delta: float,
                              confidence: float, view_cap: float) -> tuple[np.ndarray, dict]:
    """Posterior means with absolute views on single assets, each view clipped to +-view_cap."""
    prior = delta * cov @ reference_weights
    if not views:
        return prior, {"prior": prior.tolist(), "views": {}}
    index = sorted(views)
    p = np.zeros((len(index), len(cov)))
    for row, asset in enumerate(index):
        p[row, asset] = 1.0
    q = np.array([float(np.clip(views[a], -view_cap, view_cap)) for a in index])
    omega = np.diag(np.diag(p @ (tau * cov) @ p.T)) * (1 - confidence) / confidence
    inv_tau = np.linalg.inv(tau * cov)
    inv_omega = np.linalg.inv(omega)
    posterior = np.linalg.solve(inv_tau + p.T @ inv_omega @ p,
                                inv_tau @ prior + p.T @ inv_omega @ q)
    return posterior, {"prior": prior.tolist(), "views": dict(zip(index, q.tolist()))}


def trade_summary(current: np.ndarray, target: np.ndarray, value: float, cost_bps: float) -> dict:
    traded = float(np.abs(np.asarray(target) - np.asarray(current)).sum())
    return {"one_way_turnover": traded / 2, "traded_fraction": traded,
            "estimated_cost": traded * value * cost_bps / 10000, "cost_bps": cost_bps}
