"""Shrinkage of signal drift toward zero, and the validation gate (docs/MATH.md, 2)."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize


@dataclass(frozen=True)
class Signal:
    """Estimated excess log return over the decision horizon, with its evidence."""

    name: str
    mu_hat: float
    se: float
    status: str = "unvalidated"  # "validated" only through a passed holdout run
    holdout_run_id: str | None = None
    n: int = 0

    def __post_init__(self):
        if not math.isfinite(self.mu_hat) or not math.isfinite(self.se) or self.se <= 0:
            raise ValueError("signals need a finite estimate and a positive standard error")
        if self.status not in ("validated", "unvalidated"):
            raise ValueError("unknown signal status")
        if self.status == "validated" and not self.holdout_run_id:
            raise ValueError("a validated signal must name its holdout run")


def shrink(mu_hat: float, se: float, tau: float) -> tuple[float, float]:
    """Posterior mean and variance for mu ~ N(0, tau^2) and mu_hat | mu ~ N(mu, se^2)."""
    if se <= 0 or tau < 0:
        raise ValueError("se must be positive and tau nonnegative")
    weight = tau * tau / (tau * tau + se * se)
    return mu_hat * weight, se * se * weight


def fit_tau(mu_hats, ses) -> float:
    """Marginal maximum likelihood of tau from training estimates: mu_hat ~ N(0, tau^2+se^2)."""
    m, s = np.asarray(mu_hats, float), np.asarray(ses, float)
    if len(m) < 2 or m.shape != s.shape or (s <= 0).any():
        raise ValueError("need at least two estimates with positive standard errors")

    def loss(tau2):
        v = tau2 + s**2
        return 0.5 * float(np.sum(np.log(v) + m**2 / v))

    high = float(np.max(m**2)) + 1e-12
    grid = np.linspace(0, high, 201)
    i = int(np.argmin([loss(t) for t in grid]))
    lo, hi = grid[max(0, i - 1)], grid[min(200, i + 1)]
    best = optimize.minimize_scalar(loss, bounds=(lo, hi), method="bounded",
                                    options={"xatol": high * 1e-10})
    tau2 = min((0.0, float(best.x), float(grid[i])), key=loss)
    return math.sqrt(tau2)


def combine(signals: list[Signal], tau: float) -> tuple[float, float]:
    """Drift used for a decision: the precision-weighted, shrunk validated signals.

    Unvalidated signals contribute zero drift and zero claimed precision. With none
    validated the drift is exactly 0 with variance 0: the engine claims no edge.
    Validated estimates are treated as independent.
    """
    live = [s for s in signals if s.status == "validated"]
    if not live or tau == 0:
        return 0.0, 0.0
    precision = sum(1 / s.se**2 for s in live)
    mean = sum(s.mu_hat / s.se**2 for s in live) / precision
    return shrink(mean, math.sqrt(1 / precision), tau)
