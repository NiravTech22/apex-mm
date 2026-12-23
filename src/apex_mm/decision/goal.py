"""Odds of reaching a savings target. Reports risk; never recommends taking more of it."""

import math

import numpy as np

from apex_mm.decision.touch import reach_probability

STEPS_PER_MONTH = 42  # half trading days; within-step extremes use Brownian bridges
NOTE = ("Odds under a lognormal model with constant volatility. Higher volatility raises the "
        "chance of a large loss as well as the chance of reaching the target; this tool does "
        "not recommend changing risk. Research output, not investment advice.")


def simulate_goal(start: float, target: float, months: int, sharpe: float = 0.0,
                  vol: float = 0.4, monthly_contribution: float = 0.0, drawdown: float = 0.25,
                  paths: int = 40000, seed: int = 20261222) -> dict:
    if min(start, target, vol) <= 0 or months < 1 or monthly_contribution < 0 \
            or not 0 < drawdown < 1 or paths < 1000:
        raise ValueError("goal inputs must be positive, with 0 < drawdown < 1")
    mu, dt = sharpe * vol, 1 / 12 / STEPS_PER_MONTH
    rng = np.random.default_rng(seed)
    nu, s2 = (mu - vol**2 / 2) * dt, vol**2 * dt
    log_w = np.full(paths, math.log(start))
    index, peak = np.zeros(paths), np.zeros(paths)  # investment return only, no contributions
    miss, dipped = np.ones(paths), np.zeros(paths, bool)
    log_target, log_dip = math.log(target), math.log(1 - drawdown)
    for month in range(months):
        for _ in range(STEPS_PER_MONTH):
            step = nu + math.sqrt(s2) * rng.standard_normal(paths)
            new = log_w + step
            gap = np.maximum(log_target - log_w, 0) * np.maximum(log_target - new, 0)
            miss *= -np.expm1(-2 * gap / s2)
            # Exact marginal draws of the bridge maximum and minimum within the step.
            u, v = rng.random(paths), rng.random(paths)
            high = (step + np.sqrt(step**2 - 2 * s2 * np.log1p(-u))) / 2
            low = (step - np.sqrt(step**2 - 2 * s2 * np.log1p(-v))) / 2
            dipped |= index + low - peak <= log_dip
            peak = np.maximum(peak, index + high)
            index += step
            dipped |= index - peak <= log_dip
            log_w = new
        if monthly_contribution and month < months - 1:
            log_w = np.log(np.exp(log_w) + monthly_contribution)
            miss *= log_w < log_target
    hit = 1 - miss
    final = np.exp(log_w)
    exact = None
    if monthly_contribution == 0:
        exact = 1.0 if target <= start else reach_probability(start, target, mu, vol, months / 12)
    simulated = float(hit.mean())
    return {
        "inputs": {"start": start, "target": target, "months": months, "sharpe": sharpe,
                   "vol": vol, "monthly_contribution": monthly_contribution,
                   "drawdown": drawdown, "paths": paths, "seed": seed},
        "probability_reach_target": exact if exact is not None else simulated,
        "method": "closed form" if exact is not None else "Monte Carlo with Brownian bridge",
        "monte_carlo": {"estimate": simulated,
                        "standard_error": float(hit.std(ddof=1) / math.sqrt(paths))},
        "probability_drawdown": float(dipped.mean()),
        "final_value": {"p05": float(np.quantile(final, 0.05)),
                        "median": float(np.median(final)),
                        "p95": float(np.quantile(final, 0.95))},
        "probability_end_below_contributed": float(
            (final < start + monthly_contribution * (months - 1)).mean()),
        "monthly_contribution_needed_without_return": max(0.0, (target - start) / months),
        "required_total_return": target / start - 1,
        "note": NOTE,
    }
