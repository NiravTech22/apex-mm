"""Trade arrivals: exponential Hawkes process and its Poisson baseline (docs/MATH.md, 5)."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class Hawkes:
    base: float
    alpha: float
    beta: float

    def __post_init__(self):
        if self.base <= 0 or self.alpha < 0 or self.beta <= 0 or self.alpha / self.beta >= 1:
            raise ValueError("Hawkes needs base > 0, alpha >= 0 and alpha/beta < 1")

    @property
    def mean_rate(self) -> float:
        return self.base / (1 - self.alpha / self.beta)


def simulate(params: Hawkes, horizon: float, rng: np.random.Generator) -> np.ndarray:
    """Ogata thinning on [0, horizon)."""
    times, t, excite = [], 0.0, 0.0
    while True:
        bound = params.base + excite
        wait = rng.exponential(1 / bound)
        t += wait
        if t >= horizon:
            return np.array(times)
        excite *= math.exp(-params.beta * wait)
        if rng.random() * bound <= params.base + excite:
            times.append(t)
            excite += params.alpha


def _excitation(times: np.ndarray, beta: float) -> np.ndarray:
    """A[i] = sum_{j<i} exp(-beta (t_i - t_j)), computed recursively."""
    out = np.zeros(len(times))
    decay = np.exp(-beta * np.diff(times))
    for i in range(1, len(times)):
        out[i] = decay[i - 1] * (1 + out[i - 1])
    return out


def log_likelihood(params: Hawkes, times, horizon: float, start: float = 0.0) -> float:
    """Log likelihood of the events in [start, horizon); earlier events only excite."""
    times = np.asarray(times, float)
    if (np.diff(times) < 0).any():
        raise ValueError("event times must be sorted")
    scored = times >= start
    rates = params.base + params.alpha * _excitation(times, params.beta)
    ratio = params.alpha / params.beta
    since = np.maximum(times, start)
    compensator = params.base * (horizon - start) + ratio * float(
        np.sum(np.exp(-params.beta * (since - times)) - np.exp(-params.beta * (horizon - times))))
    return float(np.sum(np.log(rates[scored])) - compensator)


def poisson_log_likelihood(rate: float, count: int, duration: float) -> float:
    return count * math.log(rate) - rate * duration


def fit(times, horizon: float) -> Hawkes:
    """Maximum likelihood with alpha/beta < 1 enforced by the parametrization."""
    times = np.asarray(times, float)
    if len(times) < 20:
        raise ValueError("need at least 20 events to fit a Hawkes process")
    rate = len(times) / horizon

    def unpack(theta):
        ratio = 0.999 / (1 + math.exp(-theta[1]))
        beta = math.exp(theta[2])
        return Hawkes(math.exp(theta[0]), ratio * beta, beta)

    def loss(theta):
        return -log_likelihood(unpack(theta), times, horizon) / len(times)

    best = min((optimize.minimize(loss, [math.log(rate * 0.6), 0.0, math.log(b * rate)],
                                  method="L-BFGS-B",
                                  bounds=[(math.log(rate) - 9, math.log(rate) + 1), (-9, 9),
                                          (math.log(rate) - 7, math.log(rate) + 9)])
                for b in (1.0, 20.0)), key=lambda o: o.fun)
    return unpack(best.x)


def rescaled(params: Hawkes, times, start: float = 0.0) -> np.ndarray:
    """Compensator increments between events: iid Exp(1) if the model is right."""
    times = np.asarray(times, float)
    a = _excitation(times, params.beta)
    gaps = np.diff(times)
    inc = params.base * gaps + params.alpha / params.beta * (1 + a[:-1]) * (
        1 - np.exp(-params.beta * gaps))
    return inc[times[:-1] >= start]


def ks_exponential(increments) -> dict:
    result = stats.kstest(np.asarray(increments, float), "expon")
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue),
            "n": len(increments)}


def choose_flow(times, horizon: float, train_share: float = 0.7) -> dict:
    """Fit on the first part, compare out of sample, and keep Poisson unless Hawkes wins."""
    times = np.asarray(times, float)
    cut = horizon * train_share
    train = times[times < cut]
    model = fit(train, cut)
    rate = len(train) / cut
    n_test = int((times >= cut).sum())
    hawkes_ll = log_likelihood(model, times, horizon, cut)
    poisson_ll = poisson_log_likelihood(rate, n_test, horizon - cut)
    return {"hawkes": {"base": model.base, "alpha": model.alpha, "beta": model.beta,
                       "branching": model.alpha / model.beta},
            "poisson_rate": rate, "n_train": len(train), "n_test": n_test,
            "test_log_likelihood_gain_per_event": (hawkes_ll - poisson_ll) / max(1, n_test),
            "chosen": "hawkes" if hawkes_ll > poisson_ll else "poisson",
            "ks_hawkes_test": ks_exponential(rescaled(model, times, cut)),
            "ks_poisson_test": ks_exponential(rate * np.diff(times[times >= cut]))}
