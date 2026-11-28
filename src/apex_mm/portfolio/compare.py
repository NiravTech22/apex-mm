"""W2 walk-forward comparison of allocation rules, with costs, caps and turnover limits.

A rule maps a window of past daily returns to long-only weights (cap per name,
fully invested). At each rebalance index t it sees rows [t - window, t) only;
the trade toward its target is limited to `max_turnover` one-way (the
portfolio moves the corresponding fraction of the way), costs `cost_bps` of
the traded fraction, and weights drift with returns until the next rebalance.

Rules: equal weight; minimum variance on sample, Ledoit-Wolf (the v0.3
champion), EWMA or denoised covariance; risk parity on Ledoit-Wolf; HRP on the
sample or denoised covariance. Monthly paired series (net return and negative
realized variance) feed the champion/challenger harness; perturbation tests
measure how much each rule's weights move when its covariance input is
re-estimated from a resampled window.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from apex_mm.portfolio import optimize as opt
from apex_mm.portfolio import robust
from apex_mm.portfolio.risk import TRADING_DAYS, covariance, drawdowns

DEFAULT_COMPARE = {"window": 252, "rebalance_days": 21, "cost_bps": 10.0, "max_weight": 0.10,
                   "max_turnover": 0.5, "ewma_lambda": 0.94, "cvar_level": 0.05,
                   "perturbation_draws": 50, "seed": 20261127}


def _cov(x: np.ndarray, method: str, config: dict) -> np.ndarray:
    if method == "denoised":
        cov, _ = covariance(x, "sample")
        return robust.denoise(cov, len(x))[0]
    return covariance(x, method, config["ewma_lambda"])[0]


def rules(config: dict) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    cap = float(config["max_weight"])

    def minvar(method):
        return lambda x: opt.minimum_variance(_cov(x, method, config), cap)

    def hrp(method):
        return lambda x: robust.hrp(_cov(x, method, config), cap)

    return {
        "equal_weight": lambda x: np.full(x.shape[1], 1 / x.shape[1]),
        "min_variance_lw": minvar("ledoit_wolf"),
        "min_variance_sample": minvar("sample"),
        "min_variance_ewma": minvar("ewma"),
        "min_variance_denoised": minvar("denoised"),
        "risk_parity_lw": lambda x: opt.risk_parity(_cov(x, "ledoit_wolf", config), cap)[0],
        "hrp": hrp("sample"),
        "hrp_denoised": hrp("denoised"),
    }


def simulate(returns: pd.DataFrame, rule: Callable, config: dict) -> dict:
    x = returns.to_numpy(float)
    window, step = int(config["window"]), int(config["rebalance_days"])
    limit, cost = float(config["max_turnover"]), float(config["cost_bps"]) / 10000
    weights = None
    daily, turnover, charges = [], [], 0.0
    for t in range(window, len(x)):
        charge = 0.0
        if (t - window) % step == 0:
            target = np.asarray(rule(x[t - window:t]), float)
            if weights is None:
                new, traded = target, float(np.abs(target).sum())
            else:
                gap = target - weights
                one_way = float(np.abs(gap).sum()) / 2
                fraction = 1.0 if one_way <= limit or one_way == 0 else limit / one_way
                new = weights + fraction * gap
                traded = float(np.abs(new - weights).sum())
                turnover.append(traded / 2)
            charge = traded * cost
            charges += charge
            weights = new
        day = float(weights @ x[t])
        daily.append((1 - charge) * (1 + day) - 1)
        weights = weights * (1 + x[t]) / (1 + day)
    return {"dates": list(returns.index[window:]), "daily": np.array(daily),
            "mean_one_way_turnover": float(np.mean(turnover)) if turnover else 0.0,
            "max_one_way_turnover": float(np.max(turnover)) if turnover else 0.0,
            "cost_fraction": charges}


def metrics(daily: np.ndarray, level: float) -> dict:
    r = np.asarray(daily, float)
    sd = float(r.std(ddof=1))
    series, _, trough = drawdowns(r)
    k = max(1, int(np.ceil(level * len(r))))
    return {"days": len(r), "annual_return": float(np.prod(1 + r) ** (TRADING_DAYS / len(r)) - 1),
            "annual_volatility": sd * np.sqrt(TRADING_DAYS),
            "max_drawdown": float(series[trough]),
            "cvar_daily": float(-np.sort(r)[:k].mean())}


def monthly(dates, daily: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"r": daily}, index=pd.Index([d.strftime("%Y-%m") for d in dates]))
    grouped = frame.groupby(level=0)["r"]
    return pd.DataFrame({"net_return": grouped.apply(lambda s: float(np.prod(1 + s) - 1)),
                         "neg_variance": grouped.apply(
                             lambda s: -float(np.mean(s.to_numpy() ** 2)) * TRADING_DAYS)})


def perturbation(returns: pd.DataFrame, names: list[str], config: dict, at: int) -> dict:
    """Weight instability when the covariance input is re-estimated from a resampled window.

    The window ending at row `at` is resampled with replacement (i.i.d. days) `draws`
    times; each rule is re-run and its mean L1 weight change reported.
    """
    x = returns.to_numpy(float)[at - int(config["window"]):at]
    rng = np.random.default_rng(int(config["seed"]))
    table = rules(config)
    out = {}
    for name in names:
        base = np.asarray(table[name](x), float)
        moved = [np.asarray(table[name](x[rng.integers(0, len(x), len(x))]), float)
                 for _ in range(int(config["perturbation_draws"]))]
        out[name] = {"instability_l1": robust.weight_instability(base, moved),
                     "max_weight": float(base.max()), "effective_n": float(1 / np.sum(base**2))}
    return out


def true_risk(universe, returns: pd.DataFrame, names: list[str], config: dict) -> dict:
    """Out-of-sample risk of each rule's weights under the known calm/stress covariances."""
    x = returns.to_numpy(float)
    window, step = int(config["window"]), int(config["rebalance_days"])
    table = rules(config)
    covs = [universe.true_covariance(0), universe.true_covariance(1)]
    out = {}
    for name in names:
        values = []
        for t in range(window, len(x), step):
            w = np.asarray(table[name](x[t - window:t]), float)
            regime = int(universe.regimes[t])
            values.append(float(w @ covs[regime] @ w))
        out[name] = {"mean_true_variance_annual": float(np.mean(values)) * TRADING_DAYS}
    return out


def compare(returns: pd.DataFrame, benchmark: pd.Series, config: dict,
            names: list[str] | None = None) -> dict:
    config = {**DEFAULT_COMPARE, **config}
    table = rules(config)
    names = names or list(table)
    runs = {n: simulate(returns, table[n], config) for n in names}
    dates = runs[names[0]]["dates"]
    bench = benchmark.reindex(returns.index).to_numpy(float)[int(config["window"]):]
    out = {"config": config, "start": str(dates[0]), "end": str(dates[-1]), "strategies": {}}
    for n, run in runs.items():
        out["strategies"][n] = {**metrics(run["daily"], config["cvar_level"]),
                                "mean_one_way_turnover": run["mean_one_way_turnover"],
                                "max_one_way_turnover": run["max_one_way_turnover"],
                                "cost_fraction": run["cost_fraction"]}
    out["strategies"]["benchmark"] = metrics(bench, config["cvar_level"])
    out["monthly"] = {n: monthly(dates, run["daily"]) for n, run in runs.items()}
    out["monthly"]["benchmark"] = monthly(dates, bench)
    return out
