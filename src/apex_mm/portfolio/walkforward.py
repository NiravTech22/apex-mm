"""Walk-forward backtest of allocation rules against equal weight and the benchmark.

At each rebalance index t the rule sees only return rows [t - window, t) and
sets target weights applied from row t onward; weights then drift with
returns until the next rebalance. Trading cost (bps of the traded fraction)
is deducted on rebalance days. The benchmark is buy-and-hold with no cost.
Only complete rows are used, so every asset has a return on every day.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from apex_mm.portfolio.risk import TRADING_DAYS, drawdowns


def performance(returns: np.ndarray) -> dict:
    r = np.asarray(returns, float)
    if len(r) == 0:
        return {"days": 0}
    wealth = float(np.prod(1 + r))
    sd = float(r.std(ddof=1)) if len(r) > 1 else float("nan")
    series, _, trough = drawdowns(r)
    return {"days": len(r), "total_return": wealth - 1,
            "annual_return": wealth ** (TRADING_DAYS / len(r)) - 1,
            "annual_volatility": sd * np.sqrt(TRADING_DAYS),
            "sharpe_zero_rate": float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else None,
            "max_drawdown": float(series[trough])}


def walk_forward(returns: pd.DataFrame, benchmark: pd.Series,
                 rules: dict[str, Callable[[np.ndarray], np.ndarray]], window: int,
                 rebalance_days: int, cost_bps: float) -> dict:
    data = returns.dropna()
    if len(data) <= window:
        raise ValueError(f"need more than {window} complete rows, have {len(data)}")
    x = data.to_numpy(float)
    n_assets = x.shape[1]
    rules = {**rules, "equal_weight": lambda _: np.full(n_assets, 1 / n_assets)}
    starts = list(range(window, len(x), rebalance_days))
    out = {}
    for name, rule in rules.items():
        weights = None
        daily, schedule, turnover, costs = [], [], [], 0.0
        for t in range(window, len(x)):
            charge = 0.0
            if t in starts:
                target = np.asarray(rule(x[t - window:t]), float)
                traded = (float(np.abs(target).sum()) if weights is None
                          else float(np.abs(target - weights).sum()))
                charge = traded * cost_bps / 10000
                costs += charge
                turnover.append(traded / 2)
                schedule.append({"date": data.index[t].isoformat(),
                                 "weights": dict(zip(data.columns, target.round(10).tolist()))})
                weights = target
            day = float(weights @ x[t])
            daily.append((1 - charge) * (1 + day) - 1)
            weights = weights * (1 + x[t]) / (1 + day)
        out[name] = {**performance(np.array(daily)), "rebalances": len(starts),
                     "mean_one_way_turnover": float(np.mean(turnover)),
                     "total_cost_fraction": costs, "schedule": schedule}
    bench = benchmark.reindex(data.index).to_numpy(float)[window:]
    if np.isnan(bench).any():
        raise ValueError("benchmark has missing returns inside the evaluation period")
    out["benchmark"] = {**performance(bench), "rebalances": 0, "mean_one_way_turnover": 0.0,
                        "total_cost_fraction": 0.0, "schedule": []}
    return {"start": data.index[window].isoformat(), "end": data.index[-1].isoformat(),
            "window": window, "rebalance_days": rebalance_days, "cost_bps": cost_bps,
            "strategies": out}
