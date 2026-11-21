import numpy as np
import pandas as pd
from scipy import stats

from apex_mm.environments.market_making_env import MarketMakingEnv


def summarize(env: MarketMakingEnv) -> dict:
    h = pd.DataFrame(env.history)
    equity = float(h.equity.iloc[-1])
    total = sum(abs(f["signed"]) for f in env.fills)
    effective, realized, matched_eff = [], [], []
    sizes, matched_sizes = [], []
    position = last = area = 0
    for f in env.fills:
        area += abs(position) * (f["ms"] - last) / 1000
        position += f["signed"]
        last = f["ms"]
        if not f["passive"]:
            continue
        sign = np.sign(f["signed"])
        edge = 2 * sign * (f["mid"] - f["price"])
        sizes.append(abs(f["signed"]))
        effective.append(edge)
        # First published decision mark at least one second after fill.
        index = (f["ms"] + 999) // 1000 + 1
        if index < len(env.mids):
            realized.append(2 * sign * (env.mids[index] - f["price"]))
            matched_eff.append(edge)
            matched_sizes.append(sizes[-1])
    avg_abs = area / env.steps
    rs = np.average(realized, weights=matched_sizes) if realized else np.nan
    return {
        "pnl": equity,
        "realized": h.realized.iloc[-1],
        "unrealized": h.unrealized.iloc[-1],
        "fees": env.account.fees,
        "gross": equity + env.account.fees,
        "max_drawdown": env.max_dd,
        "max_inventory": env.peak_inventory,
        "avg_abs_inventory": avg_abs,
        "inventory_variance": h.exposure.var(ddof=0),
        "fills": len(env.fills),
        "fill_rate": env.passive_units / max(1, env.quoted_units),
        "quoted_spread": pd.to_numeric(h.quoted_spread).mean(),
        "effective_spread": np.average(effective, weights=sizes) if sizes else np.nan,
        "realized_spread": rs,
        "adverse_selection": (np.average(matched_eff, weights=matched_sizes) - rs) / 2
        if realized
        else np.nan,
        "turnover": total / avg_abs if avg_abs else np.nan,
        "holding_seconds": area / (total / 2) if total else np.nan,
        "cancel_rate": env.cancels / max(1, env.submitted),
        "profit_per_fill": equity / len(env.fills) if env.fills else np.nan,
        "rejects": env.rejects,
        "breaker": int(env.halted),
        "steps": env.t,
        "reward": h.reward.sum(),
    }


def distribution(values) -> dict:
    x = np.asarray(values, float)
    mean = x.mean()
    sd = x.std(ddof=1) if len(x) > 1 else np.nan
    tail = np.quantile(x, 0.05)
    downside = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    return {
        "mean": mean,
        "sd": sd,
        "sharpe": mean / sd if sd > 0 else np.nan,
        "sortino": mean / downside if downside > 0 else np.nan,
        "var95": -tail,
        "cvar95": -x[x <= tail].mean(),
    }


def paired(left: pd.Series, right: pd.Series) -> dict:
    pair = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
    d = pair.left - pair.right
    if len(d) < 2:
        raise ValueError("need at least two paired seeds")
    margin = stats.t.ppf(0.975, len(d) - 1) * d.std() / np.sqrt(len(d))
    return {
        "n": len(d),
        "delta": d.mean(),
        "lo": d.mean() - margin,
        "hi": d.mean() + margin,
        "sd": d.std(),
        "under": (d < 0).mean(),
        "relative": d.mean() / abs(pair.right.mean()) if abs(pair.right.mean()) > 1e-10 else np.nan,
    }
