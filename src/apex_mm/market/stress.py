"""Stress simulation of the frozen quoting strategies. SYNTHETIC books, not market data.

Books are generated from a calibration run: one-second volatility, median spread, market
order rate, the share of orders that stop at the touch and the reach of the others (k). Each scenario changes one thing, and
`combined` applies all of them. Results show direction and rough size; they are not evidence that
a strategy earns money.
"""

import math

import numpy as np

from apex_mm.core import registry
from apex_mm.market.study import _map, _paired, _recorded, _replay_job, _table, load_result, sha
from apex_mm.market.tape import ASK, BID, CHECK, TRADE_BUY, TRADE_SELL, Window
from apex_mm.simulator import hawkes

KIND = "mm.stress"
LEVELS, REFRESH = 40, 0.25
SCENARIOS = {
    "base": {},
    "hawkes_flow": {"branching": 0.6},
    "jumps": {"jump_every": 100.0, "jump_sd": 20.0},
    "wide_spread": {"spread": 5.0},
    "doubled_costs": {"costs": 2.0},
    "added_latency": {"latency_ms": 2000.0},
}
SCENARIOS["combined"] = {k: v for s in list(SCENARIOS.values()) for k, v in s.items()}


def _arrivals(rng, rate: float, seconds: float, branching: float) -> list[float]:
    """Same mean rate either way, so clustering is the only difference."""
    if branching:
        beta = 1.0
        model = hawkes.Hawkes(rate * (1 - branching), branching * beta, beta)
        return [float(t) for t in hawkes.simulate(model, seconds, rng)]
    return sorted(rng.uniform(0, seconds, rng.poisson(rate * seconds)).tolist())


def make_window(index: int, seed: int, seconds: float, fit: dict, scenario: dict) -> Window:
    rng = np.random.default_rng([seed, index])
    vol = fit["volatility_per_sqrt_second"]["train"]
    k, beyond = fit["intensity"]["k"], fit["intensity"]["beyond_share"]
    rate = fit["intensity"]["orders"] / fit["train_seconds"]
    half = max(1, round(fit["median_spread"]["train"] / 2 * scenario.get("spread", 1.0)))
    gap = max(1, round(0.25 / k))  # four levels per mean reach of an order
    center = fit["mean_price"]
    size = 20_000_000  # mean displayed size per level, in quantity units

    def book(mid):
        bid = math.floor(mid) - half
        sizes = rng.lognormal(math.log(size), 0.7, 2 * LEVELS).astype(int) + 1
        return ({bid - i * gap: int(sizes[i]) for i in range(LEVELS)},
                {bid + 2 * half + i * gap: int(sizes[LEVELS + i]) for i in range(LEVELS)})

    bids, asks = book(center)
    out = Window(index, 0, int(seconds * 1e9), dict(bids), dict(asks))

    def change(kind, levels, new, now):
        for price in [p for p in levels if p not in new]:
            out.add(kind, now, price, 0)
        for price, qty in new.items():
            if levels.get(price) != qty:
                out.add(kind, now, price, qty)

    flow = _arrivals(rng, rate, seconds, scenario.get("branching", 0.0))
    events = sorted([(t, 1) for t in flow]
                    + [(i * REFRESH, 0) for i in range(1, int(seconds / REFRESH) + 1)])
    for t, is_trade in events:
        now = int(t * 1e9)
        if not is_trade:
            center += rng.normal(0, vol * math.sqrt(REFRESH))
            if scenario.get("jump_every") and rng.random() < REFRESH / scenario["jump_every"]:
                center += rng.normal(0, scenario["jump_sd"] * vol)
            # Unmoved levels keep their size, so queues persist while the price is still.
            new_bids, new_asks = book(center)
            new_bids = {p: bids.get(p, q) for p, q in new_bids.items()}
            new_asks = {p: asks.get(p, q) for p, q in new_asks.items()}
            change(BID, bids, new_bids, now)
            change(ASK, asks, new_asks, now)
            bids, asks = new_bids, new_asks
        else:
            buy = rng.random() < 0.5
            levels = asks if buy else bids
            prices = sorted(levels, reverse=not buy)
            reach = rng.exponential(1 / k) if rng.random() < beyond else 0.0
            last = max(i for i, p in enumerate(prices) if abs(p - prices[0]) <= reach)
            for i, price in enumerate(prices[:last + 1]):
                # Levels before the last are cleared; the last is hit for a random part.
                qty = levels[price] if i < last else max(1, int(levels[price] * rng.random()))
                out.add(TRADE_BUY if buy else TRADE_SELL, now, price, qty)
                left = levels[price] - qty
                if left and len(levels) > 1:
                    levels[price] = left
                else:
                    levels.pop(price)
                out.add(ASK if buy else BID, now, price, left)
        out.add(CHECK, now, 0, 0)
    out.add(CHECK, out.end_ns + 1, 0, 0)
    return out


def _job(job):
    index, config, fit, name = job
    scenario = config["scenarios"][name]
    window = make_window(index, config["seed"], config["seconds"], fit, scenario)
    replay = dict(config["replay"])
    replay["latency_ms"] = scenario.get("latency_ms", replay["latency_ms"])
    for fee in ("maker_bps", "taker_bps"):
        replay[fee] *= scenario.get("costs", 1.0)
    specs = [(n, n, p) for n, p in config["frozen"].items()]
    return [{**row, "scenario": name} for row in _replay_job((window, specs, config["k"],
                                                              [replay]))]


def _compute(config: dict) -> dict:
    jobs = [(i, config, config["fit"], name) for name in config["scenarios"]
            for i in range(config["windows"])]
    rows = [row for part in _map(_job, jobs, config["workers"]) for row in part]
    out = {}
    for name in config["scenarios"]:
        own = [r for r in rows if r["scenario"] == name]
        out[name] = {"table": _table(own, config["scale"], 0),
                     "paired": _paired(own, config["scale"], "skew", 0)}
    return {"synthetic": True, "scenarios": out, "windows": config["windows"],
            "seconds": config["seconds"], "unit": "quote currency (USD)"}


def run_stress(db, compare_run: str, windows: int = 24, seconds: float = 300.0, seed: int = 1,
               workers: int = 6) -> dict:
    run, _ = load_result(db, compare_run, "mm.compare")
    base = run["config"]
    _, fit = load_result(db, base["calibration_run"], "market.calibrate")
    keep = ("volatility_per_sqrt_second", "median_spread", "intensity", "train_seconds",
            "mean_price")
    config = {"compare_run": compare_run, "frozen": base["frozen"], "k": base["k"],
              "replay": {**base["replay"], "queue": "conservative"}, "scenarios": SCENARIOS,
              "fit": {k: fit[k] for k in keep}, "windows": windows, "seconds": seconds,
              "seed": seed, "workers": workers, "scale": 10**9}
    return _recorded(db, KIND, config, run["snapshots"], lambda: _compute(config))


@registry.reproducer(KIND)
def _reproduce(db, run: dict) -> dict:
    if sha(_compute(run["config"])) != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced stress run differs from the saved run")
    return {"metrics": run["metrics"]}
