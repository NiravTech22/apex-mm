"""Fit market-making inputs to recorded data: volatility, fill intensity, flow, fair value.

Fits use only the training windows; every diagnostic is on later, untouched windows.
"""

import math

import numpy as np

from apex_mm.decision import kalman
from apex_mm.market.tape import ASK, BID, CHECK, DROP_ASK, DROP_BID, TRADE_BUY, TRADE_SELL, Window
from apex_mm.simulator import hawkes


def split_windows(windows: list[Window], train_share: float = 0.6) -> tuple[list, list]:
    cut = round(len(windows) * train_share)
    if cut < 2 or len(windows) - cut < 2:
        raise ValueError(f"only {len(windows)} gap-free windows; need at least two on each side")
    return windows[:cut], windows[cut:]


def observe(window: Window) -> dict:
    """One-second mid and microprice plus market orders with the depth each one reached."""
    bids, asks = dict(window.bids), dict(window.asks)
    bid, ask = max(bids), min(asks)
    mids, micros, spreads, sweeps = [], [], [], []
    second = window.start_ns
    for kind, now, price, qty in zip(window.kinds, window.times, window.prices, window.sizes,
                                     strict=True):
        if now >= window.end_ns:
            break
        while second <= now:
            mids.append((bid + ask) / 2)
            micros.append(float(kalman.microprice(bid, ask, bids[bid], asks[ask])))
            spreads.append(ask - bid)
            second += 10**9
        if kind in (BID, DROP_BID):
            bids.pop(price, None) if not qty else bids.__setitem__(price, qty)
        elif kind in (ASK, DROP_ASK):
            asks.pop(price, None) if not qty else asks.__setitem__(price, qty)
        elif kind == CHECK:
            bid, ask = max(bids), min(asks)
        elif kind in (TRADE_BUY, TRADE_SELL):
            side = 1 if kind == TRADE_BUY else -1
            depth = max(side * (price - (bid + ask) / 2), 0.0)
            # Prints within 1 ms on one side are one market order walking the book.
            if sweeps and sweeps[-1][1] == side and now - sweeps[-1][0] < 10**6:
                sweeps[-1][2] = max(sweeps[-1][2], depth)
            else:
                sweeps.append([now, side, depth])
    return {"mids": np.array(mids), "micros": np.array(micros), "spreads": np.array(spreads),
            "sweeps": sweeps, "seconds": (window.end_ns - window.start_ns) / 1e9}


def fit_intensity(depths: np.ndarray, seconds: float) -> dict:
    """Arrivals per side per second that reach distance d from mid (max likelihood).

    Most orders stop at the touch, so one exponential cannot describe them all: `touch` is the
    rate at distances up to d0, and A exp(-k d) is fitted to the orders that go beyond d0.
    """
    d0 = float(np.quantile(depths, 0.05)) if len(depths) else 0.0
    beyond = depths[depths > d0]
    if len(beyond) < 30:
        raise ValueError("need at least 30 market orders beyond the touch to fit fill intensity")
    start = float(beyond.min())
    excess = float(np.mean(beyond - start))
    if excess <= 0:
        raise ValueError("all deeper orders stopped at one price; k is not identified")
    k = 1 / excess
    return {"A": len(beyond) / seconds / 2 * math.exp(k * start), "k": k, "d0": d0,
            "touch": float((depths >= d0).sum()) / seconds / 2,
            "beyond_share": len(beyond) / len(depths), "orders": len(depths)}


def arrival_rate(fit: dict, distance: float) -> float:
    if distance <= fit["d0"]:
        return fit["touch"]
    return min(fit["touch"], fit["A"] * math.exp(-fit["k"] * distance))


FILL_MODELS = ("arrival", "touch", "either")


def fill_probability(model: str, fit: dict, volatility: float, distance: float,
                     seconds: float) -> float:
    """P(a quote `distance` from mid fills within `seconds`), ignoring the queue ahead.

    `arrival`: an order reaches the quote while mid stands still. `touch`: mid itself moves
    to the quote (driftless Brownian motion). `either`: one or the other, as if independent.
    """
    arrival = 1 - math.exp(-arrival_rate(fit, distance) * seconds)
    touch = math.erfc(max(distance, 0.0) / (volatility * math.sqrt(2 * seconds)))
    return {"arrival": arrival, "touch": touch,
            "either": 1 - (1 - arrival) * (1 - touch)}[model]


def intensity_check(fit: dict, depths: np.ndarray, seconds: float) -> list[dict]:
    rows = []
    for d in sorted({float(np.quantile(depths, q)) for q in (0.1, 0.5, 0.75, 0.9, 0.97, 0.995)}):
        rows.append({"distance": d, "observed_per_side_per_second":
                     float((depths >= d).sum() / seconds / 2), "fitted": arrival_rate(fit, d)})
    return rows


def calibrate(meta: dict, train: list[Window], test: list[Window]) -> dict:
    a, b = [observe(w) for w in train], [observe(w) for w in test]

    def pool(parts, name):
        return np.concatenate([p[name] for p in parts])

    def moves(parts):
        return np.concatenate([np.diff(p["mids"]) for p in parts])

    depths = [np.array([s[2] for p in parts for s in p["sweeps"]]) for parts in (a, b)]
    seconds = [sum(p["seconds"] for p in parts) for parts in (a, b)]
    intensity = fit_intensity(depths[0], seconds[0])

    def arrivals(parts, windows):
        """Event times with windows laid end to end (gaps between windows removed)."""
        out, offset = [], 0.0
        for part, window in zip(parts, windows, strict=True):
            out += [offset + (s[0] - window.start_ns) / 1e9 for s in part["sweeps"]]
            offset += part["seconds"]
        return out

    times = np.array(arrivals(a + b, train + test))
    flow = hawkes.choose_flow(times, sum(seconds), seconds[0] / sum(seconds))
    # Fair value: one-second log microprice of the training windows, joined with real gaps.
    y, dt, ended = [], [], 0
    for part, window in list(zip(a, train, strict=True))[-12:]:
        for i, value in enumerate(part["micros"]):
            y.append(math.log(value))
            dt.append(1.0 if i else 0.0 if not dt else
                      max(1.0, (window.start_ns - ended) / 1e9))
        ended = window.start_ns + (len(part["micros"]) - 1) * 10**9
    fair = kalman.fit(np.array(y), np.array(dt))
    level = float(np.mean(pool(a, "mids")))
    fair["observation_noise_bps"] = 1e4 * math.sqrt(fair["R"])
    fair["one_second_volatility_bps"] = 1e4 * fair["sigma"]
    steady = kalman.steady_state_gain(fair["sigma"] ** 2, fair["R"])
    fair["steady_state_gain_1s"] = steady
    return {
        "synthetic": meta["synthetic"], "pair": meta["pair"],
        "unit": f"1 price unit = 1e-{meta['price_decimals']} quote currency",
        "train_seconds": seconds[0], "test_seconds": seconds[1], "mean_price": level,
        "volatility_per_sqrt_second": {"train": float(np.sqrt(np.mean(moves(a) ** 2))),
                                       "test": float(np.sqrt(np.mean(moves(b) ** 2)))},
        "median_spread": {"train": float(np.median(pool(a, "spreads"))),
                          "test": float(np.median(pool(b, "spreads")))},
        "intensity": intensity,
        "intensity_test": intensity_check(intensity, depths[1], seconds[1]),
        "flow": flow, "fair_value": fair}
