"""SYNTHETIC price worlds with known answers for the signal backtest. Not market data.

Every open-to-open log return is market + sector + idiosyncratic noise, each
with mean -sigma^2/2 so its exponential has expectation one; securities have
beta one to the market and the benchmark is the market itself. Hence, without a
planted effect, the expected benchmark-adjusted gross return of any window is
exactly zero, and with a planted log drift `effect` spread over `effect_days`
opens after the first open following acceptance it is exactly
`exp(effect * min(h, effect_days) / effect_days) - 1` for horizon h at delay 0.

`trade_lag_days` puts the trade date that many trading days before the
acceptance day and `pre_filing_move` adds a log move between them: the
look-ahead trap. Dating by trade date captures that move; dating by
acceptance must not.
"""

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd

from apex_mm.data.reference import SecurityMaster
from apex_mm.signals.form4_parser import EASTERN

BENCHMARK = "SYNBENCH"


class FrameBars:
    """In-memory `BarProvider`."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.frames = {k.upper(): v for k, v in frames.items()}

    def bars(self, symbol: str) -> pd.DataFrame | None:
        return self.frames.get(symbol.upper())


@dataclass
class World:
    bars: FrameBars
    master: SecurityMaster
    events: list[dict]
    activity: dict[str, list[str]]
    calendar: list[date]
    benchmark: str = BENCHMARK
    params: dict = field(default_factory=dict)

    def expected_abnormal(self, horizon: int) -> float:
        p = self.params
        if not p["effect"]:
            return 0.0
        return math.exp(p["effect"] * min(horizon, p["effect_days"]) / p["effect_days"]) - 1


def _weekdays(start: date, count: int) -> list[date]:
    days, day = [], start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def _frame(symbol: str, calendar: list[date], log_opens: np.ndarray, base: float,
           volume: float) -> pd.DataFrame:
    opens = base * np.exp(log_opens)
    closes = np.append(opens[1:], opens[-1])  # synthetic: no overnight gap
    return pd.DataFrame({"symbol": symbol, "open": opens, "close": closes, "adj_open": opens,
                         "adj_close": closes, "volume": volume},
                        index=pd.Index(calendar, name="date"))


def make_world(seed: int, *, tickers: int = 240, days: int = 2520, events: int = 400,
               start: date = date(2012, 1, 2), effect: float = 0.0, effect_days: int = 21,
               trade_lag_days: int = 0, pre_filing_move: float = 0.0, sectors: int = 8,
               sigma_market: float = 0.01, sigma_sector: float = 0.006,
               sigma_idio: float = 0.02, cooldown: int = 140, extra_buys: int = 150,
               mid_share: float = 0.6) -> World:
    rng = np.random.default_rng(seed)
    calendar = _weekdays(start, days)
    n_steps = days - 1

    def shocks(sigma, shape):
        return rng.normal(-sigma**2 / 2, sigma, size=shape)

    market = shocks(sigma_market, n_steps)
    sector_moves = shocks(sigma_sector, (sectors, n_steps))
    names = [f"SYN{i:03d}" for i in range(tickers)]
    sector_of = rng.integers(0, sectors, size=tickers)
    idio = shocks(sigma_idio, (tickers, n_steps))
    steps = market[None, :] + sector_moves[sector_of] + idio  # open-to-open log returns

    # Market caps: a mid-cap majority (2-10B) and the rest small or large.
    mid = rng.random(tickers) < mid_share
    log_cap = np.where(mid, rng.uniform(math.log(2.2e9), math.log(9e9), tickers),
                       np.where(rng.random(tickers) < 0.5,
                                rng.uniform(math.log(4e8), math.log(1.8e9), tickers),
                                rng.uniform(math.log(1.2e10), math.log(4e10), tickers)))
    base_price = np.exp(rng.uniform(math.log(10), math.log(120), tickers))

    # Events: per-ticker spacing of at least `cooldown` trading days.
    margin = max(140, trade_lag_days + 5)
    taken: dict[int, list[int]] = {}
    chosen = []
    attempts = 0
    while len(chosen) < events and attempts < events * 50:
        attempts += 1
        j = int(rng.integers(0, tickers))
        day = int(rng.integers(trade_lag_days + 5, days - margin))
        if any(abs(day - other) < cooldown for other in taken.get(j, [])):
            continue
        taken.setdefault(j, []).append(day)
        chosen.append((j, day))
    chosen.sort(key=lambda item: (item[1], item[0]))

    event_rows = []
    for number, (j, day) in enumerate(chosen):
        minutes = int(rng.integers(6 * 60, 21 * 60))  # 06:00-21:00 New York
        local = datetime.combine(calendar[day], time(minutes // 60, minutes % 60), EASTERN)
        entry = day if local.time() < time(9, 30) else day + 1  # first open after acceptance
        if effect and entry < n_steps:
            stop = min(entry + effect_days, n_steps)
            steps[j, entry:stop] += effect / effect_days
        trade_day = day - trade_lag_days
        if pre_filing_move and trade_lag_days:
            # Move from the open after the trade date to the open of the acceptance day.
            steps[j, trade_day + 1:day] += pre_filing_move / max(1, day - trade_day - 1)
        event_rows.append({
            "event_id": f"synthetic-{seed}-{number:05d}",
            "ticker": names[j],
            "issuer_cik": f"{9800000000 + j:010d}",
            "accepted_at": local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "trade_date": calendar[trade_day].isoformat(),
            "insiders": int(rng.integers(3, 8)),
            "ceo_cfo": bool(rng.random() < 0.6),
            "opportunistic_only": bool(rng.random() < 0.5),
            "score": None,
            "synthetic": True,
        })

    frames = {BENCHMARK: _frame(BENCHMARK, calendar, np.concatenate([[0], np.cumsum(market)]),
                                100.0, 1e7)}
    master = SecurityMaster()
    for j, name in enumerate(names):
        log_open = np.concatenate([[0], np.cumsum(steps[j])])
        frames[name] = _frame(name, calendar, log_open, float(base_price[j]), 1e6)
        master.static[name] = {"sector": f"S{int(sector_of[j])}", "exchange": "SYNX"}
        master.add_shares(name, calendar[0], float(math.exp(log_cap[j]) / base_price[j]))

    activity: dict[str, list[str]] = {}
    for event in event_rows:
        activity.setdefault(event["ticker"], []).append(event["accepted_at"])
    for _ in range(extra_buys):  # lone purchases that never formed a cluster
        j = int(rng.integers(0, tickers))
        day = int(rng.integers(0, days))
        moment = datetime.combine(calendar[day], time(18, 0), EASTERN).astimezone(UTC)
        activity.setdefault(names[j], []).append(moment.strftime("%Y-%m-%dT%H:%M:%SZ"))

    params = {"seed": seed, "tickers": tickers, "days": days, "events": events,
              "start": start.isoformat(), "effect": effect, "effect_days": effect_days,
              "trade_lag_days": trade_lag_days, "pre_filing_move": pre_filing_move,
              "sectors": sectors, "sigma_market": sigma_market, "sigma_sector": sigma_sector,
              "sigma_idio": sigma_idio, "cooldown": cooldown, "extra_buys": extra_buys,
              "mid_share": mid_share}
    return World(FrameBars(frames), master, event_rows, activity, calendar, BENCHMARK, params)
