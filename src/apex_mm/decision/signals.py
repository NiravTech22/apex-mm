"""The two registered daily signals, computed from data known at each close.

* insider-cluster: a qualifying cluster (docs/SIGNALS.md) whose SEC acceptance time falls
  after the previous close and strictly before this one.
* momentum-12-1: on every 21st trading day, the strongest stocks by return from 252 to 21
  trading days ago.

A score row is a decision after that day's close; the earliest trade is the next open.
`check_causal` recomputes rows on data cut at the decision time, so any signal that uses a
later price or filing raises instead of producing a result.
"""

import bisect
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np

from apex_mm.data.providers.bars import BarProvider
from apex_mm.signals.form4_parser import EASTERN

LONG, SHORT, REBALANCE, VOLUME_DAYS = 252, 21, 21, 21


class LookAheadError(ValueError):
    pass


def close_time(day: date) -> datetime:
    return datetime.combine(day, time(16, 0), EASTERN).astimezone(UTC)


@dataclass
class Panel:
    """Daily arrays (days x symbols) on the benchmark's calendar; NaN where no bar exists."""

    calendar: list[date]
    symbols: list[str]
    adj_open: np.ndarray
    adj_close: np.ndarray
    raw_open: np.ndarray
    dollar_volume: np.ndarray
    bench_open: np.ndarray
    events: list[dict] = field(default_factory=list)
    closes: list[datetime] = field(default_factory=list)

    @classmethod
    def build(cls, bars: BarProvider, symbols: list[str], benchmark: str, events=()) -> "Panel":
        frame = bars.bars(benchmark)
        if frame is None or len(frame) < 2:
            raise ValueError(f"no daily bars for benchmark {benchmark}")
        calendar = list(frame.index)
        symbols = sorted({s.upper() for s in symbols} - {benchmark.upper()})
        shape = (len(calendar), len(symbols))
        data = {k: np.full(shape, np.nan) for k in ("adj_open", "adj_close", "open", "dollar")}
        for j, symbol in enumerate(symbols):
            own = bars.bars(symbol)
            if own is None:
                continue
            own = own.reindex(calendar)
            for name in ("adj_open", "adj_close", "open"):
                data[name][:, j] = own[name].to_numpy(float)
            data["dollar"][:, j] = (own["close"] * own["volume"]).to_numpy(float)
        return cls(calendar, symbols, data["adj_open"], data["adj_close"], data["open"],
                   data["dollar"], frame["adj_open"].to_numpy(float),
                   sorted(events, key=lambda e: e["accepted_at"]),
                   [close_time(d) for d in calendar])

    def cut(self, last: int) -> "Panel":
        """Only what was known at the close of day `last`."""
        moment = self.closes[last]
        end = last + 1
        return Panel(self.calendar[:end], self.symbols, self.adj_open[:end], self.adj_close[:end],
                     self.raw_open[:end], self.dollar_volume[:end], self.bench_open[:end],
                     [e for e in self.events if accepted(e) < moment], self.closes[:end])


def accepted(event: dict) -> datetime:
    return datetime.fromisoformat(event["accepted_at"])


def _liquid(panel: Panel, minimum: float) -> np.ndarray:
    """Mean dollar volume of the last 21 days, needing every one of those bars."""
    volume = panel.dollar_volume
    out = np.zeros(volume.shape, bool)
    if len(volume) >= VOLUME_DAYS:
        windows = np.lib.stride_tricks.sliding_window_view(volume, VOLUME_DAYS, axis=0)
        with np.errstate(invalid="ignore"):
            out[VOLUME_DAYS - 1:] = windows.mean(axis=-1) >= minimum
    return out


def insider_cluster(panel: Panel, params: dict) -> np.ndarray:
    scores = np.full(panel.adj_open.shape, np.nan)
    column = {s: j for j, s in enumerate(panel.symbols)}
    for event in panel.events:
        j = column.get(event["ticker"].upper())
        row = bisect.bisect_right(panel.closes, accepted(event))  # first close after acceptance
        if j is None or row >= len(panel.closes) or event["insiders"] < params["min_insiders"] \
                or (params["ceo_cfo"] and not event.get("ceo_cfo")):
            continue
        if row == 0 and accepted(event).date() < panel.calendar[0]:
            continue
        scores[row, j] = np.nanmax([scores[row, j], float(event["insiders"])])
    return scores


def momentum(panel: Panel, params: dict) -> np.ndarray:
    close = panel.adj_close
    scores = np.full(close.shape, np.nan)
    liquid = _liquid(panel, params["min_dollar_volume"])
    for t in range(LONG, len(close), REBALANCE):
        past = close[t - SHORT] / close[t - LONG] - 1
        usable = np.isfinite(past) & np.isfinite(close[t]) & liquid[t]
        order = np.flatnonzero(usable)
        order = order[np.argsort(-past[order], kind="stable")][:params["names"]]
        scores[t, order] = past[order]
    return scores


SIGNALS: dict[str, Callable[[Panel, dict], np.ndarray]] = {
    "insider-cluster": insider_cluster, "momentum-12-1": momentum}
GRIDS = {
    "insider-cluster": [{"min_insiders": n, "ceo_cfo": c} for n in (3, 4) for c in (False, True)],
    "momentum-12-1": [{"names": n, "min_dollar_volume": v} for n in (10, 20) for v in (1e6, 1e7)],
}


def check_causal(function, panel: Panel, params: dict, scores: np.ndarray, rows: int = 24) -> int:
    """Compare score rows with the same rows computed on data cut at their decision time."""
    active = np.flatnonzero(np.isfinite(scores).any(axis=1))
    spread = np.linspace(0, len(scores) - 1, rows).astype(int)
    if len(active):
        spread = np.concatenate([spread, active[np.linspace(0, len(active) - 1, rows).astype(int)]])
    for t in sorted(set(spread.tolist())):
        known = function(panel.cut(t), params)[-1]
        if not np.array_equal(known, scores[t], equal_nan=True):
            raise LookAheadError(f"signal at {panel.calendar[t]} changes when data after that "
                                 "close is removed: it uses future information")
    return len(set(spread.tolist()))


def mark_active(evidence: list[dict], symbol: str, as_of: datetime, bars_dir: Path,
                evidence_db: Path | None) -> list[dict]:
    """Flag which validated signals fired for `symbol` at the last close before `as_of`.

    The panel is rebuilt from the same inputs and frozen parameters as the holdout run. An
    old signal does not count: its measured drift starts at the open after it fired.
    """
    from apex_mm.core import registry
    from apex_mm.decision.backtest import inputs

    out = []
    for entry in evidence:
        active = False
        if entry["status"] == "validated":
            run = registry.load_run(evidence_db, entry["holdout_run_id"])
            source = {**run["config"]["source"], "bars": str(bars_dir),
                      "end": as_of.astimezone(EASTERN).date().isoformat()}
            panel, _ = inputs(Path(evidence_db), entry["signal"], source)
            last = bisect.bisect_left(panel.closes, as_of) - 1
            fresh = last >= 0 and (as_of - panel.closes[last]).days < 5
            if fresh and symbol.upper() in panel.symbols:
                row = SIGNALS[entry["signal"]](panel.cut(last), run["config"]["frozen"])[-1]
                active = math.isfinite(row[panel.symbols.index(symbol.upper())])
        out.append({**entry, "active": active})
    return out
