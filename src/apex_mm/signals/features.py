"""Point-in-time features for insider cluster events (W1 layers L0/L1).

Every feature of an event is computed from information available strictly
before its decision moment, the SEC acceptance time `m` of the completing
filing:

* purchases: only those accepted at or before `m` (the event's own members);
* insider track record: an earlier purchase counts only once its outcome is
  realized, i.e. the adjusted open `track_horizon` trading days after its entry
  is strictly before `m`. Each insider's mean abnormal return and win rate are
  shrunk toward the population values realized before `m` with strength
  `shrinkage` (pseudo-trades), so one lucky trade cannot make an insider
  look skilled;
* prices, market cap and liquidity: bars dated strictly before the New York
  acceptance date of `m`.

The same code runs on the insider store and on SYNTHETIC insider worlds; both
supply neutral purchase records (`id, issuer_cik, ticker, owner_id, roles,
accepted_at, trade_date, shares, price, value, prior_holdings, status`).
"""

import bisect
import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal

import numpy as np

from apex_mm.data.providers.bars import BarProvider
from apex_mm.data.reference import SecurityMaster
from apex_mm.signals.backtest import Panel, utc
from apex_mm.signals.form4_parser import EASTERN
from apex_mm.signals.scoring import role_weight, score_cluster

DEFAULT_FEATURES = {
    "track_horizon": 63,        # trading days to realize an earlier purchase's outcome
    "shrinkage": 5.0,           # pseudo-trades of population prior in track record
    "formula": {                # documented-formula L0 variant
        "half_life_days": 90.0,
        "size_cap": 5.0,
        "transaction_weights": {"P": 1.0},
    },
    "relative_cap": 2.0,        # shares bought / prior holdings cap for size_vs_holdings
    "price_window": 252,
    "trailing": 63,
    "adv_days": 20,
}
FEATURES = ("l0_cluster", "l0_formula", "track_mean", "track_max", "track_win", "track_trades",
            "size_vs_holdings", "dist_high", "dist_low", "ret_trailing", "vol_trailing",
            "seniority", "opportunistic_share", "breadth", "span_days", "log_cap", "log_adv")


def merged(config: dict | None) -> dict:
    out = {**DEFAULT_FEATURES, **(config or {})}
    out["formula"] = {**DEFAULT_FEATURES["formula"], **(config or {}).get("formula", {})}
    return out


class TrackRecord:
    """Realized outcomes of every purchase, queryable as of any moment."""

    def __init__(self, purchases: list[dict], panel: Panel, horizon: int):
        self.by_owner: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        realized = []
        for p in purchases:
            outcome = self.outcome(p, panel, horizon)
            if outcome is not None:
                realized.append(outcome)
                self.by_owner[p["owner_id"]].append(outcome)
        realized.sort()
        for series in self.by_owner.values():
            series.sort()
        self.times = [t for t, _ in realized]
        values = np.array([r for _, r in realized], float)
        self.sums = np.concatenate([[0.0], np.cumsum(values)])
        self.wins = np.concatenate([[0.0], np.cumsum(values > 0)])

    @staticmethod
    def outcome(purchase: dict, panel: Panel, horizon: int) -> tuple[datetime, float] | None:
        values = panel.adj_open(purchase["ticker"])
        if values is None:
            return None
        entry = panel.first_open_after(utc(purchase["accepted_at"]))
        exit_ = entry + horizon
        if exit_ >= len(panel) or not (math.isfinite(values[entry]) and
                                       math.isfinite(values[exit_])):
            return None
        abnormal = (values[exit_] / values[entry] - 1) - (panel.bench[exit_] / panel.bench[entry]
                                                          - 1)
        return panel.opens[exit_], float(abnormal)

    def population(self, moment: datetime) -> tuple[int, float, float]:
        k = bisect.bisect_left(self.times, moment)
        if k == 0:
            return 0, 0.0, 0.5
        return k, float(self.sums[k] / k), float(self.wins[k] / k)

    def owner(self, owner_id: str, moment: datetime) -> list[float]:
        series = self.by_owner.get(owner_id, [])
        k = bisect.bisect_left(series, (moment, -math.inf))
        return [r for _, r in series[:k]]


class PriceContext:
    def __init__(self, bars: BarProvider):
        self.bars = bars
        self._cache: dict[str, tuple[list[date], np.ndarray, np.ndarray] | None] = {}

    def series(self, ticker: str):
        if ticker not in self._cache:
            frame = self.bars.bars(ticker)
            self._cache[ticker] = None if frame is None else (
                list(frame.index), frame["adj_close"].to_numpy(float),
                (frame["close"] * frame["volume"]).to_numpy(float))
        return self._cache[ticker]

    def before(self, ticker: str, day: date, config: dict) -> dict:
        out = {"dist_high": None, "dist_low": None, "ret_trailing": None,
               "vol_trailing": None, "log_adv": None}
        series = self.series(ticker)
        if series is None:
            return out
        dates, closes, dollars = series
        end = bisect.bisect_left(dates, day)  # bars strictly before `day`
        if end < 2:
            return out
        window = closes[max(0, end - config["price_window"]):end]
        window = window[np.isfinite(window)]
        if len(window) >= 2:
            last = window[-1]
            out["dist_high"] = float(last / window.max() - 1)
            out["dist_low"] = float(last / window.min() - 1)
        trailing = closes[max(0, end - config["trailing"] - 1):end]
        if len(trailing) > config["trailing"] // 2 and np.all(trailing > 0):
            out["ret_trailing"] = float(trailing[-1] / trailing[0] - 1)
            out["vol_trailing"] = float(np.std(np.diff(np.log(trailing)), ddof=1))
        adv = dollars[max(0, end - config["adv_days"]):end]
        if len(adv) and np.nanmean(adv) > 0:
            out["log_adv"] = float(math.log(np.nanmean(adv)))
        return out


def _days(a: datetime, b: datetime) -> float:
    return (a - b).total_seconds() / 86400.0


def formula_score(members: list[dict], history: dict[str, list[dict]], moment: datetime,
                  role_weights: dict, config: dict) -> float:
    """sum of role weight x transaction weight x size vs own average x recency decay."""
    f = config["formula"]
    total = 0.0
    for p in members:
        earlier = [q["value"] for q in history.get(p["owner_id"], [])
                   if q["accepted_at"] < p["accepted_at"]]
        ratio = min(p["value"] / np.mean(earlier), f["size_cap"]) if earlier else 1.0
        decay = 0.5 ** (_days(moment, utc(p["accepted_at"])) / f["half_life_days"])
        weight = float(f["transaction_weights"].get(p.get("code", "P"), 0.0))
        total += role_weight(p["roles"], role_weights) * weight * ratio * decay
    return float(total)


def build_features(events: list[dict], purchases: list[dict], bars: BarProvider,
                   benchmark: str, master: SecurityMaster, signals_settings: dict,
                   config: dict | None = None) -> dict[str, dict]:
    """Features for every event, keyed by event_id. Events need `members` (purchase ids)."""
    config = merged(config)
    scoring = signals_settings["scoring"]
    role_weights = scoring["role_weights"]
    panel = Panel(bars, benchmark)
    track = TrackRecord(purchases, panel, int(config["track_horizon"]))
    prices = PriceContext(bars)
    by_id = {p["id"]: p for p in purchases}
    history: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(purchases, key=lambda q: q["accepted_at"]):
        history[p["owner_id"]].append(p)
    k = float(config["shrinkage"])
    out = {}
    for event in events:
        moment = utc(event["accepted_at"])
        day = moment.astimezone(EASTERN).date()
        members = [by_id[i] for i in event["members"] if i in by_id]
        members = [p for p in members if p["accepted_at"] <= event["accepted_at"]]
        owners: dict[str, list[dict]] = defaultdict(list)
        for p in members:
            owners[p["owner_id"]].append(p)
        _, pop_mean, pop_win = track.population(moment)
        shrunk, wins, trades = [], [], 0
        for owner in owners:
            past = track.owner(owner, moment)
            n = len(past)
            trades += n
            mean = float(np.mean(past)) if past else 0.0
            win = float(np.mean(np.array(past) > 0)) if past else 0.0
            shrunk.append((n * mean + k * pop_mean) / (n + k) if n + k else pop_mean)
            wins.append((n * win + k * pop_win) / (n + k) if n + k else pop_win)
        relative = []
        for rows in owners.values():
            prior = rows[0].get("prior_holdings")
            if prior is not None:
                bought = sum(r["shares"] for r in rows)
                ratio = config["relative_cap"] if prior <= 0 else bought / prior
                relative.append(math.log1p(min(ratio, config["relative_cap"])))
        times = [utc(p["accepted_at"]) for p in members]
        cap = master.market_cap(event["ticker"], day - timedelta(days=1), bars)
        member_info = [{"roles": rows[0]["roles"],
                        "relative_size": None if rows[0].get("prior_holdings") is None
                        else Decimal(str(min(sum(r["shares"] for r in rows) /
                                             rows[0]["prior_holdings"],
                                             float(scoring["relative_cap"]))
                                         if rows[0]["prior_holdings"] > 0
                                         else scoring["relative_cap"])),
                        "classification": {"status": rows[0].get("status", "unclassified")}}
                       for rows in owners.values()]
        total = sum((Decimal(str(p["value"])) for p in members), Decimal(0))
        l0 = event.get("score")
        if l0 is None and member_info:
            l0 = score_cluster(member_info, total, scoring, None)["total"]
        features = {
            "l0_cluster": None if l0 is None else float(l0),
            "l0_formula": formula_score(members, history, moment, role_weights, config),
            "track_mean": float(np.mean(shrunk)) if shrunk else None,
            "track_max": float(np.max(shrunk)) if shrunk else None,
            "track_win": float(np.mean(wins)) if wins else None,
            "track_trades": float(trades),
            "size_vs_holdings": float(np.mean(relative)) if relative else None,
            "seniority": float(sum(role_weight(rows[0]["roles"], role_weights)
                                   for rows in owners.values())),
            "opportunistic_share": (sum(rows[0].get("status") == "opportunistic"
                                        for rows in owners.values()) / len(owners)
                                    if owners else None),
            "breadth": float(len(owners)),
            "span_days": _days(max(times), min(times)) if times else None,
            "log_cap": math.log(cap) if cap else None,
            **prices.before(event["ticker"], day, config),
        }
        out[event["event_id"]] = features
    return out
