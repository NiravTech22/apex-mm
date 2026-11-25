"""Event-study backtest of insider purchase clusters (research output only).

Timing. An event is dated by the SEC acceptance timestamp of the filing that
completed the cluster. Entry is at the adjusted open of the first trading day
whose 09:30 New York open is strictly after that timestamp, plus `delay`
trading days; if the security has no bar that day, the next bar within
`max_entry_gap_days` is used. Exit is the adjusted open `horizon` trading days
after entry (next available bar within the same gap). Returns are open to
open, net of a round-trip `cost_bps` charged to every event.

References (each reported number names one):
  benchmark   event return minus the benchmark's return over the same dates.
  placebo     event return minus the mean return of seeded, sector- and
              size-matched peers with no qualifying purchase in the cluster
              window before the event, over the same dates.
  permutation the benchmark-adjusted mean compared with the same securities
              at uniformly random entry dates inside the same split.

Splits. `pre_holdout` events are accepted before `holdout_start` and are
purged when their exit would fall on or after it; their calendar is
truncated there, so no holdout price is read unless `include_holdout` is set.
Pre-holdout results are therefore identical with and without the holdout.

Statistics are clustered by event month: the standard error and bootstrap
resample whole months, because events in one month share market conditions.
"""

import bisect
import hashlib
import json
import math
from datetime import UTC, date, datetime, time

import numpy as np
from scipy import stats as sstats

from apex_mm.data.providers.bars import BarProvider
from apex_mm.data.reference import SecurityMaster, cap_band
from apex_mm.signals.form4_parser import EASTERN

DEFAULT_CONFIG = {
    "horizons": [21, 63, 126],
    "delay": 0,
    "delays": [0, 1, 2],
    "cost_bps": 25.0,
    "holdout_start": "2023-01-01",
    "include_holdout": False,
    "bootstrap": 2000,
    "permutations": 1000,
    "placebo_peers": 5,
    "placebo_size_ratio": 2.0,
    "window_days": 30,
    "max_entry_gap_days": 5,
    "cap_bands": {"mid_cap": [2.0e9, 1.0e10]},
    "size_buckets": [3, 4, 6],
    "seed": 20261125,
    "date_by": "acceptance",
    "primary": {"horizon": 63, "reference": "benchmark", "bucket": "mid_cap", "alpha": 0.05},
}
SPLITS = ("pre_holdout", "holdout")
MARKET_OPEN = time(9, 30)
AFTER_CLOSE = time(16, 0)


def merged_config(overrides: dict | None) -> dict:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    # YAML 1.1 reads "2.0e9" as a string; normalise every numeric field explicitly.
    config["cap_bands"] = {k: [float(lo), float(hi)] for k, (lo, hi) in config["cap_bands"].items()}
    for key in ("cost_bps", "placebo_size_ratio"):
        config[key] = float(config[key])
    for key in ("delay", "bootstrap", "permutations", "placebo_peers", "window_days",
                "max_entry_gap_days", "seed"):
        config[key] = int(config[key])
    config["horizons"] = [int(h) for h in config["horizons"]]
    config["delays"] = [int(d) for d in config["delays"]]
    config["primary"] = {**config["primary"], "horizon": int(config["primary"]["horizon"]),
                         "alpha": float(config["primary"]["alpha"])}
    if config["date_by"] not in ("acceptance", "trade_date"):
        raise ValueError("date_by must be 'acceptance' or 'trade_date'")
    if config["date_by"] == "trade_date" and config["include_holdout"]:
        raise ValueError("trade-date dating is a look-ahead diagnostic; it may not touch the holdout")
    if config["delay"] not in config["delays"]:
        config["delays"] = sorted({*config["delays"], config["delay"]})
    if config["primary"]["horizon"] not in config["horizons"]:
        raise ValueError("primary horizon must be one of the horizons")
    return config


def config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _rng(seed: int, *tags) -> np.random.Generator:
    words = [int(seed)]
    for tag in tags:
        words.append(int.from_bytes(hashlib.sha256(str(tag).encode()).digest()[:4], "big"))
    return np.random.default_rng(np.random.SeedSequence(words))


def utc(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


class Panel:
    """Adjusted opens aligned to the benchmark's trading calendar, optionally truncated."""

    def __init__(self, bars: BarProvider, benchmark: str, end_before: date | None = None):
        frame = bars.bars(benchmark)
        if frame is None or frame.empty:
            raise ValueError(f"no bars for benchmark {benchmark}")
        self.calendar = [d for d in frame.index if end_before is None or d < end_before]
        if len(self.calendar) < 2:
            raise ValueError("benchmark calendar has fewer than two days in range")
        self.opens = [datetime.combine(d, MARKET_OPEN, EASTERN).astimezone(UTC)
                      for d in self.calendar]
        self.bars, self.benchmark = bars, benchmark
        self._arrays: dict[str, np.ndarray | None] = {}
        self.bench = self.adj_open(benchmark)

    def __len__(self) -> int:
        return len(self.calendar)

    def adj_open(self, ticker: str) -> np.ndarray | None:
        ticker = ticker.upper()
        if ticker not in self._arrays:
            frame = self.bars.bars(ticker)
            self._arrays[ticker] = (None if frame is None else
                                    frame["adj_open"].reindex(self.calendar).to_numpy(float))
        return self._arrays[ticker]

    def first_open_after(self, moment: datetime) -> int:
        return bisect.bisect_right(self.opens, moment)

    def index_on_or_after(self, day: date) -> int:
        return bisect.bisect_left(self.calendar, day)


def _locate(values: np.ndarray, start: int, gap: int) -> int | None:
    for index in range(start, min(start + gap + 1, len(values))):
        if math.isfinite(values[index]):
            return index
    return None


def event_moment(event: dict, date_by: str) -> datetime:
    if date_by == "trade_date":  # DIAGNOSTIC ONLY: the trade is not public at this time
        day = date.fromisoformat(event["trade_date"])
        return datetime.combine(day, AFTER_CLOSE, EASTERN).astimezone(UTC)
    return utc(event["accepted_at"])


def event_split(event: dict, holdout_start: date) -> str:
    day = utc(event["accepted_at"]).astimezone(EASTERN).date()
    return "holdout" if day >= holdout_start else "pre_holdout"


def event_buckets(event: dict, market_cap: float | None, config: dict) -> list[str]:
    band = cap_band(market_cap, config["cap_bands"])
    labels = ["all", band if band != "other" else "other_cap"]
    if band == "unknown":
        labels[-1] = "unknown_cap"
    edges = sorted(config["size_buckets"])
    size = int(event["insiders"])
    for lo, hi in zip(edges, [*edges[1:], None]):
        if size >= lo and (hi is None or size < hi):
            labels.append(f"size_{lo}" + ("_plus" if hi is None else
                                         ("" if hi == lo + 1 else f"_{hi - 1}")))
    labels.append("ceo_cfo" if event.get("ceo_cfo") else "no_ceo_cfo")
    if event.get("opportunistic_only"):
        labels.append("opportunistic_only")
    return labels


def clustered_stats(values, months, bootstrap: int, rng: np.random.Generator,
                    alpha: float = 0.05) -> dict:
    """Mean, median, hit rate, month-clustered t and month-block bootstrap CI of the mean."""
    x = np.asarray(values, float)
    n = len(x)
    out = {"n": n, "months": len(set(months)), "mean": None, "median": None, "hit_rate": None,
           "ci_lo": None, "ci_hi": None, "t_clustered": None, "p_value": None}
    if n == 0:
        return out
    out.update(mean=float(x.mean()), median=float(np.median(x)), hit_rate=float((x > 0).mean()))
    labels = sorted(set(months))
    groups = len(labels)
    if n < 2 or groups < 2:
        return out
    position = {m: i for i, m in enumerate(labels)}
    codes = np.array([position[m] for m in months])
    sums = np.bincount(codes, weights=x, minlength=groups)
    counts = np.bincount(codes, minlength=groups).astype(float)
    residual = np.bincount(codes, weights=x - x.mean(), minlength=groups)
    variance = groups / (groups - 1) * float(np.sum(residual**2)) / n**2
    if variance > 0:
        t = out["mean"] / math.sqrt(variance)
        out["t_clustered"] = float(t)
        out["p_value"] = float(2 * sstats.t.sf(abs(t), groups - 1))
    if bootstrap:
        draw = rng.integers(0, groups, size=(bootstrap, groups))
        means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
        out["ci_lo"] = float(np.quantile(means, alpha / 2))
        out["ci_hi"] = float(np.quantile(means, 1 - alpha / 2))
    return out


class Backtest:
    def __init__(self, events: list[dict], bars: BarProvider, benchmark: str,
                 master: SecurityMaster, activity: dict[str, list[str]], config: dict):
        self.config = merged_config(config)
        self.holdout_start = date.fromisoformat(self.config["holdout_start"])
        self.events = sorted(events, key=lambda e: (e["accepted_at"], e["event_id"]))
        self.bars, self.master, self.benchmark = bars, master, benchmark
        self.activity = {t.upper(): sorted(utc(x) for x in v) for t, v in activity.items()}
        self.panels = {"pre_holdout": Panel(bars, benchmark, self.holdout_start)}
        full = bars.bars(benchmark)
        self.truncated = bool(len(full) > len(self.panels["pre_holdout"]))
        if self.config["include_holdout"]:
            self.panels["holdout"] = Panel(bars, benchmark, None)
        self.cost = self.config["cost_bps"] / 10000.0
        self._caps: dict[tuple[str, date], float | None] = {}

    # -- helpers --------------------------------------------------------------------------
    def cap(self, ticker: str, day: date) -> float | None:
        key = (ticker.upper(), day)
        if key not in self._caps:
            self._caps[key] = self.master.market_cap(ticker, day, self.bars)
        return self._caps[key]

    def _recently_bought(self, ticker: str, moment: datetime) -> bool:
        times = self.activity.get(ticker.upper(), [])
        lo = moment.timestamp() - self.config["window_days"] * 86400
        index = bisect.bisect_right(times, moment)
        return index > 0 and times[index - 1].timestamp() > lo

    def _window(self, panel: Panel, ticker: str, moment: datetime, delay: int, horizon: int):
        """(entry index, exit index) or a drop reason."""
        values = panel.adj_open(ticker)
        if values is None:
            return "no price data for ticker"
        target = panel.first_open_after(moment) + delay
        if target >= len(panel):
            return "no trading day after event in sample"
        gap = self.config["max_entry_gap_days"]
        entry = _locate(values, target, gap)
        if entry is None:
            return "no bar at entry (halted, delisted or missing)"
        if entry + horizon >= len(panel):
            return "insufficient forward data"
        exit_ = _locate(values, entry + horizon, gap)
        if exit_ is None:
            return "no bar at exit (possible delisting)"
        return entry, exit_

    def _peers(self, panel: Panel, event: dict, moment: datetime, day: date,
               entry: int, exit_: int) -> list[str]:
        ticker = event["ticker"].upper()
        own = self.cap(ticker, day)
        if own is None:
            return []
        sector = self.master.sector(ticker)
        ratio = self.config["placebo_size_ratio"]
        eligible = []
        for other in sorted(self.master.static):
            if other == ticker or other == self.benchmark or self.master.sector(other) != sector:
                continue
            cap = self.cap(other, day)
            if cap is None or not (own / ratio <= cap <= own * ratio):
                continue
            if self._recently_bought(other, moment):
                continue
            values = panel.adj_open(other)
            if values is None or not (math.isfinite(values[entry]) and math.isfinite(values[exit_])):
                continue
            eligible.append(other)
        k = min(self.config["placebo_peers"], len(eligible))
        if k == 0:
            return []
        rng = _rng(self.config["seed"], "placebo", event["event_id"], entry, exit_)
        return sorted(rng.choice(eligible, size=k, replace=False).tolist())

    # -- main -----------------------------------------------------------------------------
    def event_rows(self) -> tuple[list[dict], dict]:
        config = self.config
        rows, dropped = [], {}
        horizons, delays = config["horizons"], config["delays"]
        longest = max(horizons)
        last_entry: dict[str, int] = {}

        def drop(reason, split, horizon, delay):
            key = f"{split}|h{horizon}|d{delay}|{reason}"
            dropped[key] = dropped.get(key, 0) + 1

        for event in self.events:
            split = event_split(event, self.holdout_start)
            if split not in self.panels:
                for h in horizons:
                    for d in delays:
                        drop("holdout not evaluated", split, h, d)
                continue
            panel = self.panels[split]
            moment = event_moment(event, config["date_by"])
            day = moment.astimezone(EASTERN).date()
            ticker = event["ticker"].upper()
            # Per-issuer cooldown: skip events whose nominal entry falls inside the longest
            # holding period of the previous kept event for the same ticker.
            nominal = panel.first_open_after(moment)
            if ticker in last_entry and nominal < last_entry[ticker] + longest:
                for h in horizons:
                    for d in delays:
                        drop("cooldown (overlaps earlier event)", split, h, d)
                continue
            last_entry[ticker] = nominal
            market_cap = self.cap(ticker, day)
            buckets = event_buckets(event, market_cap, config)
            values = panel.adj_open(ticker)
            for horizon in horizons:
                for delay in delays:
                    window = self._window(panel, ticker, moment, delay, horizon)
                    if isinstance(window, str):
                        if split == "pre_holdout" and self.truncated and window in (
                                "insufficient forward data",
                                "no trading day after event in sample"):
                            window = "purged: exit at or after holdout start"
                        drop(window, split, horizon, delay)
                        continue
                    entry, exit_ = window
                    gross = values[exit_] / values[entry] - 1
                    bench = panel.bench[exit_] / panel.bench[entry] - 1
                    peers = (self._peers(panel, event, moment, day, entry, exit_)
                             if delay == config["delay"] and config["placebo_peers"] else [])
                    placebo = (float(np.mean([panel.adj_open(p)[exit_] / panel.adj_open(p)[entry]
                                              - 1 for p in peers])) if peers else None)
                    net = gross - self.cost
                    rows.append({
                        "event_id": event["event_id"], "ticker": ticker, "split": split,
                        "horizon": horizon, "delay": delay,
                        "accepted_at": event["accepted_at"],
                        "month": day.strftime("%Y-%m"),
                        "entry_date": panel.calendar[entry].isoformat(),
                        "exit_date": panel.calendar[exit_].isoformat(),
                        "gross_return": float(gross), "net_return": float(net),
                        "benchmark_return": float(bench),
                        "abnormal_benchmark": float(net - bench),
                        "placebo_peers": peers, "placebo_return": placebo,
                        "abnormal_placebo": None if placebo is None else float(net - placebo),
                        "market_cap": market_cap, "buckets": buckets,
                    })
        return rows, dropped

    def permutation(self, rows: list[dict], split: str, horizon: int) -> dict:
        panel = self.panels[split]
        chosen = [r for r in rows if r["split"] == split and r["horizon"] == horizon
                  and r["delay"] == self.config["delay"]]
        count = self.config["permutations"]
        result = {"split": split, "horizon": horizon, "reference": "permutation",
                  "n": len(chosen), "permutations": count, "observed": None, "null_mean": None,
                  "null_sd": None, "excess": None, "p_value_one_sided": None}
        if not chosen or not count:
            return result
        lo = 0 if split == "pre_holdout" else panel.index_on_or_after(self.holdout_start)
        bench = panel.bench
        columns = []
        for row in chosen:
            values = panel.adj_open(row["ticker"])
            starts = np.arange(lo, len(panel) - horizon)
            abnormal = (values[starts + horizon] / values[starts] - 1 - self.cost
                        - (bench[starts + horizon] / bench[starts] - 1))
            valid = abnormal[np.isfinite(abnormal)]
            if valid.size == 0:
                return result
            columns.append(valid)
        rng = _rng(self.config["seed"], "permutation", split, horizon)
        draws = rng.random((count, len(columns)))
        matrix = np.empty_like(draws)
        for j, valid in enumerate(columns):
            matrix[:, j] = valid[(draws[:, j] * valid.size).astype(int)]
        null = matrix.mean(axis=1)
        observed = float(np.mean([r["abnormal_benchmark"] for r in chosen]))
        result.update(observed=observed, null_mean=float(null.mean()),
                      null_sd=float(null.std(ddof=1)), excess=float(observed - null.mean()),
                      p_value_one_sided=float((1 + np.sum(null >= observed)) / (1 + count)))
        return result

    def run(self) -> dict:
        config = self.config
        rows, dropped = self.event_rows()
        alpha = config["primary"]["alpha"]
        results = []
        bucket_names = sorted({b for r in rows for b in r["buckets"]})
        for split in self.panels:
            for horizon in config["horizons"]:
                for delay in config["delays"]:
                    subset = [r for r in rows if r["split"] == split and r["horizon"] == horizon
                              and r["delay"] == delay]
                    for reference in ("benchmark", "placebo"):
                        key = f"abnormal_{reference}"
                        names = bucket_names if delay == config["delay"] else ["all"]
                        if reference == "placebo" and delay != config["delay"]:
                            continue
                        for bucket in names:
                            chosen = [r for r in subset
                                      if bucket in r["buckets"] and r[key] is not None]
                            rng = _rng(config["seed"], "bootstrap", split, horizon, delay,
                                       reference, bucket)
                            stats = clustered_stats([r[key] for r in chosen],
                                                    [r["month"] for r in chosen],
                                                    config["bootstrap"], rng, alpha)
                            results.append({"split": split, "horizon": horizon, "delay": delay,
                                            "reference": reference, "bucket": bucket, **stats})
        permutations = [self.permutation(rows, split, h)
                        for split in self.panels for h in config["horizons"]]
        return {
            "config": config,
            "config_sha256": config_hash(config),
            "event_count": {
                "input": len(self.events),
                **{split: len({r["event_id"] for r in rows if r["split"] == split})
                   for split in SPLITS},
            },
            "dropped": dict(sorted(dropped.items())),
            "results": results,
            "permutation": permutations,
            "primary": primary_decision(results, config, "holdout" in self.panels),
            "event_returns": rows,
        }


def find(results: list[dict], **keys) -> dict | None:
    for row in results:
        if all(row.get(k) == v for k, v in keys.items()):
            return row
    return None


def primary_decision(results: list[dict], config: dict, holdout_evaluated: bool) -> dict:
    p = config["primary"]
    keys = {"horizon": p["horizon"], "reference": p["reference"], "bucket": p["bucket"],
            "delay": config["delay"]}
    in_sample = find(results, split="pre_holdout", **keys)
    out = {"definition": {**keys, "alpha": p["alpha"],
                          "rule": "supported iff holdout mean > 0, month-clustered two-sided "
                                  "p < alpha and bootstrap CI lower bound > 0"},
           "pre_holdout": in_sample, "holdout_evaluated": holdout_evaluated,
           "holdout": None, "supports_signal": None}
    if config["date_by"] != "acceptance":
        out["statement"] = "DIAGNOSTIC run dated by trade date (look-ahead); not evidence."
        return out
    if not holdout_evaluated:
        out["statement"] = "Holdout not evaluated; no out-of-sample evidence in this run."
        return out
    held = find(results, split="holdout", **keys)
    out["holdout"] = held
    ok = bool(held and held["mean"] is not None and held["p_value"] is not None
              and held["ci_lo"] is not None and held["mean"] > 0
              and held["p_value"] < p["alpha"] and held["ci_lo"] > 0)
    out["supports_signal"] = ok
    if held is None or held["n"] == 0:
        out["statement"] = "Holdout has no usable events for the primary test; not supported."
    elif ok:
        out["statement"] = (f"Holdout supports the signal: mean {held['mean']:+.4f}, "
                            f"CI [{held['ci_lo']:+.4f}, {held['ci_hi']:+.4f}], "
                            f"p={held['p_value']:.4f}.")
    else:
        out["statement"] = ("Holdout does NOT show a significant effect for the primary test"
                            + (f": mean {held['mean']:+.4f}, p={held['p_value']}" if
                               held["mean"] is not None else "") + ".")
    return out
