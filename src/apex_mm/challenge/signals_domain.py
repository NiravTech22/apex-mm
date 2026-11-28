"""Signals domain: insider-signal selectors compared on the frozen backtest holdout.

Each side (champion or challenger) is a selector over the holdout's cluster
events. Its outcome in an event month is the equal-weight mean of the selected
events' benchmark-adjusted returns net of the backtest's round-trip cost at the
configured horizon and delay; a month with no selection earns 0 (the capital
stays in the benchmark). Months are the paired observations and the bootstrap
clusters, as in the M6 event study.

Selectors may only read an event's own fields and data dated before its SEC
acceptance; the backtest holdout itself is computed exactly as in M6.
"""

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import numpy as np

from apex_mm.challenge.harness import Challenger, Domain, Evidence, domain, sha
from apex_mm.core.config import load_config

Selector = Callable[[list[dict], dict], set[str]]
SELECTORS: dict[str, Selector] = {}


def selector(name: str):
    def register(function):
        SELECTORS[name] = function
        return function

    return register


@selector("all")
def _all(rows: list[dict], context: dict) -> set[str]:
    return {r["event_id"] for r in rows}


@selector("none")
def _none(rows: list[dict], context: dict) -> set[str]:
    return set()


def _backtest_config(settings: dict) -> dict:
    path = Path(settings["backtest_config"])
    return load_config(path) if path.exists() else {}


def holdout_rows(settings: dict, source: dict, db: Path) -> tuple[list[dict], list[dict]]:
    """Net benchmark-adjusted holdout event returns at the configured horizon and delay."""
    from apex_mm.signals.backtest import Backtest
    from apex_mm.signals.backtest_run import preflight, store_inputs, synthetic_inputs

    overrides = dict(source["backtest"])
    if source["kind"] == "synthetic":
        events, bars, benchmark, master, activity, _ = synthetic_inputs(source["world"])
    else:
        problems = preflight(db, source["data"])
        if problems:
            raise ValueError("real-data challenge blocked: " + "; ".join(problems))
        events, bars, benchmark, master, activity, _ = store_inputs(db, source["data"])
    overrides.update(include_holdout=True, permutations=0, bootstrap=0, placebo_peers=0,
                     delays=[int(settings["delay"])], delay=int(settings["delay"]),
                     horizons=[int(settings["horizon"])],
                     primary={"horizon": int(settings["horizon"])})
    result = Backtest(events, bars, benchmark, master, activity, overrides).run()
    rows = [r for r in result["event_returns"] if r["split"] == "holdout"]
    return rows, events


def monthly(rows: list[dict], chosen: set[str], months: list[str]) -> list[float]:
    out = []
    for month in months:
        values = [r["abnormal_benchmark"] for r in rows
                  if r["month"] == month and r["event_id"] in chosen]
        out.append(float(np.mean(values)) if values else 0.0)
    return out


@domain("signals")
class SignalsDomain(Domain):
    champions: ClassVar[dict[str, Challenger]] = {"cluster_v03": Challenger(
        "cluster_v03", "every qualifying v0.3 purchase cluster (M4 thresholds), equal weight",
        {"selector": "all"})}
    challengers: ClassVar[dict[str, Challenger]] = {
        "identity": Challenger("identity", "trivial: the champion itself (must be rejected)",
                               {"selector": "all"}),
        "cash": Challenger("cash", "trivial: select nothing; months earn the benchmark (0)",
                           {"selector": "none"}),
    }

    def source(self, settings: dict, options: dict, db: Path) -> tuple[dict, dict]:
        config = _backtest_config(settings)
        backtest = dict(config.get("backtest", {}))
        if options.get("synthetic_world") is not None:
            world = {k: v for k, v in config.get("synthetic", {}).items()
                     if k != "holdout_start"}
            world.update(seed=int(options["synthetic_world"]),
                         effect=float(options.get("effect", 0.0)))
            if "holdout_start" in config.get("synthetic", {}):
                backtest["holdout_start"] = config["synthetic"]["holdout_start"]
            source = {"kind": "synthetic", "world": world, "backtest": backtest}
            return source, {"world": {"sha256": sha(world), "params": world}}
        from apex_mm.signals.backtest_run import _store_snapshots, preflight

        data = dict(config.get("data", {}))
        problems = preflight(db, data) if data else ["backtest config has no data section"]
        if problems:
            raise ValueError("real-data challenge blocked: " + "; ".join(problems))
        return {"kind": "store", "data": data, "backtest": backtest}, _store_snapshots(db, data)

    def verify(self, run: dict, db: Path) -> None:
        """Real-data reproduction refuses inputs that changed since the run."""
        source = run["config"]["source"]
        if source["kind"] != "store":
            if sha(source["world"]) != run["snapshots"]["world"]["sha256"]:
                raise ValueError("synthetic world parameters differ from the saved snapshot")
            return
        from apex_mm.signals.backtest_run import _store_snapshots

        current = _store_snapshots(db, source["data"])
        for name, saved in run["snapshots"].items():
            if current.get(name, {}).get("sha256") != saved["sha256"]:
                raise ValueError(f"{name} snapshot changed since run")

    def evaluate(self, settings: dict, champion: Challenger, challenger: Challenger,
                 source: dict, db: Path) -> Evidence:
        rows, events = holdout_rows(settings, source, db)
        context = {"events": {e["event_id"]: e for e in events}, "settings": settings}
        picks = {side.name: SELECTORS[side.params["selector"]](rows, context)
                 for side in (champion, challenger)}
        breakdown = {}
        for bucket in settings.get("report_buckets", ["all"]):
            subset = [r for r in rows if bucket in r["buckets"]]
            months = sorted({r["month"] for r in subset})
            a, b = (monthly(subset, picks[s.name], months) for s in (champion, challenger))
            breakdown[bucket] = {"months": len(months), "events": len(subset),
                                 "champion_mean": float(np.mean(a)) if a else None,
                                 "challenger_mean": float(np.mean(b)) if b else None,
                                 "mean_diff": float(np.mean(np.subtract(b, a))) if a else None}
        decision_rows = [r for r in rows if settings["bucket"] in r["buckets"]]
        months = sorted({r["month"] for r in decision_rows})
        cost = float(source["backtest"].get("cost_bps", 25.0))
        return Evidence(
            domain="signals", champion=champion.name, challenger=challenger.name,
            metric=f"net abnormal return, h{settings['horizon']} d{settings['delay']}, "
                   f"bucket {settings['bucket']}",
            unit="event_month", kind="synthetic" if source["kind"] == "synthetic" else "real",
            clusters=months,
            champion_values=monthly(decision_rows, picks[champion.name], months),
            challenger_values=monthly(decision_rows, picks[challenger.name], months),
            costs=f"{cost:g} bp round trip per event",
            breakdown=breakdown,
            notes=[f"{len(rows)} holdout events, {len(decision_rows)} in the decision bucket"])
