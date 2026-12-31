"""Signals domain: insider-signal selectors compared on the frozen backtest holdout.

Each side (champion or challenger) is a selector over the holdout's cluster
events. Its outcome in an event month is the equal-weight mean of the selected
events' benchmark-adjusted returns net of the backtest's round-trip cost at the
configured horizon and delay; a month with no selection earns 0 (the capital
stays in the benchmark). Months are the paired observations and the bootstrap
clusters, as in the M6 event study.

Layer selectors (L0/L1) are fitted on the features of events accepted before
the holdout start (features only, no returns) and score holdout events with
point-in-time features; see `apex_mm.signals.features` and `.layers`.
"""

from pathlib import Path
from typing import ClassVar

import numpy as np

from apex_mm.challenge.harness import Challenger, Domain, Evidence, domain, sha
from apex_mm.core.config import load_config
from apex_mm.signals.layer_study import (
    event_returns,
    features_for,
    layer_inputs,
    monthly,
    selection,
    study_source,
)

LAYER_SPECS = {
    "cluster_v03": Challenger(
        "cluster_v03", "every qualifying v0.3 purchase cluster (M4 thresholds), equal weight",
        {"selector": "all"}),
    "l0_cluster": Challenger("l0_cluster", "L0: top half by the M4 cluster score",
                             {"selector": "layer", "layer": "l0_cluster"}),
    "l0_formula": Challenger("l0_formula", "L0: top half by role x type x relative size x decay",
                             {"selector": "layer", "layer": "l0_formula"}),
    "l1": Challenger("l1", "L1: top half by the prior-weighted standardized feature score",
                     {"selector": "layer", "layer": "l1"}),
    "l2": Challenger("l2", "L2: top half by calibrated P(net abnormal > 0), GBT or logistic",
                     {"selector": "layer", "layer": "l2"}),
}


def _backtest_config(settings: dict) -> dict:
    path = Path(settings["backtest_config"])
    return load_config(path) if path.exists() else {}


def _clusters_world_rows(settings: dict, source: dict) -> tuple[list[dict], list[dict]]:
    from apex_mm.signals.backtest_run import synthetic_inputs

    events, bars, benchmark, master, activity, _ = synthetic_inputs(source["world"])
    inputs = {"events": events, "bars": bars, "benchmark": benchmark, "master": master,
              "activity": activity}
    rows = event_returns(inputs, source["backtest"], int(settings["horizon"]),
                         int(settings["delay"]), True)
    return rows, events


@domain("signals")
class SignalsDomain(Domain):
    champions: ClassVar[dict[str, Challenger]] = dict(LAYER_SPECS)
    challengers: ClassVar[dict[str, Challenger]] = {
        "identity": Challenger("identity", "trivial: the champion itself (must be rejected)",
                               {"selector": "all"}),
        "cash": Challenger("cash", "trivial: select nothing; months earn the benchmark (0)",
                           {"selector": "none"}),
        **{k: v for k, v in LAYER_SPECS.items() if k != "cluster_v03"},
    }

    def source(self, settings: dict, options: dict, db: Path) -> tuple[dict, dict]:
        config = _backtest_config(settings)
        world_kind = options.get("world") or "clusters"
        if options.get("synthetic_world") is not None and world_kind == "clusters":
            backtest = dict(config.get("backtest", {}))
            world = {k: v for k, v in config.get("synthetic", {}).items()
                     if k != "holdout_start"}
            world.update(seed=int(options["synthetic_world"]),
                         effect=float(options.get("effect", 0.0)))
            world.update(options.get("world_params") or {})
            if "holdout_start" in config.get("synthetic", {}):
                backtest["holdout_start"] = config["synthetic"]["holdout_start"]
            source = {"kind": "synthetic", "world": world, "backtest": backtest}
            return source, {"world": {"sha256": sha(world), "params": world}}
        source, snapshots = study_source(config, options, settings.get("layers_config", ""))
        if source["kind"] == "synthetic":
            return source, snapshots
        from apex_mm.signals.backtest_run import _store_snapshots, preflight

        data = source["data"]
        problems = preflight(db, data) if data else ["backtest config has no data section"]
        if problems:
            raise ValueError("real-data challenge blocked: " + "; ".join(problems))
        snapshots.update(_store_snapshots(db, data))
        return source, snapshots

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
            if name in current and current[name]["sha256"] != saved["sha256"]:
                raise ValueError(f"{name} snapshot changed since run")

    def evaluate(self, settings: dict, champion: Challenger, challenger: Challenger,
                 source: dict, db: Path) -> Evidence:
        horizon, delay = int(settings["horizon"]), int(settings["delay"])
        layered = any(s.params["selector"] == "layer" for s in (champion, challenger))
        if source["kind"] == "synthetic" and source["world"].get("generator") != "insider":
            if layered:
                raise ValueError("layer selectors need transaction-level data (--world insider)")
            rows, events = _clusters_world_rows(settings, source)
            features, inputs = {}, None
        else:
            inputs = layer_inputs(source, db)
            rows = event_returns(inputs, source["backtest"], horizon, delay, True)
            events = inputs["events"]
            features = features_for(inputs, source["layers_config"]) if layered else {}
        holdout = [r for r in rows if r["split"] == "holdout"]
        held_ids = {r["event_id"] for r in holdout}
        train_ids = [e["event_id"] for e in events if e["event_id"] not in held_ids
                     and e["accepted_at"] < source["backtest"].get("holdout_start", "9999")]
        picks = {}
        for side in (champion, challenger):
            kind = side.params["selector"]
            if kind == "all":
                picks[side.name] = set(held_ids)
            elif kind == "none":
                picks[side.name] = set()
            else:
                train_rows = [r for r in rows if r["split"] == "pre_holdout"]
                picks[side.name] = selection(side.params["layer"], train_ids, sorted(held_ids),
                                             features, source["layers_config"], train_rows)
        breakdown = {}
        for bucket in settings.get("report_buckets", ["all"]):
            subset = [r for r in holdout if bucket in r["buckets"]]
            months = sorted({r["month"] for r in subset})
            a, b = (monthly(subset, picks[s.name], months) for s in (champion, challenger))
            breakdown[bucket] = {"months": len(months), "events": len(subset),
                                 "champion_mean": float(np.mean(a)) if a else None,
                                 "challenger_mean": float(np.mean(b)) if b else None,
                                 "mean_diff": float(np.mean(np.subtract(b, a))) if a else None}
        decision_rows = [r for r in holdout if settings["bucket"] in r["buckets"]]
        months = sorted({r["month"] for r in decision_rows})
        cost = float(source["backtest"].get("cost_bps", 25.0))
        return Evidence(
            domain="signals", champion=champion.name, challenger=challenger.name,
            metric=f"net abnormal return, h{horizon} d{delay}, bucket {settings['bucket']}",
            unit="event_month", kind="synthetic" if source["kind"] == "synthetic" else "real",
            clusters=months,
            champion_values=monthly(decision_rows, picks[champion.name], months),
            challenger_values=monthly(decision_rows, picks[challenger.name], months),
            costs=f"{cost:g} bp round trip per event",
            breakdown=breakdown,
            notes=[f"{len(holdout)} holdout events, {len(decision_rows)} in the decision bucket"])
