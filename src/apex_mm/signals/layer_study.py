"""Layer inputs, features and the pre-holdout walk-forward comparison of L0/L1.

`layer_inputs` loads events, purchase records, bars and settings from either the
insider store or a labeled SYNTHETIC insider world. `walk_forward_study` runs
purged walk-forward folds over pre-holdout events only (the holdout is never
read: the backtest runs with `include_holdout` off, which truncates its price
calendar at the holdout start). In each fold every layer is fitted on the
fold's training features and selects among the test events; monthly selection
returns are paired across layers. Its numbers are diagnostics for choosing
among layers before the holdout, not adoption evidence.
"""

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from apex_mm.core import registry
from apex_mm.core.config import load_config

LAYER_NAMES = ("l0_cluster", "l0_formula", "l1")
DEFAULT_STUDY = {"horizon": 63, "delay": 0, "bucket": "mid_cap",
                 "pairs": [["l0_cluster", "cluster_v03"], ["l0_formula", "cluster_v03"],
                           ["l1", "l0_cluster"], ["l1", "l0_formula"]]}


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def layer_config(path: Path | str | None) -> dict:
    return load_config(Path(path)) if path and Path(path).exists() else {}


def layer_inputs(source: dict, db: Path) -> dict:
    """Events (with members), purchases, bars, benchmark, master and signals settings."""
    from apex_mm.signals.pipeline import load_settings

    if source["kind"] == "synthetic":
        world_params = dict(source["world"])
        generator = world_params.pop("generator", "clusters")
        if generator != "insider":
            raise ValueError("signal layers need transaction-level data: use the insider world "
                             "(--world insider)")
        from datetime import date

        from apex_mm.signals.insider_world import make_insider_world

        seed = world_params.pop("seed")
        if "start" in world_params:
            world_params["start"] = date.fromisoformat(world_params["start"])
        world = make_insider_world(seed, **world_params)
        settings = source["signals_settings"]
        return {"events": world.events, "purchases": world.purchases, "bars": world.bars,
                "benchmark": world.benchmark, "master": world.master,
                "activity": world.activity, "settings": settings, "world": world}
    from apex_mm.data import insider_store
    from apex_mm.signals.backtest_run import preflight, store_inputs
    from apex_mm.signals.clusters import parse_as_of
    from apex_mm.signals.purchases import purchases_from_store

    problems = preflight(db, source["data"])
    if problems:
        raise ValueError("real-data layers blocked: " + "; ".join(problems))
    events, bars, benchmark, master, activity, _ = store_inputs(db, source["data"])
    settings = load_settings(Path(source["data"]["signals_config"]))
    with insider_store.open_store(db) as connection:
        purchases = purchases_from_store(connection, settings, parse_as_of(source["data"]["end"]))
    return {"events": events, "purchases": purchases, "bars": bars, "benchmark": benchmark,
            "master": master, "activity": activity, "settings": settings}


def event_returns(inputs: dict, backtest: dict, horizon: int, delay: int,
                  include_holdout: bool) -> list[dict]:
    from apex_mm.signals.backtest import Backtest

    overrides = dict(backtest)
    overrides.update(include_holdout=include_holdout, permutations=0, bootstrap=0,
                     placebo_peers=0, delays=[delay], delay=delay, horizons=[horizon],
                     primary={"horizon": horizon})
    result = Backtest(inputs["events"], inputs["bars"], inputs["benchmark"], inputs["master"],
                      inputs["activity"], overrides).run()
    return result["event_returns"]


def features_for(inputs: dict, config: dict) -> dict[str, dict]:
    from apex_mm.signals.features import build_features

    return build_features(inputs["events"], inputs["purchases"], inputs["bars"],
                          inputs["benchmark"], inputs["master"], inputs["settings"],
                          config.get("features"))


def label_end(row: dict) -> datetime:
    from apex_mm.signals.form4_parser import EASTERN

    day = datetime.fromisoformat(row["exit_date"]).date()
    return datetime.combine(day, datetime.min.time().replace(hour=9, minute=30),
                            EASTERN).astimezone(UTC)


def fit_l2(train_rows: list[dict], features: dict, config: dict, report: bool = False):
    """Train L2 on labelled rows (net abnormal > 0) with inner purged folds."""
    from apex_mm.signals import l2
    from apex_mm.signals.backtest import utc
    from apex_mm.signals.walkforward import folds

    rows = sorted(train_rows, key=lambda r: (r["accepted_at"], r["event_id"]))
    ids = [r["event_id"] for r in rows]
    labels = np.array([r["abnormal_benchmark"] > 0 for r in rows], float)
    splits = folds([utc(r["accepted_at"]) for r in rows], [label_end(r) for r in rows],
                   config.get("folds"))
    return l2.train(features, ids, labels, splits, config.get("l2"), report=report)


def selection(layer: str, train_ids, test_ids, features: dict, config: dict,
              train_rows: list[dict] | None = None) -> set[str]:
    from apex_mm.signals import layers
    from apex_mm.signals.l2 import matrix

    if layer == "cluster_v03":
        return set(test_ids)
    if layer == "l2":
        labelled = [r for r in train_rows or [] if r["event_id"] in set(train_ids)]
        if len({r["abnormal_benchmark"] > 0 for r in labelled}) < 2:
            return set()
        model, _ = fit_l2(labelled, features, config)
        test_ids = [i for i in test_ids if i in features]
        if not test_ids:
            return set()
        probability = model.probability(matrix(features, test_ids, model.columns))
        return {i for i, q in zip(test_ids, probability, strict=True) if q >= model.threshold}
    scorer = layers.fit(layer, [features[i] for i in train_ids if i in features],
                        config.get("layers"))
    return layers.select(scorer, features, test_ids)


def monthly(rows: list[dict], chosen: set[str], months: list[str]) -> list[float]:
    out = []
    for month in months:
        values = [r["abnormal_benchmark"] for r in rows
                  if r["month"] == month and r["event_id"] in chosen]
        out.append(float(np.mean(values)) if values else 0.0)
    return out


def walk_forward_study(inputs: dict, backtest: dict, config: dict) -> dict:
    from apex_mm.challenge.harness import Evidence, decide
    from apex_mm.signals.backtest import utc
    from apex_mm.signals.walkforward import assert_purged, folds

    study = {**DEFAULT_STUDY, **config.get("study", {})}
    horizon, delay = int(study["horizon"]), int(study["delay"])
    rows = [r for r in event_returns(inputs, backtest, horizon, delay, False)
            if r["split"] == "pre_holdout"]
    features = features_for(inputs, config)
    times = [utc(r["accepted_at"]) for r in rows]
    ends = [label_end(r) for r in rows]
    fold_config = config.get("folds", {})
    splits = folds(times, ends, fold_config)
    names = sorted({n for pair in study["pairs"] for n in pair})
    series = {n: [] for n in names}
    clusters: list[str] = []
    fold_rows = []
    for number, (train, test) in enumerate(splits):
        assert_purged(times, ends, train, test, 0.0)
        train_ids = [rows[i]["event_id"] for i in train]
        test_rows = [rows[i] for i in test if study["bucket"] in rows[i]["buckets"]]
        test_ids = [r["event_id"] for r in test_rows]
        months = sorted({r["month"] for r in test_rows})
        train_rows = [rows[i] for i in train]
        picks = {n: selection(n, train_ids, test_ids, features, config, train_rows)
                 for n in names}
        for n in names:
            series[n].extend(monthly(test_rows, picks[n], months))
        clusters.extend(months)
        fold_rows.append({"fold": number, "train": len(train), "test": len(test),
                          "test_in_bucket": len(test_rows), "months": len(months),
                          "selected": {n: len(picks[n]) for n in names}})
    comparisons = []
    for challenger, champion in study["pairs"]:
        evidence = Evidence("signals", champion, challenger, "walk-forward monthly net abnormal",
                            "event_month", "synthetic" if inputs.get("world") else "real",
                            clusters, series[champion], series[challenger], "backtest cost")
        stats = decide(evidence, config.get("rule"))
        comparisons.append({"challenger": challenger, "champion": champion,
                            **{k: stats[k] for k in ("n", "clusters", "champion_mean",
                                                     "challenger_mean", "mean_diff", "ci_lo",
                                                     "ci_hi", "p_underperform", "tail_diff",
                                                     "rule_outcome")}})
    means = {n: float(np.mean(series[n])) if series[n] else None for n in names}

    def better(options):
        present = [n for n in options if means.get(n) is not None]
        return max(present, key=lambda n: means[n]) if present else options[0]

    l0 = better(["l0_cluster", "l0_formula"])
    return {"horizon": horizon, "delay": delay, "bucket": study["bucket"],
            "events_pre_holdout": len(rows), "folds": fold_rows, "means": means,
            "comparisons": comparisons, "chosen_l0": l0,
            "better_of_l0_l1": better([l0, "l1"]) if "l1" in means else l0,
            "note": "pre-holdout walk-forward diagnostic; not adoption evidence"}


def study_source(backtest_config: dict, options: dict, layers_path: str) -> tuple[dict, dict]:
    """Source description and snapshots for a layer study or a layer challenge."""
    backtest = dict(backtest_config.get("backtest", {}))
    if options.get("synthetic_world") is not None:
        world = dict(backtest_config.get("synthetic_insider", {}))
        world.update({k: v for k, v in (options.get("world_params") or {}).items()})
        holdout = world.pop("holdout_start", None)
        for key in ("tickers", "days", "events", "effect_days", "sectors", "cooldown",
                    "min_insiders", "max_insiders"):
            if key in world:
                world[key] = int(world[key])
        world.update(seed=int(options["synthetic_world"]), generator="insider")
        if holdout:
            backtest["holdout_start"] = holdout
        from apex_mm.signals.pipeline import load_settings

        signals_path = backtest_config.get("data", {}).get("signals_config",
                                                           "configs/signals.yaml")
        source = {"kind": "synthetic", "world": world, "backtest": backtest,
                  "signals_settings": load_settings(Path(signals_path))}
        snapshots = {"world": {"sha256": hashlib.sha256(canonical(world).encode()).hexdigest(),
                               "params": world},
                     "signals_settings": {"sha256": hashlib.sha256(canonical(
                         source["signals_settings"]).encode()).hexdigest()}}
    else:
        source = {"kind": "store", "data": dict(backtest_config.get("data", {})),
                  "backtest": backtest}
        snapshots = {}
    layers = layer_config(layers_path)
    source["layers_config"] = layers
    snapshots["layers_config"] = {"sha256": hashlib.sha256(canonical(layers).encode())
                                  .hexdigest()}
    return source, snapshots


def run_study(db: Path, backtest_config: dict, layers_path: str, options: dict) -> dict:
    db = Path(db)
    source, snapshots = study_source(backtest_config, options, layers_path)
    if source["kind"] == "store":
        from apex_mm.signals.backtest_run import _store_snapshots, preflight

        problems = preflight(db, source["data"])
        if problems:
            raise ValueError("real-data layers blocked: " + "; ".join(problems))
        snapshots.update(_store_snapshots(db, source["data"]))
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "layers.json"
    registry.start_run(db, "signals.layers", {"source": source}, snapshots, [output], run_id)
    try:
        result = walk_forward_study(layer_inputs(source, db), source["backtest"],
                                    source["layers_config"])
        result["synthetic"] = source["kind"] == "synthetic"
        digest = hashlib.sha256(canonical(result).encode()).hexdigest()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        metrics = {"output_sha256": digest, "chosen_l0": result["chosen_l0"],
                   "synthetic": result["synthetic"], "means": result["means"]}
        registry.finish_run(db, run_id, metrics)
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "artifact": registry.portable(db, output), "result": result}


@registry.reproducer("signals.layers")
def _reproduce_layers(db: Path, run: dict) -> dict:
    source = run["config"]["source"]
    result = walk_forward_study(layer_inputs(source, Path(db)), source["backtest"],
                                source["layers_config"])
    result["synthetic"] = source["kind"] == "synthetic"
    if hashlib.sha256(canonical(result).encode()).hexdigest() != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced layer study differs from the saved run")
    return {"metrics": {k: run["metrics"][k] for k in ("output_sha256", "chosen_l0")}}
