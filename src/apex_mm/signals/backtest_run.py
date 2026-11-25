"""Registry-recorded signal backtests, the holdout ledger, and their reproducer.

Holdout discipline (rule 3): every run, in-sample or not, is a registry row
with its configuration hash, so the number of configurations tried on a data
snapshot is always countable. A holdout evaluation is allowed once per
(configuration, data) pair; a second request is refused and points to the
first run. Reproducing a run recomputes it and is not a new evaluation.
"""

import hashlib
import json
import uuid
from datetime import UTC, date, datetime, time
from pathlib import Path

from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.signals.backtest import Backtest, config_hash, merged_config

LEDGER = """
CREATE TABLE IF NOT EXISTS holdout_evaluations (
 config_sha256 TEXT NOT NULL, data_sha256 TEXT NOT NULL, run_id TEXT NOT NULL,
 created_at TEXT NOT NULL, PRIMARY KEY (config_sha256, data_sha256)
);
"""
LIMITATIONS = [
    ("Form 4 is due within two business days of the trade; the signal exists only from SEC "
    "acceptance onward, and late filers lag more."),
    ("Survivorship: an event is dropped when its security has no bar at entry or exit "
    "(halts, delistings, missing vendor history); dropped counts are listed by reason. "
    "Results are only as survivorship-free as the price source."),
    ("10b5-1 plan flags: the aff10b5One checkbox exists only on filings from April 2023 "
    "(schema X0508); earlier plan trades are excluded only when a footnote mentions Rule "
    "10b5-1, so coverage differs before and after 2023."),
    ("Ticker mapping: prices are joined on the ticker printed on the latest visible filing; "
    "ticker changes and reuse can mismatch issuers and prices."),
    ("Limited events per bucket: small buckets have wide intervals; bucket results are "
    "descriptive and were not individually pre-registered."),
    ("Abnormal returns assume beta one to the benchmark; placebo peers are matched on sector "
    "and size only."),
    "Costs are a flat round-trip charge; market impact for illiquid names may be larger.",
]


def _ledger(db: Path):
    with connect(db) as connection:
        connection.executescript(LEDGER)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def data_hash(snapshots: dict) -> str:
    parts = {k: v.get("sha256", v) if isinstance(v, dict) else v for k, v in snapshots.items()}
    return hashlib.sha256(canonical(parts).encode()).hexdigest()


# --- inputs ------------------------------------------------------------------------------

def synthetic_inputs(world_params: dict):
    from apex_mm.signals.synthetic_world import make_world

    params = dict(world_params)
    seed = params.pop("seed")
    if "start" in params:
        params["start"] = date.fromisoformat(params["start"])
    world = make_world(seed, **params)
    return world.events, world.bars, world.benchmark, world.master, world.activity, world


def store_inputs(db: Path, source: dict):
    from apex_mm.data import insider_store
    from apex_mm.data.providers.bars import CSVBarStore
    from apex_mm.data.reference import SecurityMaster
    from apex_mm.signals.clusters import parse_as_of
    from apex_mm.signals.events import events_from_store, purchase_activity
    from apex_mm.signals.form4_parser import EASTERN
    from apex_mm.signals.pipeline import load_settings

    settings = load_settings(Path(source["signals_config"]))
    start = datetime.combine(date.fromisoformat(source["start"]), time(0), EASTERN)
    end = parse_as_of(source["end"])
    with insider_store.open_store(db) as connection:
        events = events_from_store(connection, settings, start.astimezone(UTC), end)
        activity = purchase_activity(connection, settings, end)
    bars = CSVBarStore(Path(source["bars"]))
    master = SecurityMaster.from_csv(Path(source["securities"]),
                                     Path(source["shares"]) if source.get("shares") else None)
    return events, bars, source["benchmark"], master, activity, settings


def _store_snapshots(db: Path, source: dict) -> dict:
    from apex_mm.data import insider_store
    from apex_mm.data.providers.bars import CSVBarStore

    snapshots = {"insider_store": {"sha256": insider_store.content_hash(db)},
                 "bars": {"sha256": CSVBarStore(Path(source["bars"])).content_hash(),
                          "path": registry.portable(db, Path(source["bars"]))}}
    for name in ("securities", "shares", "signals_config"):
        if source.get(name):
            snapshots[name] = registry.snapshot(Path(source[name]), Path(db).parent / "snapshots",
                                                db)
    return snapshots


def _verify_store_snapshots(db: Path, run: dict) -> dict:
    """Fail loudly if any input changed; return the source with snapshot paths substituted."""
    saved = run["snapshots"]
    current = _store_snapshots(db, run["config"]["source"])
    for name in ("insider_store", "bars"):
        if current[name]["sha256"] != saved[name]["sha256"]:
            raise ValueError(f"{name} snapshot changed since run: saved {saved[name]['sha256']}, "
                             f"current {current[name]['sha256']}")
    source = dict(run["config"]["source"])
    for name in ("securities", "shares", "signals_config"):
        if name in saved:
            path = registry.resolve(db, saved[name]["path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != saved[name]["sha256"]:
                raise ValueError(f"snapshot integrity failure: {name}")
            source[name] = str(path)
    return source


# --- run ---------------------------------------------------------------------------------

def preflight(db: Path, source: dict) -> list[str]:
    """Every missing real-data input, so a blocked study names all of its blockers at once."""
    from apex_mm.data import insider_store

    problems = []
    if not Path(db).exists() or not insider_store.counts(db).get("filings"):
        problems.append(f"insider store {db} has no Form 4 filings (ingest a backfill first; "
                        "live SEC access needs APEX_SEC_USER_AGENT)")
    bars = Path(source["bars"])
    if not (bars / f"{source['benchmark'].upper()}.csv").exists():
        problems.append(f"no cached daily bars for benchmark {source['benchmark']} in {bars} "
                        "(apex-mm prices fetch needs APCA_API_KEY_ID/APCA_API_SECRET_KEY)")
    for name in ("securities", "shares", "signals_config"):
        if source.get(name) and not Path(source[name]).exists():
            problems.append(f"{name} file missing: {source[name]}")
    return problems


def compute(db: Path, config: dict, source: dict) -> dict:
    if source["kind"] == "synthetic":
        events, bars, benchmark, master, activity, _ = synthetic_inputs(source["world"])
    else:
        problems = preflight(db, source)
        if problems:
            raise ValueError("real-data backtest blocked: " + "; ".join(problems))
        events, bars, benchmark, master, activity, _ = store_inputs(db, source)
        if not events:
            raise ValueError("no cluster events in the insider store for the requested period "
                             "(has a Form 4 backfill been ingested?)")
    result = Backtest(events, bars, benchmark, master, activity, config).run()
    result["synthetic"] = source["kind"] == "synthetic"
    result["source"] = source
    result["limitations"] = LIMITATIONS
    return result


def prior_holdout(db: Path, config_sha: str, data_sha: str) -> str | None:
    _ledger(db)
    with connect(db) as connection:
        row = connection.execute(
            "SELECT run_id FROM holdout_evaluations WHERE config_sha256=? AND data_sha256=?",
            (config_sha, data_sha)).fetchone()
    return row[0] if row else None


def trials(db: Path, data_sha: str) -> dict:
    _ledger(db)
    with connect(db) as connection:
        rows = connection.execute(
            "SELECT config, snapshots FROM runs WHERE kind='signals.backtest'").fetchall()
        holdouts = connection.execute(
            "SELECT count(*) FROM holdout_evaluations WHERE data_sha256=?", (data_sha,)).fetchone()
    configs = {json.loads(r["config"])["config_sha256"] for r in rows
               if json.loads(r["config"]).get("data_sha256") == data_sha}
    return {"configurations_on_this_data": len(configs),
            "backtest_runs_on_this_data": sum(json.loads(r["config"]).get("data_sha256")
                                              == data_sha for r in rows),
            "holdout_evaluations_on_this_data": holdouts[0]}


def run_backtest(db: Path, overrides: dict, source: dict) -> dict:
    db = Path(db)
    config = merged_config(overrides)
    if source["kind"] == "synthetic":
        snapshots = {"world": {"sha256": hashlib.sha256(
            canonical(source["world"]).encode()).hexdigest(), "params": source["world"]}}
    else:
        problems = preflight(db, source)
        if problems:
            raise ValueError("real-data backtest blocked: " + "; ".join(problems))
        snapshots = _store_snapshots(db, source)
    config_sha, data_sha = config_hash(config), data_hash(snapshots)
    if config["include_holdout"]:
        earlier = prior_holdout(db, config_sha, data_sha)
        if earlier:
            raise ValueError(
                f"holdout already evaluated for this frozen configuration and data in run "
                f"{earlier}; a repeat evaluation is refused (see docs/DECISIONS.md, rule 3)")
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "backtest.json"
    record = {"backtest": config, "source": source, "config_sha256": config_sha,
              "data_sha256": data_sha}
    registry.start_run(db, "signals.backtest", record, snapshots, [output], run_id)
    try:
        result = compute(db, config, source)
        if config["include_holdout"]:
            with connect(db) as connection:
                connection.execute("INSERT INTO holdout_evaluations VALUES (?,?,?,?)",
                                   (config_sha, data_sha, run_id, datetime.now(UTC).isoformat()))
        digest = hashlib.sha256(canonical(result).encode()).hexdigest()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        metrics = {"output_sha256": digest, "trials": trials(db, data_sha),
                   "primary": result["primary"]["statement"],
                   "supports_signal": result["primary"]["supports_signal"],
                   "holdout_evaluated": result["primary"]["holdout_evaluated"],
                   "synthetic": result["synthetic"], "event_count": result["event_count"]}
        registry.finish_run(db, run_id, metrics)
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "artifact": registry.portable(db, output), **metrics,
            "result": result}


@registry.reproducer("signals.backtest")
def _reproduce_backtest(db: Path, run: dict) -> dict:
    config, source = run["config"]["backtest"], run["config"]["source"]
    if source["kind"] == "synthetic":
        if canonical(source["world"]) != canonical(run["snapshots"]["world"]["params"]):
            raise ValueError("synthetic world parameters differ from the saved snapshot")
    else:
        source = _verify_store_snapshots(db, run)
    result = compute(db, config, source)
    result["source"] = run["config"]["source"]
    if hashlib.sha256(canonical(result).encode()).hexdigest() != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced backtest differs from the saved run")
    return {"metrics": {k: run["metrics"][k] for k in ("output_sha256", "primary")}}


def latest_backtest(db: Path, *, real_only: bool = True, holdout_only: bool = False) -> dict | None:
    """Most recent complete signals.backtest run with its saved result, or None.

    Synthetic runs are excluded by default: they validate the engine, not the signal.
    """
    with connect(db) as connection:
        ids = [r[0] for r in connection.execute(
            "SELECT id FROM runs WHERE kind='signals.backtest' AND status='complete' "
            "ORDER BY created_at DESC")]
    for run_id in ids:
        run = registry.load_run(db, run_id)
        metrics = run["metrics"] or {}
        if real_only and metrics.get("synthetic", True):
            continue
        if holdout_only and not metrics.get("holdout_evaluated"):
            continue
        path = registry.resolve(db, run["artifacts"][0])
        return {"run": run, "result": json.loads(path.read_text(encoding="utf-8"))}
    return None
