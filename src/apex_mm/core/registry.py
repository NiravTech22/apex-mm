"""Persist runs with content-addressed inputs and per-kind deterministic replay.

Stored artifact and snapshot paths are relative to the registry database's
directory (POSIX separators), so a copied artifacts directory reproduces on
another machine or OS. Runs saved before this change used absolute paths;
those are still read as-is.
"""

import hashlib
import importlib
import json
import os
import subprocess
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath

from apex_mm.core.db import connect
from apex_mm.data.providers.prices import CachedPriceProvider, CSVPriceProvider
from apex_mm.portfolio.holdings import read_holdings, value_holdings

# Modules that register reproducers for their run kinds when imported.
HANDLER_MODULES: tuple[str, ...] = (
    "apex_mm.signals.pipeline",
    "apex_mm.kalshi.scan",
    "apex_mm.signals.backtest_run",
    "apex_mm.portfolio.analytics_run",
    "apex_mm.signals.recommend",
    "apex_mm.signals.layer_study",
    "apex_mm.signals.l2_run",
    "apex_mm.portfolio.compare_run",
    "apex_mm.challenge.harness",
    "apex_mm.training.sim_study",
    "apex_mm.decision.decide",
    "apex_mm.market.study",
    "apex_mm.decision.backtest",
    "apex_mm.market.paper",
    "apex_mm.market.stress",
    "apex_mm.training.ppo_study",
)
REPRODUCERS: dict[str, Callable[[Path, dict], dict]] = {}


def reproducer(kind: str):
    def register(function):
        REPRODUCERS[kind] = function
        return function

    return register


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def portable(db: Path, path: Path) -> str:
    """Path relative to the registry directory, or absolute when no relative path exists."""
    try:
        relative = os.path.relpath(Path(path).resolve(), Path(db).resolve().parent)
    except ValueError:  # different Windows drives
        return str(Path(path).resolve())
    return PurePosixPath(*Path(relative).parts).as_posix()


def resolve(db: Path, stored: str) -> Path:
    path = Path(stored)
    return path if path.is_absolute() else Path(db).parent / Path(*PurePosixPath(stored).parts)


def snapshot(path: Path, directory: Path, db: Path) -> dict:
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    target = directory / (digest + path.suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() != content:
        raise ValueError("data snapshot content does not match its hash")
    if not target.exists():
        target.write_bytes(content)
    return {"sha256": digest, "path": portable(db, target)}


def start_run(
    db: Path, kind: str, config: dict, snapshots: dict, artifacts=(), run_id: str | None = None
) -> str:
    run_id = run_id or uuid.uuid4().hex
    with connect(db) as connection:
        connection.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                kind,
                datetime.now(UTC).isoformat(),
                git_commit(),
                json.dumps(config, sort_keys=True),
                "[]",
                json.dumps(snapshots, sort_keys=True),
                "running",
                None,
                json.dumps([portable(db, a) for a in artifacts]),
                None,
            ),
        )
    return run_id


def finish_run(db: Path, run_id: str, metrics: dict, snapshots: dict | None = None) -> None:
    with connect(db) as connection:
        connection.execute(
            "UPDATE runs SET status='complete', metrics=? WHERE id=?",
            (json.dumps(metrics, sort_keys=True), run_id),
        )
        if snapshots is not None:
            connection.execute(
                "UPDATE runs SET snapshots=? WHERE id=?",
                (json.dumps(snapshots, sort_keys=True), run_id),
            )


def fail_run(db: Path, run_id: str, error: str) -> None:
    with connect(db) as connection:
        connection.execute("UPDATE runs SET status='failed', error=? WHERE id=?", (error, run_id))


def valuation(config: dict, snapshots: dict, db: Path) -> tuple[list[dict], dict]:
    paths = {}
    for name, item in snapshots.items():
        path = resolve(db, item["path"])
        if not path.exists():
            raise ValueError(f"snapshot missing: {name} ({item['path']})")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"snapshot integrity failure: {name}")
        paths[name] = path
    holdings = read_holdings(paths["holdings"], config["mapping"])
    metrics = value_holdings(
        holdings,
        CachedPriceProvider(CSVPriceProvider(paths["prices"])),
        CachedPriceProvider(CSVPriceProvider(paths["fx"])),
        date.fromisoformat(config["as_of"]),
        config["base_currency"],
    )
    return holdings, metrics


def import_portfolio(
    db: Path,
    artifact_dir: Path,
    holdings: Path,
    prices: Path,
    fx: Path,
    as_of: date,
    base_currency="CAD",
    mapping=None,
) -> dict:
    config = {"as_of": as_of.isoformat(), "base_currency": base_currency, "mapping": mapping or {}}
    snapshots = {
        name: snapshot(path, artifact_dir / "snapshots", db)
        for name, path in {"holdings": holdings, "prices": prices, "fx": fx}.items()
    }
    run_id = uuid.uuid4().hex
    output = artifact_dir / run_id / "valuation.json"
    start_run(db, "portfolio.valuation", config, snapshots, [output], run_id)
    try:
        rows, metrics = valuation(config, snapshots, db)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        with connect(db) as connection:
            connection.execute(
                "INSERT INTO holdings_snapshots VALUES (?,?,?,?,?)",
                (
                    run_id,
                    config["as_of"],
                    base_currency,
                    snapshots["holdings"]["sha256"],
                    json.dumps(rows, sort_keys=True),
                ),
            )
        finish_run(db, run_id, metrics)
    except Exception as exc:
        fail_run(db, run_id, str(exc))
        raise
    return {"run_id": run_id, "metrics": metrics, "artifact": portable(db, output)}


@reproducer("portfolio.valuation")
def _reproduce_valuation(db: Path, run: dict) -> dict:
    _, metrics = valuation(run["config"], run["snapshots"], db)
    if metrics != run["metrics"]:
        raise ValueError("reproduction metrics differ from the saved run")
    return {"metrics": metrics}


def load_run(db: Path, run_id: str) -> dict:
    with connect(db) as connection:
        row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown run: {run_id}")
    run = dict(row)
    for field in ("config", "snapshots", "metrics", "artifacts", "seeds"):
        run[field] = json.loads(run[field]) if run[field] is not None else None
    return run


def reproduce(db: Path, run_id: str) -> dict:
    for module in HANDLER_MODULES:
        importlib.import_module(module)
    run = load_run(db, run_id)
    handler = REPRODUCERS.get(run["kind"])
    if handler is None:
        supported = ", ".join(sorted(REPRODUCERS))
        raise ValueError(f"run kind {run['kind']!r} has no reproducer (supported: {supported})")
    if run["status"] != "complete":
        raise ValueError(f"run {run_id} is {run['status']}, not complete")
    return {"run_id": run_id, "kind": run["kind"], "identical": True, **handler(Path(db), run)}
