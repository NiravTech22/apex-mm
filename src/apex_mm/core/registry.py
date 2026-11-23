"""Persist runs with content-addressed inputs and deterministic valuation replay."""

import hashlib
import json
import subprocess
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

from apex_mm.core.db import connect
from apex_mm.data.providers.prices import CachedPriceProvider, CSVPriceProvider
from apex_mm.portfolio.holdings import read_holdings, value_holdings


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def snapshot(path: Path, directory: Path) -> dict:
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    target = directory / (digest + path.suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() != content:
        raise ValueError("data snapshot content does not match its hash")
    if not target.exists():
        target.write_bytes(content)
    return {"sha256": digest, "path": str(target.resolve())}


def valuation(config: dict, snapshots: dict) -> tuple[list[dict], dict]:
    paths = {}
    for name, item in snapshots.items():
        path = Path(item["path"])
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
    run_id = uuid.uuid4().hex
    config = {"as_of": as_of.isoformat(), "base_currency": base_currency, "mapping": mapping or {}}
    snapshots = {
        name: snapshot(path, artifact_dir / "snapshots")
        for name, path in {"holdings": holdings, "prices": prices, "fx": fx}.items()
    }
    output = artifact_dir / run_id / "valuation.json"
    with connect(db) as connection:
        connection.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                "portfolio.valuation",
                datetime.now(UTC).isoformat(),
                git_commit(),
                json.dumps(config, sort_keys=True),
                "[]",
                json.dumps(snapshots, sort_keys=True),
                "running",
                None,
                json.dumps([str(output.resolve())]),
                None,
            ),
        )
    try:
        rows, metrics = valuation(config, snapshots)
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
            connection.execute(
                "UPDATE runs SET status='complete', metrics=? WHERE id=?",
                (json.dumps(metrics, sort_keys=True), run_id),
            )
    except Exception as exc:
        with connect(db) as connection:
            connection.execute(
                "UPDATE runs SET status='failed', error=? WHERE id=?", (str(exc), run_id)
            )
        raise
    return {"run_id": run_id, "metrics": metrics, "artifact": str(output)}


def reproduce(db: Path, run_id: str) -> dict:
    with connect(db) as connection:
        row = connection.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown run: {run_id}")
    if row["kind"] != "portfolio.valuation" or row["status"] != "complete":
        raise ValueError("only completed portfolio valuation runs can currently be reproduced")
    _, metrics = valuation(json.loads(row["config"]), json.loads(row["snapshots"]))
    if metrics != json.loads(row["metrics"]):
        raise ValueError("reproduction metrics differ from the saved run")
    return {"run_id": run_id, "identical": True, "metrics": metrics}
