"""Registry-recorded passes: ingest, transaction listing and cluster detection."""

import hashlib
import json
import uuid
from datetime import date
from pathlib import Path

from apex_mm.core import registry
from apex_mm.data import insider_store
from apex_mm.data.providers.edgar import FilingSource
from apex_mm.signals.form4_parser import EASTERN


def run_ingest(db: Path, source: FilingSource, since: date, description: dict) -> dict:
    config = {"since": since.isoformat(), **description}
    before = insider_store.content_hash(db)
    run_id = registry.start_run(db, "edgar.ingest", config, {"insider_store_before": before})
    try:
        report = insider_store.ingest(db, source.filings(since))
        after = insider_store.content_hash(db)
        metrics = {"ingest": report.as_dict(), "store": insider_store.counts(db)}
        registry.finish_run(
            db, run_id, metrics,
            {"insider_store_before": before, "insider_store_after": after},
        )
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "insider_store_sha256": after, **metrics}


def transactions(db: Path, ticker: str) -> list[dict]:
    """Every stored transaction for an issuer ticker, with classification flags."""
    ticker = ticker.strip().upper()
    with insider_store.open_store(db) as connection:
        ciks = [r[0] for r in connection.execute(
            "SELECT cik FROM issuers WHERE ticker=? UNION SELECT cik FROM ticker_map WHERE ticker=?",
            (ticker, ticker),
        )]
        if not ciks:
            return []
        marks = ",".join("?" * len(ciks))
        rows = connection.execute(
            f"""SELECT f.accession, f.form_type, f.issuer_cik, f.issuer_ticker, f.accepted_at,
                f.filed_date, f.aff10b5one, s.superseded_by, o.owner_cik, o.owner_name,
                o.officer_title, o.is_director, o.is_officer, o.is_ten_percent,
                (SELECT count(*) FROM filing_owners x WHERE x.accession=f.accession) AS owners,
                t.seq, t.table_kind, t.code, t.acquired_disposed, t.transaction_date, t.shares,
                t.price, t.value, t.shares_after, t.direct_indirect, t.footnote_10b5_1,
                EXISTS (SELECT 1 FROM real_buys r WHERE r.accession=t.accession AND r.seq=t.seq)
                  AS real_buy
            FROM insider_transactions t JOIN filings f USING (accession)
            JOIN filing_owners o ON o.accession=f.accession AND o.position=0
            LEFT JOIN superseded_filings s ON s.accession=f.accession
            WHERE f.issuer_cik IN ({marks})
            ORDER BY f.accepted_at IS NULL, f.accepted_at, f.accession, t.seq""",
            ciks,
        ).fetchall()
    return [dict(r) for r in rows]


def load_settings(path: Path | None) -> dict:
    """Merge `configs/signals.yaml`-style settings over the built-in defaults."""
    from apex_mm.core.config import load_config
    from apex_mm.signals.clusters import DEFAULT_SETTINGS

    loaded = load_config(path)
    merged = {key: dict(value) for key, value in DEFAULT_SETTINGS.items()}
    for key, value in loaded.items():
        merged[key] = {**merged.get(key, {}), **value} if isinstance(value, dict) else value
    if "scoring" not in merged:
        raise ValueError("signal settings need a scoring section (see configs/signals.yaml)")
    return merged


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def compute_clusters(db: Path, settings: dict, as_of: str, liquidity_path: Path | None) -> list:
    from apex_mm.signals.clusters import detect_clusters, parse_as_of
    from apex_mm.signals.scoring import load_liquidity

    moment = parse_as_of(as_of)
    liquidity = load_liquidity(liquidity_path, moment.astimezone(EASTERN).date())
    with insider_store.open_store(db) as connection:
        return detect_clusters(connection, moment, settings, liquidity)


def run_clusters(db: Path, settings: dict, as_of: str, liquidity: Path | None = None) -> dict:
    """Detect clusters, record the run, and save the output for `apex-mm reproduce`."""
    snapshots = {"insider_store": {"sha256": insider_store.content_hash(db)}}
    if liquidity is not None:
        snapshots["liquidity"] = registry.snapshot(liquidity, Path(db).parent / "snapshots", db)
    config = {"as_of": as_of, "settings": settings}
    run_id = uuid.uuid4().hex
    output = Path(db).parent / "runs" / run_id / "clusters.json"
    registry.start_run(db, "signals.clusters", config, snapshots, [output], run_id)
    try:
        clusters = compute_clusters(db, settings, as_of, liquidity)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(clusters, indent=2, sort_keys=True), encoding="utf-8")
        metrics = {
            "clusters": len(clusters),
            "output_sha256": hashlib.sha256(canonical(clusters).encode()).hexdigest(),
        }
        registry.finish_run(db, run_id, metrics)
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, **metrics, "artifact": registry.portable(db, output),
            "result": clusters}


@registry.reproducer("signals.clusters")
def _reproduce_clusters(db: Path, run: dict) -> dict:
    saved = run["snapshots"]["insider_store"]["sha256"]
    current = insider_store.content_hash(db)
    if current != saved:
        raise ValueError(
            f"insider store snapshot changed since run: saved {saved}, current {current}"
        )
    liquidity = None
    if "liquidity" in run["snapshots"]:
        item = run["snapshots"]["liquidity"]
        liquidity = registry.resolve(db, item["path"])
        if hashlib.sha256(liquidity.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("snapshot integrity failure: liquidity")
    clusters = compute_clusters(db, run["config"]["settings"], run["config"]["as_of"], liquidity)
    digest = hashlib.sha256(canonical(clusters).encode()).hexdigest()
    if digest != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced clusters differ from the saved run")
    stored = registry.resolve(db, run["artifacts"][0])
    if json.loads(stored.read_text(encoding="utf-8")) != clusters:
        raise ValueError("saved cluster artifact differs from the reproduction")
    return {"metrics": run["metrics"]}
