"""Registry-recorded passes: ingest, transaction listing. Cluster runs are added in M4."""

from datetime import date
from pathlib import Path

from apex_mm.core import registry
from apex_mm.data import insider_store
from apex_mm.data.providers.edgar import FilingSource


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
