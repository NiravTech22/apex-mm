"""SQLite store for Form 4 filings: migrations, idempotent ingest, quarantine, amendments.

All raw transaction rows are kept. "Real buy" is a view, never a deletion.
Ingest is idempotent on the accession number; re-ingesting is a no-op except
that a filing first loaded without an acceptance time can gain one later.
"""

import hashlib
import json
import logging
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from apex_mm.core.db import connect
from apex_mm.signals.form4_parser import Filing, Quarantined

log = logging.getLogger("apex_mm.edgar")

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
CREATE TABLE issuers (
 cik TEXT PRIMARY KEY, name TEXT, ticker TEXT, last_accepted_at TEXT
);
CREATE TABLE owners (cik TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE filings (
 accession TEXT PRIMARY KEY, form_type TEXT NOT NULL CHECK (form_type IN ('4','4/A')),
 issuer_cik TEXT NOT NULL REFERENCES issuers(cik), issuer_name TEXT, issuer_ticker TEXT,
 period_of_report TEXT, accepted_at TEXT, filed_date TEXT, date_of_original_submission TEXT,
 aff10b5one INTEGER, amends_accession TEXT REFERENCES filings(accession), remarks TEXT,
 source TEXT NOT NULL, document_sha256 TEXT NOT NULL, ingested_at TEXT NOT NULL
);
CREATE INDEX filings_issuer_accepted ON filings(issuer_cik, accepted_at);
CREATE TABLE filing_owners (
 accession TEXT NOT NULL REFERENCES filings(accession), position INTEGER NOT NULL,
 owner_cik TEXT NOT NULL REFERENCES owners(cik), owner_name TEXT NOT NULL,
 is_director INTEGER NOT NULL, is_officer INTEGER NOT NULL, is_ten_percent INTEGER NOT NULL,
 is_other INTEGER NOT NULL, officer_title TEXT, other_text TEXT,
 PRIMARY KEY (accession, owner_cik), UNIQUE (accession, position)
);
CREATE TABLE insider_transactions (
 accession TEXT NOT NULL REFERENCES filings(accession), seq INTEGER NOT NULL,
 table_kind TEXT NOT NULL CHECK (table_kind IN ('non_derivative','derivative')),
 security_title TEXT, transaction_date TEXT, deemed_execution_date TEXT, form_type TEXT,
 code TEXT NOT NULL, equity_swap INTEGER, acquired_disposed TEXT, shares TEXT, price TEXT,
 value TEXT, shares_after TEXT, direct_indirect TEXT, nature_of_ownership TEXT,
 conversion_price TEXT, exercise_date TEXT, expiration_date TEXT, underlying_title TEXT,
 underlying_shares TEXT, footnote_ids TEXT NOT NULL, footnote_10b5_1 INTEGER NOT NULL,
 PRIMARY KEY (accession, seq)
);
CREATE TABLE footnotes (
 accession TEXT NOT NULL REFERENCES filings(accession), footnote_id TEXT NOT NULL,
 text TEXT NOT NULL, PRIMARY KEY (accession, footnote_id)
);
CREATE TABLE quarantine (
 id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, reference TEXT NOT NULL,
 reason TEXT NOT NULL, document_sha256 TEXT NOT NULL, quarantined_at TEXT NOT NULL,
 UNIQUE (source, reference, document_sha256)
);
CREATE TABLE ticker_map (
 cik TEXT NOT NULL, ticker TEXT NOT NULL, title TEXT, source TEXT NOT NULL,
 retrieved_at TEXT NOT NULL, PRIMARY KEY (cik, ticker)
);
CREATE VIEW superseded_filings AS
 SELECT amends_accession AS accession, accession AS superseded_by, accepted_at AS superseded_at
 FROM filings WHERE amends_accession IS NOT NULL;
CREATE VIEW real_buys AS
 SELECT t.*, f.issuer_cik, f.issuer_ticker, f.accepted_at
 FROM insider_transactions t JOIN filings f USING (accession)
 WHERE t.table_kind = 'non_derivative' AND t.code = 'P' AND t.acquired_disposed = 'A'
   AND COALESCE(f.aff10b5one, 0) = 0 AND t.footnote_10b5_1 = 0
   AND f.accession NOT IN (SELECT accession FROM superseded_filings);
""",
    ),
]

# Tables that define the signal-visible content; ingest bookkeeping columns are excluded.
CONTENT_TABLES = {
    "issuers": ("cik", "cik, name, ticker, last_accepted_at"),
    "owners": ("cik", "cik, name"),
    "filings": (
        "accession",
        (
            "accession, form_type, issuer_cik, issuer_name, issuer_ticker, period_of_report, "
            "accepted_at, filed_date, date_of_original_submission, aff10b5one, "
            "amends_accession, remarks, document_sha256"
        ),
    ),
    "filing_owners": ("accession, position", "*"),
    "insider_transactions": ("accession, seq", "*"),
    "footnotes": ("accession, footnote_id", "*"),
    "ticker_map": ("cik, ticker", "cik, ticker, title, source"),
}


def migrate(connection: sqlite3.Connection) -> int:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT)"
    )
    applied = {r[0] for r in connection.execute("SELECT version FROM schema_migrations")}
    for version, script in MIGRATIONS:
        if version in applied:
            continue
        for statement in filter(str.strip, script.split(";\n")):
            connection.execute(statement)
        connection.execute(
            "INSERT INTO schema_migrations VALUES (?, ?)", (version, datetime.now(UTC).isoformat())
        )
    return max(v for v, _ in MIGRATIONS)


@contextmanager
def open_store(db: Path):
    with connect(db) as connection:
        migrate(connection)
        yield connection


@dataclass
class IngestReport:
    filings_inserted: int = 0
    filings_duplicate: int = 0
    acceptance_backfilled: int = 0
    transactions_inserted: int = 0
    owners_linked: int = 0
    quarantined: int = 0
    amendments_linked: int = 0
    quarantine_reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _text(value) -> str | None:
    return None if value is None else str(value)


def _flag(value) -> int | None:
    return None if value is None else int(bool(value))


def quarantine(connection, item: Quarantined, report: IngestReport) -> None:
    log.warning("quarantined %s from %s: %s", item.reference, item.source, item.reason)
    connection.execute(
        "INSERT OR IGNORE INTO quarantine (source, reference, reason, document_sha256, "
        "quarantined_at) VALUES (?,?,?,?,?)",
        (item.source, item.reference, item.reason, item.document_sha256,
         datetime.now(UTC).isoformat()),
    )
    report.quarantined += 1
    report.quarantine_reasons.append(f"{item.reference}: {item.reason}")


def _insert(connection, filing: Filing, report: IngestReport) -> None:
    accepted = filing.accepted_at_text
    connection.execute(
        "INSERT INTO issuers (cik, name, ticker, last_accepted_at) VALUES (?,?,?,?) "
        "ON CONFLICT(cik) DO UPDATE SET name=excluded.name, ticker=excluded.ticker, "
        "last_accepted_at=excluded.last_accepted_at "
        "WHERE excluded.last_accepted_at IS NOT NULL AND (issuers.last_accepted_at IS NULL "
        "OR excluded.last_accepted_at > issuers.last_accepted_at)",
        (filing.issuer_cik, filing.issuer_name, filing.issuer_ticker, accepted),
    )
    connection.execute(
        "INSERT INTO filings (accession, form_type, issuer_cik, issuer_name, issuer_ticker, "
        "period_of_report, accepted_at, filed_date, date_of_original_submission, aff10b5one, "
        "amends_accession, remarks, source, document_sha256, ingested_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,NULL,?,?,?,?)",
        (
            filing.accession, filing.form_type, filing.issuer_cik, filing.issuer_name,
            filing.issuer_ticker, filing.period_of_report, accepted, filing.filed_date,
            filing.date_of_original_submission, _flag(filing.aff10b5one), filing.remarks,
            filing.source, filing.document_sha256, datetime.now(UTC).isoformat(),
        ),
    )
    for position, owner in enumerate(filing.owners):
        connection.execute(
            "INSERT INTO owners (cik, name) VALUES (?, ?) ON CONFLICT(cik) DO NOTHING",
            (owner.cik, owner.name),
        )
        connection.execute(
            "INSERT INTO filing_owners VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                filing.accession, position, owner.cik, owner.name, int(owner.is_director),
                int(owner.is_officer), int(owner.is_ten_percent), int(owner.is_other),
                owner.officer_title, owner.other_text,
            ),
        )
        report.owners_linked += 1
    for t in filing.transactions:
        connection.execute(
            "INSERT INTO insider_transactions VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                filing.accession, t.seq, t.table, t.security_title, t.transaction_date,
                t.deemed_execution_date, t.form_type, t.code, _flag(t.equity_swap),
                t.acquired_disposed, _text(t.shares), _text(t.price), _text(t.value),
                _text(t.shares_after), t.direct_indirect, t.nature_of_ownership,
                _text(t.conversion_price), t.exercise_date, t.expiration_date,
                t.underlying_title, _text(t.underlying_shares), json.dumps(list(t.footnote_ids)),
                int(t.footnote_10b5_1),
            ),
        )
        report.transactions_inserted += 1
    for footnote_id, text in sorted(filing.footnotes.items()):
        connection.execute(
            "INSERT INTO footnotes VALUES (?,?,?)", (filing.accession, footnote_id, text)
        )
    report.filings_inserted += 1


def ingest(db: Path, items: Iterable[Filing | Quarantined]) -> IngestReport:
    """Store parsed filings. Each filing commits atomically; a bad one never aborts the batch."""
    report = IngestReport()
    with open_store(db) as connection:
        for item in items:
            if isinstance(item, Quarantined):
                with connection:
                    quarantine(connection, item, report)
                continue
            existing = connection.execute(
                "SELECT accepted_at FROM filings WHERE accession=?", (item.accession,)
            ).fetchone()
            if existing is not None:
                if existing["accepted_at"] is None and item.accepted_at is not None:
                    with connection:
                        connection.execute(
                            "UPDATE filings SET accepted_at=? WHERE accession=?",
                            (item.accepted_at_text, item.accession),
                        )
                    report.acceptance_backfilled += 1
                else:
                    report.filings_duplicate += 1
                continue
            try:
                with connection:
                    _insert(connection, item, report)
            except (sqlite3.IntegrityError, ValueError) as exc:
                with connection:
                    quarantine(
                        connection,
                        Quarantined(item.source, item.accession, f"storage rejected: {exc}",
                                    item.document_sha256),
                        report,
                    )
        with connection:
            report.amendments_linked = resolve_amendments(connection)
    return report


def resolve_amendments(connection) -> int:
    """Link each 4/A to the filing it supersedes.

    The superseded filing is the latest earlier-accepted filing for the same
    issuer, primary reporting owner and period of report. Both timestamps must
    be known; otherwise the link stays pending.
    """
    pending = connection.execute(
        "SELECT f.accession, f.issuer_cik, f.period_of_report, f.accepted_at, o.owner_cik "
        "FROM filings f JOIN filing_owners o ON o.accession=f.accession AND o.position=0 "
        "WHERE f.form_type='4/A' AND f.amends_accession IS NULL AND f.accepted_at IS NOT NULL"
    ).fetchall()
    linked = 0
    for row in pending:
        original = connection.execute(
            "SELECT f.accession FROM filings f "
            "JOIN filing_owners o ON o.accession=f.accession AND o.position=0 "
            "WHERE f.issuer_cik=? AND o.owner_cik=? AND f.period_of_report IS ? "
            "AND f.accepted_at IS NOT NULL AND f.accepted_at < ? AND f.accession <> ? "
            "ORDER BY f.accepted_at DESC, f.accession DESC LIMIT 1",
            (row["issuer_cik"], row["owner_cik"], row["period_of_report"], row["accepted_at"],
             row["accession"]),
        ).fetchone()
        if original is not None:
            connection.execute(
                "UPDATE filings SET amends_accession=? WHERE accession=?",
                (original["accession"], row["accession"]),
            )
            linked += 1
    return linked


def content_hash(db: Path) -> str:
    """SHA-256 over the signal-visible store content in primary-key order."""
    digest = hashlib.sha256()
    with open_store(db) as connection:
        for table, (order, columns) in CONTENT_TABLES.items():
            digest.update(f"\n#{table}\n".encode())
            for row in connection.execute(f"SELECT {columns} FROM {table} ORDER BY {order}"):
                digest.update(json.dumps(list(row), separators=(",", ":")).encode() + b"\n")
    return digest.hexdigest()


def counts(db: Path) -> dict:
    with open_store(db) as connection:
        tables = ("issuers", "owners", "filings", "filing_owners", "insider_transactions",
                  "footnotes", "quarantine", "ticker_map")
        result = {t: connection.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
        result["real_buys"] = connection.execute("SELECT count(*) FROM real_buys").fetchone()[0]
        result["undated_filings"] = connection.execute(
            "SELECT count(*) FROM filings WHERE accepted_at IS NULL"
        ).fetchone()[0]
    return result


def store_ticker_map(db: Path, rows: Iterable[tuple[str, str, str | None]], source: str) -> int:
    retrieved = datetime.now(UTC).isoformat()
    with open_store(db) as connection:
        before = connection.total_changes
        connection.executemany(
            "INSERT INTO ticker_map VALUES (?,?,?,?,?) ON CONFLICT(cik, ticker) DO UPDATE SET "
            "title=excluded.title, source=excluded.source",
            [(cik, ticker, title, source, retrieved) for cik, ticker, title in rows],
        )
        return connection.total_changes - before
