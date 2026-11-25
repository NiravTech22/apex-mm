"""Holdings snapshots from CSV or the read-only SnapTrade positions pull; one table for both.

Either source becomes a canonical holdings CSV (`symbol,quantity,cost_basis,
currency,account_type`), is validated by `read_holdings`, copied into the
content-addressed snapshot store, and written to `holdings_snapshots` under a
`portfolio.snapshot` run. Nothing here can place or change orders.
"""

import csv
import io
import json
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path

from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.portfolio.holdings import ACCOUNTS, read_holdings

ACCOUNT_TYPES = {name.upper(): name for name in ACCOUNTS}
SUPPORTED_KINDS = {"stock", "etf", "adr", "preferred_stock", "cef", None}


def account_type(raw: str | None) -> str:
    text = (raw or "").upper()
    for key, name in ACCOUNT_TYPES.items():
        if key != "OTHER" and key in text.split() + [text]:
            return name
    if any(word in text for word in ("MARGIN", "CASH", "NON-REGISTERED", "INDIVIDUAL")):
        return "taxable"
    return "other"


def rows_from_positions(positions: list[dict], account_kind: str) -> tuple[list[dict], list[str]]:
    """Canonical holdings rows plus reasons for any position that was skipped."""
    rows, skipped = [], []
    for p in positions:
        label = p.get("symbol") or "?"
        if p.get("cash_equivalent"):
            skipped.append(f"{label}: cash equivalent")
            continue
        if p.get("kind") not in SUPPORTED_KINDS:
            skipped.append(f"{label}: unsupported instrument kind {p.get('kind')}")
            continue
        if p.get("currency") not in ("CAD", "USD"):
            skipped.append(f"{label}: unsupported currency {p.get('currency')}")
            continue
        units = Decimal(str(p.get("units") or 0))
        if units <= 0:
            skipped.append(f"{label}: non-positive units (short or empty position)")
            continue
        unit_cost = Decimal(str(p["unit_cost"])) if p.get("unit_cost") is not None else Decimal(0)
        rows.append({"symbol": label.upper(), "quantity": str(units),
                     "cost_basis": str(units * unit_cost), "currency": p["currency"],
                     "account_type": account_kind})
    return rows, skipped


def write_csv(rows: list[dict]) -> bytes:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, ["symbol", "quantity", "cost_basis", "currency",
                                     "account_type"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def record_snapshot(db: Path, holdings_csv: Path, as_of: date, base_currency: str,
                    source: dict, mapping: dict | None = None) -> dict:
    db = Path(db)
    rows = read_holdings(holdings_csv, mapping)
    copied = registry.snapshot(holdings_csv, db.parent / "snapshots", db)
    run_id = uuid.uuid4().hex
    config = {"as_of": as_of.isoformat(), "base_currency": base_currency, "source": source,
              "mapping": mapping or {}}
    registry.start_run(db, "portfolio.snapshot", config, {"holdings": copied}, [], run_id)
    with connect(db) as connection:
        connection.execute("INSERT INTO holdings_snapshots VALUES (?,?,?,?,?)",
                           (run_id, as_of.isoformat(), base_currency, copied["sha256"],
                            json.dumps(rows, sort_keys=True)))
    registry.finish_run(db, run_id, {"positions": len(rows)})
    return {"snapshot_id": run_id, "positions": len(rows), "holdings": copied}


def snapshot_from_snaptrade(db: Path, client, accounts: list[tuple[str, str]], as_of: date,
                            base_currency: str, scratch: Path) -> dict:
    """Pull positions for the given (account id, raw type) pairs and record one snapshot."""
    from apex_mm.accounts.providers import positions

    rows, skipped, freshness = [], [], {}
    for account_id, raw_type in accounts:
        found, as_of_text = positions(client, account_id)
        kept, dropped = rows_from_positions(found, account_type(raw_type))
        rows += kept
        skipped += [f"account …{account_id[-4:]}: {reason}" for reason in dropped]
        freshness[account_id[-4:]] = as_of_text
    if not rows:
        raise ValueError("SnapTrade returned no supported long positions")
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / "snaptrade-holdings.csv"
    path.write_bytes(write_csv(rows))
    result = record_snapshot(db, path, as_of, base_currency,
                             {"kind": "snaptrade", "accounts": len(accounts),
                              "data_freshness": freshness})
    return {**result, "skipped": skipped}
