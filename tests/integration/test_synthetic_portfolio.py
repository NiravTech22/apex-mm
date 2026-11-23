"""Synthetic CSV-to-SQLite valuation and reproduction with analytic ground truth."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from apex_mm.core.db import connect
from apex_mm.core.registry import import_portfolio, reproduce
from apex_mm.data.providers.prices import CachedPriceProvider, CSVPriceProvider
from apex_mm.portfolio.holdings import read_holdings, value_holdings

FIXTURES = Path(__file__).parents[1] / "fixtures" / "synthetic"


def test_valuation_and_snapshot_reproduction(tmp_path):
    db = tmp_path / "apex.sqlite"
    result = import_portfolio(
        db,
        tmp_path / "runs",
        FIXTURES / "synthetic_holdings.csv",
        FIXTURES / "synthetic_prices.csv",
        FIXTURES / "synthetic_fx.csv",
        date(2026, 1, 2),
    )
    # 3*30.01 + 2.5*20.02*1.35 = 157.5975, rounded only at the total.
    assert result["metrics"]["value"] == "157.60"
    assert reproduce(db, result["run_id"])["identical"]
    with connect(db) as connection:
        row = connection.execute("SELECT * FROM runs").fetchone()
        assert row["status"] == "complete"
        assert connection.execute("SELECT count(*) FROM holdings_snapshots").fetchone()[0] == 1
    snapshots = json.loads(row["snapshots"])
    Path(snapshots["prices"]["path"]).write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        reproduce(db, result["run_id"])


def test_prices_reject_future_and_stale():
    provider = CachedPriceProvider(CSVPriceProvider(FIXTURES / "synthetic_prices.csv"))
    assert provider.price("SYNUS", "USD", date(2026, 1, 2)) == Decimal("20.02")
    with pytest.raises(ValueError, match="no price"):
        provider.price("SYNUS", "USD", date(2026, 1, 1))
    with pytest.raises(ValueError, match="stale"):
        provider.price("SYNUS", "USD", date(2026, 2, 1))


def test_column_mapping_and_invalid_holdings(tmp_path):
    source = tmp_path / "synthetic_broker.csv"
    source.write_text("ticker,quantity,cost_basis,currency,account_type\nSYNCA,3,75,CAD,TFSA\n")
    rows = read_holdings(source, {"symbol": "ticker"})
    prices = CSVPriceProvider(FIXTURES / "synthetic_prices.csv")
    assert value_holdings(rows, prices, prices, date(2026, 1, 2))["value"] == "90.03"
    source.write_text("ticker,quantity,cost_basis,currency,account_type\nSYNCA,-3,75,CAD,TFSA\n")
    with pytest.raises(ValueError, match="nonnegative"):
        read_holdings(source, {"symbol": "ticker"})
