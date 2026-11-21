import json
from decimal import Decimal
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
import urllib3

from apex_mm.accounts.files import read_csv
from apex_mm.accounts.midpoint import analyze, totals
from apex_mm.accounts.providers import (
    ProviderError,
    accounts,
    alpaca_quotes,
    orders,
    personal_client,
    portal,
)

FILL = {
    "id": "1",
    "symbol": "SHOP",
    "listing": "XTSE",
    "currency": "CAD",
    "price": "100.20",
    "quantity": "1.25",
    "executed_at": "2026-03-02T10:00:00.000000001-05:00",
    "side": "buy",
}
QUOTE = {
    "symbol": "SHOP",
    "listing": "XTSE",
    "currency": "CAD",
    "bid": "99.90",
    "ask": "100.10",
    "quoted_at": "2026-03-02T15:00:00Z",
    "feed": "test fixture",
}


def test_timing_and_weighted_cost():
    fills = [FILL, FILL | {"id": "2", "side": "sell", "price": "100.10", "quantity": "2.5"}]
    rows = analyze(fills, [QUOTE | {"quoted_at": FILL["executed_at"], "ask": "500"}, QUOTE])
    assert rows[0]["age_ms"] == 0.000001
    assert rows[0]["cost_bps"] == 20
    assert rows[0]["gross_cost"] == Decimal(".25")
    assert totals(rows)[0]["weighted_cost_bps"] == 0


@pytest.mark.parametrize(
    "change,status",
    [
        ({"currency": "USD"}, "no earlier quote"),
        ({"listing": "XNAS"}, "no earlier quote"),
        ({"executed_at": "2026-03-02"}, "timestamp needs"),
        ({"executed_at": None}, "timestamp needs"),
        ({"executed_at": "2026-03-02T15:00:02Z"}, "stale"),
        ({"side": "option"}, "unsupported"),
        ({"quantity": "0"}, "positive"),
        ({"price": "NaN"}, "positive"),
    ],
)
def test_unmatched(change, status):
    r = analyze([FILL | change], [QUOTE])[0]
    assert status in r["status"] and not totals([r])


@pytest.mark.parametrize("bad", [{"bid": "0"}, {"bid": "101"}, {"ask": "NaN"}])
def test_bad_latest_never_uses_old_quote(bad):
    old = QUOTE | {"quoted_at": "2026-03-02T14:59:59.99Z"}
    assert analyze([FILL], [old, QUOTE | bad])[0]["status"] == "invalid or ambiguous quote"


def test_ambiguous_or_mixed_data():
    assert "ambiguous" in analyze([FILL], [QUOTE, QUOTE | {"ask": "100.20"}])[0]["status"]
    with pytest.raises(ValueError, match="single benchmark"):
        analyze([FILL], [QUOTE, QUOTE | {"feed": "other"}])
    with pytest.raises(ValueError, match="unique"):
        analyze([FILL, FILL], [QUOTE])
    with pytest.raises(ValueError, match="missing CSV"):
        read_csv(b"symbol,price\nAAPL,12\n")


def test_snaptrade_signed_wire_contract(monkeypatch):
    client = personal_client("fixture", "fixture-key")
    account = "00000000-0000-4000-8000-000000000001"
    returned = {
        "brokerage_order_id": "x",
        "time_executed": FILL["executed_at"],
        "filled_quantity": "1.25",
        "execution_price": "100.20",
        "priced_in": {"kind": "cash", "code": "CAD"},
        "legs": [
            {
                "action": "BUY",
                "instrument": {
                    "kind": "stock",
                    "raw_symbol": "SHOP",
                    "currency": "CAD",
                    "exchange": "XTSE",
                },
            }
        ],
    }

    def request(method, url, **kwargs):
        path = urlsplit(url).path
        assert "signature" in {k.lower() for k in kwargs["headers"]}
        if path.endswith("/login"):
            assert method == "POST" and json.loads(kwargs["body"])["connectionType"] == "read"
            body = {"redirectURI": "https://connect.snaptrade.com/test"}
        elif path.endswith("/accounts"):
            assert method == "GET"
            body = [{"id": account, "institution_name": "Test brokerage"}]
        else:
            assert method == "GET" and path.endswith(f"/accounts/{account}/orders/all")
            assert parse_qs(urlsplit(url).query)["days"] == ["7"]
            body = {
                "results": [returned, returned | {"brokerage_order_id": "y", "priced_in": None}],
                "data_freshness": {"as_of": "2026-03-02T16:00:00Z"},
            }
        return urllib3.HTTPResponse(
            body=json.dumps(body).encode(), status=200, headers={"content-type": "application/json"}
        )

    monkeypatch.setattr(urllib3.PoolManager, "request", lambda self, *a, **kw: request(*a, **kw))
    assert portal(client).startswith("https://")
    assert accounts(client)[0][0] == account
    rows, as_of = orders(client, account, 7)
    assert as_of and rows[0]["executed_at"] == FILL["executed_at"]
    report = analyze(rows, [QUOTE])
    assert totals(report)[0]["basis"] == "order average"
    assert report[0]["cost_bps"] == 20 and "currency" in report[1]["status"]


def test_us_feed_scope_and_bounds(monkeypatch):
    calls = []

    def get(self, url, params, **kwargs):
        calls.append(params)
        assert params["feed"] == "iex" and params["sort"] == "desc" and params["asof"] == "-"
        assert pd.Timestamp(params["end"]) < pd.Timestamp(FILL["executed_at"])

        class Response:
            status_code = 200

            def json(self):
                return {"quotes": {"SHOP": [{"t": QUOTE["quoted_at"], "bp": 99.9, "ap": 100.1}]}}

        return Response()

    monkeypatch.setattr("requests.Session.get", get)
    us = FILL | {"currency": "USD", "listing": "XNYS"}
    quotes = alpaca_quotes([FILL, us, us], "test", "test", "iex", 1000)
    assert len(calls) == 1 and quotes[0]["feed"] == "Alpaca IEX"
    assert analyze([us], quotes)[0]["midpoint"] == 100
    with pytest.raises(ValueError):
        alpaca_quotes([], "x", "y", "unknown", 1000)


def test_api_error_redaction(monkeypatch):
    def denied(self, *args, **kwargs):
        return urllib3.HTTPResponse(
            body=b'{"secret":"sensitive message"}',
            status=403,
            headers={"content-type": "application/json"},
        )

    monkeypatch.setattr(urllib3.PoolManager, "request", denied)
    with pytest.raises(ProviderError, match="403") as err:
        accounts(personal_client("fixture", "fixture-key"))
    assert "sensitive" not in str(err.value)


def test_tsx_prior_completed_second_and_currency(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from apex_mm.accounts.tsx import tsx_quotes

    calls = []

    class LocalSession:
        async def connectAsync(self, host, port, **opts):
            assert host == "127.0.0.1" and opts["readonly"] and opts["fetchFields"].value == 0

        async def reqHistoricalTicksAsync(
            self, contract, start, end, number, kind, rth, ignore_size
        ):
            assert (contract.exchange, contract.currency, kind) == ("TSE", "CAD", "BID_ASK")
            calls.append(end)
            return [SimpleNamespace(time=end, priceBid=99.9, priceAsk=100.1, sizeBid=1, sizeAsk=1)]

        def disconnect(self):
            pass

    monkeypatch.setattr("apex_mm.accounts.tsx.IB", LocalSession)
    next_fill = FILL | {"id": "2", "executed_at": "2026-03-02T15:00:01.4Z"}
    quotes = asyncio.run(tsx_quotes([FILL, FILL, next_fill, FILL | {"listing": "XNYS"}], 7497, 73))
    assert len(calls) == 2
    rows = analyze([FILL, next_fill], quotes, 2000, whole_second_quotes=True)
    assert rows[0]["quoted_at"].endswith("14:59:59+00:00")
    assert rows[1]["age_ms"] == 1400
    assert all(row["status"] == "matched" for row in rows)


def test_tsx_entitlement_error_disconnects(monkeypatch):
    import asyncio

    from ib_async import RequestError

    from apex_mm.accounts.tsx import tsx_quotes

    class Denied:
        closed = False

        async def connectAsync(self, *args, **kwargs):
            pass

        async def reqHistoricalTicksAsync(self, *args):
            raise RequestError(1, 162, "account data")

        def disconnect(self):
            self.closed = True

    session = Denied()
    monkeypatch.setattr("apex_mm.accounts.tsx.IB", lambda: session)
    with pytest.raises(ProviderError, match="162"):
        asyncio.run(tsx_quotes([FILL], 7497, 73))
    assert session.closed
