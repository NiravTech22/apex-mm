"""Read-only brokerage and historical equity quote adapters."""

from urllib.parse import urlparse

import pandas as pd
import requests
from snaptrade_client import OpenApiException, SnapTrade, SnapTradeAuth
from urllib3.exceptions import HTTPError

from apex_mm.accounts.midpoint import instrument, timestamp


class ProviderError(RuntimeError):
    pass


def personal_client(client_id: str, consumer_key: str) -> SnapTrade:
    return SnapTrade(
        auth=SnapTradeAuth.personal_api_key(client_id=client_id, consumer_key=consumer_key)
    )


def _request(method, **kwargs):
    try:
        # Read raw JSON to preserve execution timestamp precision in the SDK response.
        return method(timeout=25, **kwargs).response.json()
    except (OpenApiException, HTTPError, ValueError, OSError) as exc:
        code = getattr(exc, "status", None)
        raise ProviderError(
            f"SnapTrade request failed ({code or 'connection or authorization error'})."
        ) from None


def portal(client) -> str:
    body = _request(client.authentication.login_snap_trade_user, connection_type="read")
    url = body.get("redirectURI", "")
    if urlparse(url).scheme != "https":
        raise ProviderError("SnapTrade returned no secure connection URL.")
    return url


def accounts(client) -> list[tuple[str, str]]:
    rows = _request(client.account_information.list_user_accounts)
    return [
        (
            r["id"],
            f"{r.get('institution_name', 'Broker')} · {r.get('raw_type') or 'account'} · {r['id'][-6:]}",
        )
        for r in rows
    ]


def orders(client, account: str, days: int):
    data = _request(
        client.account_information.get_all_account_orders, account_id=account, days=days
    )
    rows = []
    for o in data["results"]:
        legs = o["legs"]
        leg = legs[0] if len(legs) == 1 else {}
        asset = leg.get("instrument") or {}
        cash = o.get("priced_in") or {}
        listing_ccy = asset.get("currency")
        issue = ""
        if len(legs) != 1 or asset.get("kind") not in (
            "stock",
            "etf",
            "adr",
            "preferred_stock",
            "cef",
        ):
            issue = "unsupported instrument or multi-leg order"
        elif cash.get("kind") != "cash" or cash.get("code") != listing_ccy:
            issue = "execution and listing currency differ or are unknown"
        rows.append(
            {
                "id": o["brokerage_order_id"],
                "symbol": asset.get("raw_symbol"),
                "listing": asset.get("exchange"),
                "currency": listing_ccy,
                "side": {"BUY_COVER": "buy", "SELL_SHORT": "sell"}.get(
                    leg.get("action"), leg.get("action")
                ),
                "quantity": o.get("filled_quantity"),
                "price": o.get("execution_price"),
                "executed_at": o.get("time_executed"),
                "basis": "order average",
                "issue": issue,
            }
        )
    return rows, (data.get("data_freshness") or {}).get("as_of")


def positions(client, account: str) -> tuple[list[dict], str | None]:
    """Read-only positions for one account: symbol, units, per-unit cost basis, currency."""
    data = _request(client.account_information.get_all_account_positions, account_id=account)
    rows = []
    for p in data.get("results") or []:
        asset = p.get("instrument") or {}
        rows.append({
            "symbol": asset.get("raw_symbol") or asset.get("symbol"),
            "listing": asset.get("exchange"),
            "kind": asset.get("kind"),
            "units": p.get("units"),
            "unit_cost": p.get("cost_basis"),
            "currency": p.get("currency") or asset.get("currency"),
            "cash_equivalent": bool(p.get("cash_equivalent")),
        })
    return rows, (data.get("data_freshness") or {}).get("as_of")


US_LISTINGS = {"XNYS", "XNAS", "ARCX", "XASE", "BATS", "IEXG"}


def alpaca_quotes(rows, key: str, secret: str, feed: str, max_age_ms: int) -> list[dict]:
    if feed not in ("iex", "sip") or max_age_ms <= 0:
        raise ValueError("invalid feed or age limit")
    results = {}
    with requests.Session() as http:
        http.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        for row in rows:
            try:
                symbol, listing, ccy = instrument(row)
                end = timestamp(row["executed_at"]) - pd.Timedelta(1, "ns")
            except ValueError:
                continue
            if row.get("issue") or ccy != "USD" or listing not in US_LISTINGS:
                continue
            request = symbol, listing, end
            if request in results:
                continue
            params = {
                "symbols": symbol,
                "start": (end + pd.Timedelta(1, "ns") - pd.Timedelta(max_age_ms, "ms")).isoformat(),
                "end": end.isoformat(),
                "sort": "desc",
                "limit": 1,
                "feed": feed,
                "asof": "-",
            }
            try:
                response = http.get(
                    "https://data.alpaca.markets/v2/stocks/quotes",
                    params=params,
                    timeout=15,
                    allow_redirects=False,
                )
                if response.status_code != 200:
                    raise ProviderError(
                        f"Alpaca returned HTTP {response.status_code}. Check credentials, feed access and rate limits."
                    )
                quotes = response.json()["quotes"] or {}
                values = quotes.get(symbol, [])
            except (requests.RequestException, ValueError, KeyError):
                raise ProviderError("Could not read historical quotes from Alpaca.") from None
            results[request] = [
                {
                    "symbol": symbol,
                    "listing": listing,
                    "currency": ccy,
                    "quoted_at": q["t"],
                    "bid": q["bp"] if q.get("bs", 1) else 0,
                    "ask": q["ap"] if q.get("as", 1) else 0,
                    "feed": f"Alpaca {feed.upper()}",
                }
                for q in values
            ]
    return [q for values in results.values() for q in values]
