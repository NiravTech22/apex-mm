"""Toronto Stock Exchange venue quotes from a local IBKR market-data session."""

import asyncio

import pandas as pd
from ib_async import IB, RequestError, StartupFetch, Stock

from apex_mm.accounts.midpoint import instrument, timestamp
from apex_mm.accounts.providers import ProviderError


async def tsx_quotes(rows: list[dict], port: int, client_id: int) -> list[dict]:
    lookups = set()
    for row in rows:
        try:
            symbol, listing, currency = instrument(row)
            second = timestamp(row["executed_at"]).floor("s")
        except ValueError:
            continue
        if not row.get("issue") and listing == "XTSE" and currency == "CAD":
            lookups.add((symbol, second))
    if not lookups:
        return []

    ib = IB()
    ib.RaiseRequestErrors = True
    quotes = []
    try:
        await ib.connectAsync(
            "127.0.0.1",
            port,
            clientId=client_id,
            readonly=True,
            fetchFields=StartupFetch(0),
            timeout=8,
        )
        for symbol, second in sorted(lookups):
            stock = Stock(symbol, "TSE", "CAD", primaryExchange="TSE")
            end = (second - pd.Timedelta(seconds=1)).to_pydatetime()
            ticks = await asyncio.wait_for(
                ib.reqHistoricalTicksAsync(stock, "", end, 1, "BID_ASK", False, False), timeout=25
            )
            if ticks:
                # IB returns the complete final second in chronological order.
                tick = ticks[-1]
                if timestamp(tick.time) >= second:
                    continue
                quotes.append(
                    {
                        "symbol": symbol,
                        "listing": "XTSE",
                        "currency": "CAD",
                        "quoted_at": tick.time,
                        "bid": tick.priceBid if tick.sizeBid else 0,
                        "ask": tick.priceAsk if tick.sizeAsk else 0,
                        "feed": "IBKR TSE venue",
                    }
                )
    except RequestError as exc:
        raise ProviderError(
            f"IBKR returned {exc.code}. Check instrument, Level 1 entitlement and historical-data pacing."
        ) from None
    except (TimeoutError, ConnectionError, OSError):
        raise ProviderError(
            "IBKR connection or quote request failed. Check the local TWS/Gateway API port, client ID and session."
        ) from None
    finally:
        ib.disconnect()
    return quotes
