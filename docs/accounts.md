# Account execution analysis

Run `make accounts` from the repository root after installing the dependencies in the README. Open **http://127.0.0.1:8502**. The personal terminal runs on loopback, independently of simulation training and the research dashboard. Brokerage records stay in the Streamlit session unless you download a report. Closing the app releases its in-memory state. SnapTrade maintains the brokerage authorization across sessions.

## Connect Wealthsimple or another supported brokerage

1. Create a SnapTrade Personal API key in your own account. Enter its client ID and consumer key in the local terminal.
2. Click **Connect a brokerage**, open the read-only connection portal and select Wealthsimple or another brokerage available to your SnapTrade account. Enter brokerage credentials and complete MFA in that portal.
3. Return to APEX-MM, refresh the account list, select an account and load its orders. If you already connected the brokerage in SnapTrade, start with **Refresh account list**. Manage or revoke connections in SnapTrade.
4. Choose a historical quote source below. Review coverage and unmatched reasons alongside the result.

The connector requests read access and retrieves recent order history through SnapTrade's `/accounts/{accountId}/orders/all` endpoint. Coverage varies by institution, account type, plan and available history. The provider's data-as-of timestamp is displayed when present. Multi-leg orders, unsupported assets, ambiguous currencies and records missing quantity, price or execution time cannot be benchmarked. Reopening the terminal requires your Personal API key again. [SnapTrade Personal setup](https://docs.snaptrade.com/docs/personal-api-key) · [Wealthsimple integration](https://snaptrade.com/brokerage-integrations/wealthsimple-api)

**Order averages versus individual fills.** A brokerage order filled in several pieces can have one reported average price and execution timestamp. Its result is an estimate comparing that average to the midpoint at the reported time. Individual-fill analysis requires the price, size and timestamp of each execution. Date-only statements lack the timing needed for intraday analysis.

## Choose the benchmark

| Quote source | Supported input | Interpretation |
|---|---|---|
| IBKR Toronto Stock Exchange | CAD securities with listing MIC `XTSE`, a local authenticated Trader Workstation or IB Gateway session, API socket enabled, and Level 1 historical quote entitlement | TSE venue bid and ask. The client connects to loopback in read-only mode and requests historical BID_ASK ticks. Enter the API port configured in TWS/Gateway. The benchmark uses the final reported quote in a completed earlier second. |
| Alpaca US consolidated SIP | Supported US-listed USD stocks and ETFs, Alpaca market-data credentials and SIP entitlement for the requested dates | Historical consolidated quote. The app sends symbol, feed and timestamp window to Alpaca. |
| Alpaca IEX | Same US listing and currency requirements, with IEX access | Historical IEX venue midpoint. |
| Quote CSV | Precisely timestamped historical bid/ask observations with one named feed | Can represent consolidated Canadian BBO or a single venue, depending on the source file. Align symbol, listing MIC and trading currency with the brokerage record. |

IBKR reports historical ticks to the second. The app excludes the whole execution second and measures quote age from the start of the selected quote second, an upper bound. A one-second age cap can reject most such records. The IBKR default is two seconds. Historical requests are subject to provider pacing and permissions. An IBKR error includes its numeric code. Alpaca performs one lookup per unique eligible listing and execution timestamp with an explicit feed and unadjusted symbol mapping. API failures interrupt that analysis. A quote upload avoids additional market-data API requests. [IBKR historical ticks](https://www.interactivebrokers.com/docs/tws-api/doc/md/historical-ticks) · [Alpaca historical quotes](https://docs.alpaca.markets/reference/stockquotes-1) · [TMX historical quote data](https://www.tmxinfoservices.com/corporate-and-reference-data/historical-trading-data?lang=en)

## CSV input contract

Files use UTF-8 and a header. Use ISO timestamps with explicit UTC offsets, original unadjusted trade prices, and the same clock convention for both inputs. Use a complete ordered quote history for the relevant instrument and trading period. A sparse sample can miss a newer quote. The age filter alone cannot establish feed completeness.

```csv
id,symbol,listing,currency,side,quantity,price,executed_at
```

One row per individual fill within one account, with a unique ID, buy/sell side and positive quantity. Map broker exports to these columns. Wealthsimple PDFs and date-only activity exports need supplemental execution details.

```csv
symbol,listing,currency,quoted_at,bid,ask,feed
```

The matcher selects the latest strictly earlier quote for the same symbol, listing and currency. It excludes quotes at the exact execution timestamp when the sequence is unknown. Crossed, one-sided, stale and conflicting equal-time updates leave the row unpriced. A locked two-sided quote is accepted. For uploaded timestamps truncated to seconds, select **Quote timestamps are truncated to whole seconds**. This excludes the execution second, including any ambiguous intrasecond ordering.

## Read the results

Midpoint is (bid + ask) / 2. For a buy, per-unit cost is execution price minus midpoint. For a sell it is midpoint minus execution price. Positive values mean worse than midpoint for the account. Gross cost multiplies this difference by executed quantity. Basis points divide the per-unit difference by midpoint and multiply by 10,000. Group basis points weight matched executions by midpoint notional. Reports keep currencies and order/fill types separate and include quoted prices, source, age, coverage and unmatched reasons. Fees, FX conversion, portfolio return and price changes since order submission are outside this measure.

A buyer executing at the ask normally incurs a positive midpoint cost. The result alone cannot establish poor routing or a best-execution violation.

## Verification boundary

Tests exercise the installed SnapTrade SDK down to the HTTP boundary, including the read-only portal request, account selection, order shape and API error handling. Quote-provider contract tests cover feed selection, time bounds, per-second IBKR quotes and entitlement errors. A browser test uploaded fractional CAD executions and quotes, matched them and downloaded the calculated report. These checks used labeled test inputs. A separate replay of Databento's public NVDA XNAS.ITCH samples excluded three stale quotes and one unknown-side print. Authenticated end-to-end provider checks require personal authorization and quote entitlements. [Public exchange sample](https://github.com/databento/databento-python/tree/f6529f1062e0642fe52334d767a72f2a75244398/tests/data/XNAS.ITCH)
