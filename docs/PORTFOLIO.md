# Portfolio snapshots and valuation

The current slice imports long-only holdings and values them in CAD or USD.
It does not yet estimate risk, optimize, backtest, or recommend trades.
There is no brokerage connectivity in this pipeline.

CSV columns: `symbol,quantity,cost_basis,currency,account_type`. Cost basis is
the total historical cost in the holding's currency, not per-share cost.
Quantities and cost basis must be finite and nonnegative. Account types are
`taxable`, `TFSA`, `RRSP`, `FHSA`, `RESP`, `RRIF`, `LIRA`, or `other`.
Symbols are validated syntactically; listing identity is not yet resolved.
Separate rows for the same security are retained, including across accounts.

A YAML column mapping uses canonical field names as keys and broker column
names as values, for example `symbol: Ticker`. Supply it with `--mapping`.

Price and FX CSVs both require `date,symbol,currency,close`. Prices are raw
closing prices for valuation, not dividend-adjusted prices for returns. FX
symbol `USDCAD` means CAD per USD, with currency CAD; `CADUSD` means USD per
CAD, with currency USD. Supply the actual required directional series.
The latest observation on or before the valuation date is selected, with a
seven-calendar-day staleness limit. Future observations cannot be used.
Duplicate date/symbol/currency prices are rejected. There is no implicit
corporate-action adjustment; holdings and prices must refer to the same units.

Valuation computes quantity times price times FX in decimal arithmetic, sums
unrounded positions, then rounds the portfolio total to cents using half-up
rounding. Position values remain unrounded for reconciliation. Input data is
copied into a content-addressed snapshot directory, and SQLite stores holdings,
run metadata, status, and metrics. `reproduce` verifies hashes before computing.
It currently supports only completed portfolio valuation runs; it does not
automatically check out the original source revision. Snapshot paths are local
absolute paths, so moving a saved registry requires relocating those paths.
The CSV cache is per-process and per-provider, not a persistent vendor cache.

Synthetic acceptance example, from the repository root:

```powershell
apex-mm portfolio import tests/fixtures/synthetic/synthetic_holdings.csv tests/fixtures/synthetic/synthetic_prices.csv tests/fixtures/synthetic/synthetic_fx.csv 2026-01-02 --db artifacts/core/apex.sqlite --artifacts artifacts/core/runs
apex-mm reproduce <returned-run-id> --db artifacts/core/apex.sqlite
```

All bundled holdings and prices are explicitly synthetic. No live price or
fundamentals provider has been verified. Risk and optimization estimators will
require separate adjusted-return and point-in-time fundamentals contracts.
