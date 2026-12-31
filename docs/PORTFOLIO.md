# Portfolio snapshots and valuation

The valuation slice imports long-only holdings and values them in CAD or USD.
v0.3 adds holdings snapshots (CSV or read-only SnapTrade positions) and
analytics on them; see "Analytics (v0.3)" below. Nothing places orders.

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

## Analytics (v0.3)

```bash
apex-mm portfolio snapshot --csv holdings.csv --as-of 2026-10-30 --base-currency CAD
apex-mm portfolio snapshot --snaptrade      # APEX_SNAPTRADE_CLIENT_ID / APEX_SNAPTRADE_CONSUMER_KEY
apex-mm portfolio risk --snapshot <id>      # vol, beta, VaR/CVaR, contributions, concentration
apex-mm portfolio optimize --snapshot <id>  # min variance, risk parity, mean-variance (+ gated BL)
apex-mm portfolio backtest --snapshot <id>  # walk-forward vs equal weight and the benchmark
apex-mm reproduce <run_id>
```

Inputs are the daily bar cache (`data/prices/daily`, see `apex-mm prices
fetch`), including a `USDCAD` series, and `data/reference/securities.csv`
(`ticker,sector,exchange`). Settings are in `configs/portfolio.yaml`; methods
and choices are in `docs/DECISIONS.md` (M7). Every run stores its snapshot id,
the bar cache hash and a copy of the securities file; `reproduce` recomputes
and fails if any of them changed. Weights are illustrative research output,
not orders or position sizes. Only synthetic inputs have been run so far
(`artifacts/m7/`); real holdings and real bars are pending credentials.

## v1.0 W2 comparison set

`apex-mm portfolio compare --synthetic-universe SEED` runs equal weight,
minimum variance (sample, Ledoit-Wolf, EWMA, denoised), risk parity and HRP
(sample, denoised) through one walk-forward with costs, a 10% cap and a 0.5
one-way turnover limit, and reports out-of-sample volatility, drawdown, daily
CVaR, turnover, paired monthly CIs against equal weight and the benchmark,
weight instability under resampled covariance inputs and (synthetic only) the
true variance of the chosen weights. `apex-mm challenge --domain portfolio
--challenger hrp --synthetic-world SEED` makes the frozen-holdout decision
against the champion (minimum variance on Ledoit-Wolf). Real holdings are
pending; see `docs/PROGRESS.md` (v1.0 step 4).
