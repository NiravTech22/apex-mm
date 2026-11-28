# Insider signals

Research output only. Nothing in this pipeline places, modifies or cancels
orders, and the brokerage integration stays read-only.

## Dating rule

Every signal is dated by the SEC **acceptance timestamp** of the filing that
disclosed it, never by the transaction date. The timestamp comes from the
`<ACCEPTANCE-DATETIME>` header of the full EDGAR submission (US/Eastern,
converted to UTC). Quarterly data sets carry only filing dates, so their rows
stay undated (and invisible to signals) until an acceptance time is supplied
through `ACCEPTANCE.tsv` or a later live fetch. `--as-of YYYY-MM-DD` means
23:59:59 New York time on that date; a datetime must carry a UTC offset.

A filing is *visible* at an as-of time when it was accepted at or before that
time. It is *superseded* at that time when a 4/A linked to it was also
accepted by then. Results for an as-of time are therefore identical whether or
not later filings exist in the database (tested).

## Transaction codes

All rows are stored. Only the "real buy" column feeds clusters.

| Code | Meaning (SEC Form 4 instructions) | Real buy | Routine history |
|---|---|---|---|
| P | Open-market or private purchase | Yes, if not under a 10b5-1 plan | Yes |
| S | Open-market or private sale | No | Yes |
| A | Grant or award from the issuer | No | No |
| D | Disposition to the issuer | No | No |
| F | Tax or exercise-price payment by delivering securities | No | No |
| I | Discretionary transaction (Rule 16b-3(f)) | No | No |
| M | Exercise or conversion of an exempt derivative | No | No |
| C | Conversion of a derivative security | No | No |
| E | Expiration of a short derivative position | No | No |
| H | Expiration or cancellation of a long derivative position with value received | No | No |
| O | Exercise of an out-of-the-money derivative | No | No |
| X | Exercise of an in- or at-the-money derivative | No | No |
| G | Bona fide gift | No | No |
| L | Small acquisition (Rule 16a-6) | No | No |
| W | Acquisition or disposition by will or the laws of descent | No | No |
| Z | Deposit into or withdrawal from a voting trust | No | No |
| J | Other acquisition or disposition (described in a footnote) | No | No |
| K | Equity swap or similar instrument | No | No |
| U | Disposition due to a tender of shares in a change of control | No | No |
| V | Transaction voluntarily reported earlier than required | No | No |

**Real buy** (`real_buys` view and cluster input): non-derivative table,
code `P`, acquired (`A`), from a filing that is not superseded, and not
flagged as pre-arranged. A transaction is flagged as pre-arranged when the
filing's `aff10b5One` checkbox is set (schema X0508 and later) or when any
footnote referenced by the transaction mentions Rule 10b5-1. Shares and price
must both be present. The code list and plan exclusion live in
`configs/signals.yaml` (`real_buy`).

## Routine vs opportunistic

Following Cohen, Malloy and Pomorski (2012), an insider is **routine** for a
purchase in calendar month M of year Y when they made a non-derivative `P` or
`S` trade in month M in each of years Y−1, Y−2 and Y−3. Everyone else is
**opportunistic**. If the insider lacks at least one such trade in each of
those three years, they are labelled opportunistic and flagged
`insufficient_history`. Only trades from filings visible at the as-of time
count, and only years strictly before Y. The classification uses the
insider's first qualifying purchase in the cluster window.

## Clusters

For each issuer, take qualifying purchases whose filings were accepted inside
the window `(as_of − window_days, as_of]` (default 30 days; configurable, for
example `--window 14`). Group by the filing's **first listed reporting owner**;
co-reporters on joint filings are listed but do not add breadth. A cluster is
reported when it has at least `min_insiders` distinct insiders and at least
`min_value` total purchase value (shares × price, USD). Each cluster reports
its members (name, CIK, roles, title, shares, value, prior holdings,
classification, every purchase with acceptance time, trade date and SEC link),
the window, total dollars, and first and last acceptance timestamps. The
ticker and issuer name are those on the latest visible filing.

## Scoring

The score is additive. Each term is a weight (configurable) times a fraction
in [0, 1]; the liquidity term is a penalty. Terms are quantized to 0.0001
(half-up) and the total is their exact sum, so the decomposition always adds
up to the total (property-tested).

| Term | Fraction |
|---|---|
| `breadth` | min(insiders, `breadth_cap`) / `breadth_cap` |
| `seniority` | min(Σ member role weight, `seniority_cap`) / `seniority_cap`; a member's weight is the highest of their roles (CEO, CFO and chair 1.0, president 0.8, other officer 0.6, director 0.5, 10% owner 0.3, other 0.2) |
| `dollar_size` | min(log10(1 + total value) / log10(1 + `dollar_cap`), 1) |
| `relative_size` | mean over members with known holdings of min(shares bought / prior holdings, `relative_cap`) / `relative_cap`; prior holdings are post-transaction holdings minus shares bought on the member's first purchase, and a new position counts as the cap |
| `opportunistic_share` | opportunistic members / insiders |
| `liquidity` | −weight when average daily dollar volume is known and below `liquidity_floor_usd`, else 0 |

Liquidity requires a point-in-time CSV (`--liquidity`, columns
`date,ticker,adv_usd`, latest row on or before the as-of date). No market-data
provider is bundled, so by default the term is 0 and the cluster carries the
flag "liquidity unknown". Weights and caps are in `configs/signals.yaml`.

## Alerts

Rules live in `configs/alerts.yaml`:

- `cluster_buy`: window, minimum insiders and value, `require_ceo_cfo`,
  `opportunistic_only`, ticker `watchlist`, and `value_tiers` whose crossing
  escalates.
- `holdings_selling` (informational): open-market sales (code S) of tickers in
  a holdings CSV (`--holdings`, the portfolio import format) above a value
  threshold, labelled with any 10b5-1 flag.

An alert fires once per state change (first qualification, a new member, or
a new threshold) and never again for an unchanged cluster. Each alert gives
the issuer, buyers with roles and titles, trade dates, acceptance times,
amounts, the score decomposition and links to each SEC filing index.

| Channel | Environment variables |
|---|---|
| stdout | none |
| email (SMTP with STARTTLS) | `APEX_SMTP_HOST`, `APEX_SMTP_PORT` (default 587), `APEX_SMTP_USER`, `APEX_SMTP_PASSWORD`, `APEX_ALERT_EMAIL_FROM`, `APEX_ALERT_EMAIL_TO` |
| Slack webhook | `APEX_SLACK_WEBHOOK_URL` |
| ntfy | `APEX_NTFY_URL` (full https topic URL), optional `APEX_NTFY_TOKEN` |

`apex-mm alerts run --dry-run` prints alerts and contacts nothing; its state
is separate from live state. `apex-mm alerts daemon --interval 900` repeats
the pass, logs one heartbeat line per pass and backs off exponentially (up
to one hour) after errors. Failed deliveries are retried with backoff within a
pass and again on later passes; nothing is lost on restart.

## Backtest and recommendations (v0.3)

`apex-mm signals backtest` replays the cluster rule filing by filing and
measures open-to-open returns after SEC acceptance against a benchmark,
matched placebo peers and random-date permutations, with month-clustered
statistics and a holdout evaluated once per frozen configuration
(`configs/backtest.yaml`, `docs/SIGNAL_BACKTEST.md`). `apex-mm recommend`
ranks mid-cap clusters, adjusts for portfolio fit and attaches the latest real
backtest evidence; without it every ranking is labeled UNVALIDATED
(`configs/recommend.yaml`). Methods are in `docs/DECISIONS.md` (v0.3).

## Signal layers L0/L1 (v1.0)

`apex-mm signals walkforward` compares layers on pre-holdout purged
walk-forward folds (diagnostic); `apex-mm challenge --domain signals
--challenger l1 --against l0_cluster` evaluates on the frozen holdout. Layers:

| Layer | Score | Fitted on training data |
|---|---|---|
| `cluster_v03` (champion) | every qualifying cluster | nothing |
| `l0_cluster` | M4 additive score | median threshold |
| `l0_formula` | Σ role × type × min(value / own average, 5) × 0.5^(age/90d) | median threshold |
| `l1` | Σ prior weight × z-scored feature (`configs/layers.yaml`) | feature means/SDs, median threshold |

L1 features (all point in time; see `apex_mm.signals.features`): shrunk
insider track record (mean, max, win rate, number of realized trades), size
versus prior holdings, distance from 52-week high/low, trailing 63-day return
and volatility, summed role weight, opportunistic share, breadth, filing span,
log market cap and log 20-day dollar volume. Every L1 score decomposes exactly
into its terms (`Scorer.decompose`). Without real data every decision is
`pending-real-data`.

## Known limits

- Form 4 is due within two business days of the trade, so disclosures lag
  trades; the signal is only available from acceptance onward. Late filers
  lag more.
- The 10b5-1 checkbox exists only on filings using schema X0508 or later
  (from April 2023). Earlier plan trades are caught only when a referenced
  footnote mentions Rule 10b5-1, so coverage varies by filer.
- Tickers change and are reused. Issuer identity is the CIK; the ticker shown
  is the one on the filing. The SEC ticker map is a current snapshot, not a
  history.
- Survivorship: delisted issuers are present in EDGAR, but any downstream
  price data must also include delisted securities.
- A 4/A is assumed to restate its original in full and is linked to the
  latest earlier filing for the same issuer, primary owner and period. Partial
  amendments would be misread.
- Joint filings count once (first listed owner).
- Live ingestion has not yet been verified (see PROGRESS); all tests use
  synthetic fixtures.
