# APEX backend decisions

- The backend-first master prompt supersedes the historical dashboard roadmap.
  Preserve existing implementations and historical reports; do not treat their
  results as current acceptance evidence. Do not extend brokerage integration.
- Use the actual Windows host rather than assuming the historical Ubuntu host.
  Keep Python 3.12 as required by the existing package. Bootstrap tooling inside
  the repository; do not install global tools or use system pytest.
- Keep the exact ROS-isolated test invocation on POSIX. Windows must clear the
  same environment variables and use the project virtual environment.
- Work in milestone order: environment and lint; exchange invariants and
  measured benchmark; core registry and CSV valuation; EDGAR; signal scoring;
  alerts; signal backtest; portfolio analytics; recommendations; API; simulator
  and accounting audit; PPO validation; stress studies and report; profiling.
  No new training or UI development before the relevant gates pass.
- CSV valuation rounds the aggregate to cents after exact decimal multiplication.
  Cost basis is total cost in the holding currency. Prices older than seven
  calendar days are rejected. Missing FX is an error, never an assumed parity.
- Initial reproduction supports valuation and verifies copied input hashes.
  More run kinds must register their computation explicitly as they are built.
- EDGAR implementation must obtain acceptance time separately from quarterly
  rows: the [SEC dataset schema](https://www.sec.gov/files/insider_transactions_readme.pdf)
  exposes filing dates, which are insufficient for intraday entry timing.
  Do not substitute trade dates or midnight timestamps.
- SEC access requires a configured descriptive User-Agent and contact address.
  Cache responses and limit requests conservatively, following the
  [SEC access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data).
  Successful documentation retrieval is not a live ingestion verification.
- Registry artifact and snapshot paths are stored relative to the registry
  database's directory, so the database plus its artifacts directory is the
  portable unit. Legacy absolute paths are still read. `reproduce` dispatches
  on run kind to registered handlers; kinds without a handler fail loudly.
- `make test` uses a 300-example Hypothesis profile; acceptance evidence for
  the 10,000-example gate must come from `make test-gate`, which saves output.
- Form 4 storage keeps every raw row; `real_buys` is a view. Ingest is
  idempotent on accession number. A filing first loaded from a quarterly data
  set without an acceptance time may later gain one; nothing else is updated.
  Malformed documents are written to `quarantine` with the parser's reason
  and never abort the batch.
- Acceptance time comes from the submission's `<ACCEPTANCE-DATETIME>` header
  (US/Eastern, converted to UTC and stored as fixed-width text). Quarterly data
  set rows have only filing dates; an optional `ACCEPTANCE.tsv` (an APEX
  extension, not an SEC file) supplies times. Undated filings are stored but
  excluded from signals.
- A 4/A supersedes, in full, the latest earlier-accepted filing with the same
  issuer, primary reporting owner and period of report. Supersession applies
  only from the amendment's acceptance time onward.
- Joint filings: all reporting owners are stored; for signals, transactions
  are attributed to the first listed reporting owner (the designated filer),
  so a fund and its general partner count once.
- The SEC client refuses to start without `APEX_SEC_USER_AGENT` (name plus
  contact email), allows at most 10 requests per second (default 5), retries
  only 429/5xx/connection errors with exponential backoff (honouring
  `Retry-After`), never retries 403, and only fetches `www.sec.gov` and
  `data.sec.gov` over HTTPS. Archive documents are cached on disk
  indefinitely under `data/edgar-cache/`; feed pages for 60 seconds.
- Cluster windows are measured on acceptance timestamps, ending at the as-of
  time. A date as-of is 23:59:59 New York time. Tickers and names come from the
  latest visible filing, never from later-updated reference tables.
- Signal run reproduction is keyed on a SHA-256 of the signal-visible insider
  tables (ingest bookkeeping excluded), not on SQLite file bytes, so the
  registry can share the database. Any change to those tables fails
  reproduction, even if it would not alter the as-of result.
- Score terms are quantized half-up to 0.0001 before summing, so the reported
  decomposition is exact. Weights are unfitted defaults until v0.3 backtests.
- Alert state is keyed by (mode, rule, issuer). An alert fires when a
  cluster first qualifies, or when its members or crossed thresholds (value
  tiers, CEO/CFO present) grow relative to the last alert in the same episode;
  an episode ends when no member overlaps the last alert's members. Shrinking
  or unchanged clusters never fire.
- An alert and its pending deliveries commit in one transaction; delivery runs
  afterwards and any pending, deferred or failed delivery is retried on later
  passes until sent or abandoned (`max_total_attempts`). Dry-run alerts are a
  separate state namespace and never contact push channels.
- Quiet hours defer push channels only; stdout always prints. Channel
  secrets come only from `APEX_*` environment variables, and error messages
  never echo webhook URLs. Live runs check those variables before starting.
- `opportunistic_only` counts only opportunistic members toward the rule's
  insider and value thresholds; the alert still shows the whole cluster.

## v0.3

- M6 events: one event per issuer at the SEC acceptance time of the filing that
  makes the M4 cluster rule true when it was false one second earlier (the
  completing member). Each candidate moment re-runs `detect_clusters` with
  the same visibility, amendment and classification logic as
  `signals clusters --as-of`, restricted to one issuer.
- M6 entry: adjusted open of the first trading day whose 09:30 New York open is
  strictly after acceptance, plus `delay` trading days (default 0; sensitivity
  0/1/2). A missing bar falls through to the next bar within five trading
  days; otherwise the event is dropped and counted by reason. Exits are opens
  `horizon` trading days later (21/63/126). Returns are open to open.
- M6 cooldown: per issuer, an event whose first possible entry is within the
  longest horizon (126 trading days) of the previous kept event is dropped and
  counted, so no two measured windows of one issuer overlap.
- M6 costs: a flat round-trip cost (default 25 bps) is subtracted from every
  event's return. References (benchmark, placebo peers) are passive and gross,
  so every abnormal return is net of cost.
- M6 references: (a) benchmark-adjusted (event minus benchmark, beta assumed
  one); (b) placebo: up to five seeded peers with the same sector and market
  cap within a factor of two, with no qualifying purchase accepted in the 30
  days up to the event, priced on the same entry and exit days; (c)
  permutation: the same securities at uniformly random entry days inside the
  same split, 1,000 draws, one-sided p for observed ≥ null. Each reported
  number names its reference.
- M6 statistics: standard errors and the bootstrap are clustered by the event's
  acceptance month (CR1 variance with G/(G−1); month-block bootstrap of the
  pooled mean, 2,000 draws); t has G−1 degrees of freedom.
- M6 holdout: `holdout_start` 2023-01-01 (New York date of acceptance), fixed
  before any real data was available. Pre-holdout events are purged when their
  exit would reach the holdout, and the pre-holdout calendar is truncated at
  `holdout_start`, so no holdout price enters in-sample results (tested by
  corrupting post-cut prices). `--holdout` evaluates the holdout once per
  (configuration hash, data hash); repeats are refused and point to the first
  run. Every backtest run, in-sample or not, is a registry row with its
  configuration hash; reports print configurations and runs tried on the same
  data and holdout evaluations (the multiple-testing record).
- M6 primary test, frozen before any holdout: 63 trading days, benchmark
  reference, mid-cap bucket (USD 2–10B), delay 0; supported only if the
  holdout mean is positive, the clustered two-sided p < 0.05 and the bootstrap
  lower bound > 0. M7 Black–Litterman views and M9 labels read only this
  decision, and only from non-synthetic runs.
- M6 trade-date dating exists only as a labeled look-ahead diagnostic and may
  never touch the holdout.
- Prices: `CSVBarStore` (one CSV per symbol; raw and adjusted open/close). The
  network adapter is Alpaca market data (`/v2/stocks/bars`, daily,
  `adjustment=raw` and `adjustment=all`), chosen because the repository
  already uses Alpaca for historical quotes; credentials only from
  `APCA_API_KEY_ID`/`APCA_API_SECRET_KEY`. Terms of use: Alpaca market data is
  governed by the account holder's Alpaca agreements and the data feed's
  terms (IEX for the free feed); this session had no credentials and did not
  review the owner's agreement, so whether redistribution of cached bars is
  allowed is unverified. The cache lives under the git-ignored `data/`, and
  no vendor data is committed. Free-feed coverage of delisted securities is
  unverified, which matters for survivorship.
- Benchmark: IJH (iShares Core S&P Mid-Cap ETF), adjusted, as the mid-cap
  reference series. A fund is used because index levels are not available
  through the bar adapter.
- Market cap = latest shares outstanding public on or before the day (SEC XBRL
  `dei:EntityCommonStockSharesOutstanding`, fallback
  `us-gaap:CommonStockSharesOutstanding`, dated by `filed`, not period end)
  times the latest raw close on or before the day, at most seven days stale.
- M7 holdings: `portfolio snapshot --csv` and `--snaptrade` both write a
  canonical holdings CSV into the content-addressed snapshot store and a row
  in `holdings_snapshots` (run kind `portfolio.snapshot`); analytics take that
  snapshot id. SnapTrade uses only `get_all_account_positions` (read-only);
  credentials come from `APEX_SNAPTRADE_CLIENT_ID` and
  `APEX_SNAPTRADE_CONSUMER_KEY`. Cash equivalents, non-equity instruments,
  short or empty positions and currencies other than CAD/USD are skipped and
  listed. The account type is parsed from the account label (TFSA, RRSP, …;
  margin/cash/individual → taxable; otherwise other). Cost basis is SnapTrade's
  per-unit book price times units.
- M7 returns: adjusted closes converted to the base currency with `USDCAD`
  (CAD per USD; reciprocal for a USD base) on the same day; a missing price or
  FX leaves that day empty and the next return spans the gap; assets below
  90% coverage are an error; remaining incomplete rows are dropped and counted.
  Moves beyond ±50% in local currency are listed as suspected unadjusted
  corporate actions. Positions are aggregated by symbol across accounts and
  valued with raw closes at most seven days old.
- M7 estimators: Ledoit–Wolf (2004) toward a scaled identity, the
  scikit-learn formula, verified against an independent loop implementation;
  EWMA λ = 0.94 as an option; window 252 trading days ending on the snapshot
  date. VaR/CVaR are one-day, 95% and 99%: historical (current weights applied
  to window returns), parametric normal (shrunk covariance, sample mean) and
  Monte Carlo (100,000 seeded multivariate-normal draws). Beta is the OLS
  slope on the benchmark's base-currency returns. Correlation clusters are
  average-linkage groups at correlation 0.5.
- M7 optimizers: long-only, cap 25%, fully invested; SLSQP with analytic
  gradients. Risk parity solves Spinu's convex problem, falling back to a
  capped least-squares fit of the contributions when the cap binds (reported).
  Expected returns are Bayes–Stein shrunk (Jorion 1986) toward the
  minimum-variance mean. Black–Litterman uses the current weights as the
  reference, τ 0.05, δ 2.5, confidence 0.5, and only absolute views on held
  tickers with an active cluster, each view = the primary holdout mean
  annualised and clipped to ±8%. It runs only when the latest non-synthetic
  backtest with a holdout evaluation supports the signal; otherwise the output
  says why. The gate decision is stored with the run so reproduction is stable.
- M7 walk-forward: window 252, rebalance every 21 trading days, cost 10 bps
  of the traded fraction, history 1,260 days; weights at t use rows before t
  only. The asset list is today's holdings, so asset selection is not free of
  hindsight; the output says so.
- M8 ledger: cash and fees are integers in hundredths of a tick; prices are
  integer ticks and midprices whole or half ticks, so equity is exact. Fee per
  fill = quantity × rate in units, rounded half up once per fill (exact for
  every configured rate). Basis and realized P&L are exact fractions. The
  float attributes remain as single conversions, so observations, rewards
  and metrics keep their units. Archived artifacts are never edited; the
  re-run lives in `experiments/integer-ledger-2026-11-25/`.
- M9 universe: market cap (M6 definition) in [USD 2B, 10B), 20-day average
  dollar volume ≥ USD 5M from raw close × volume on or before the as-of date,
  exchange in {XNYS, XNAS, ARCX, XASE, BATS}, current holdings excluded by
  default. Every excluded cluster is listed with its reasons.
- M9 ranking: cluster score (M4) minus a portfolio-fit penalty at one fixed
  illustrative weight (5%) for every candidate: 2 × the candidate's share of
  portfolio risk after adding it + 2 × its sector's weight after adding it +
  2 × max over holdings of correlation × (holding weight / largest weight).
  The fit uses the sample covariance over 252 days so the existing holdings'
  block, and hence the "before" volatility, is identical for every candidate.
  Without a holdings snapshot no fit is applied and the output says so. The
  penalty weights are unfitted judgement, like the M4 score weights.
- M9 evidence: the latest non-synthetic `signals.backtest` run is attached
  and pinned to the recommendation run, so reproduction never picks up later
  evidence. No real run → every candidate and the banner say UNVALIDATED; a
  real run without a holdout evaluation is also UNVALIDATED; an evaluated
  holdout without support puts a WARNING at the top. Synthetic backtests never
  count. The disclaimer is always the first line.
