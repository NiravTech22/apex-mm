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

## Kalshi engine (2026-12-30)

- The project's focus moves to Kalshi arbitrage and mispricing. Market-making, insider and account
  code stays, unchanged, and is documented in MARKET_MAKING.md.
- One integer program over settlement states replaces separate pattern detectors. States are built
  so that uncertainty can hide an arbitrage but not create one.
- `detect` is a pure function of a saved capture, which makes scans reproducible and replayable.
- Fees belong to venues, not to the engine: a basket can be real at one venue and a loss at another.
- The package has no credentials, no order paths and no HTTP verb except GET; a test enforces this.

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

## v1.0 "Challenger"

- Base: v1.0 is branched from the unmerged `v0.3` branch at the owner's
  request (2026-11-27); nothing was merged into `main` or pushed.
- Real data: no SEC, Alpaca or SnapTrade credentials are configured, so W1/W2
  challengers run only on labeled synthetic worlds. The harness records such
  evaluations as `pending-real-data` with the rule's outcome beside it; a
  synthetic result can never replace a champion. Market making (W3) is a
  simulation domain, so its decisions are binding for the simulator only and
  say nothing about real markets.
- Champions (`configs/challenge.yaml`): signals = every qualifying v0.3
  purchase cluster, equal weight per event month; market making = inventory
  skew at one unit (the v0.3 study found no PPO advantage over it); portfolio
  = the M7 optimizer set (challengers arrive with W2). A champion changes only
  by editing that file and citing an `adopt` record.
- Adoption rule (W4): paired observations per cluster (event month for
  signals/portfolio, seed for market making), values net of costs and
  higher-is-better. Adopt iff the 95% cluster-bootstrap CI (4,000 resamples,
  seed 20261127) of the mean paired difference lies above zero, the
  challenger's CVaR5% (mean of the worst ceil(5% n) observations) is not below
  the champion's (tolerance 0), and at least 8 clusters were observed;
  otherwise reject. P(underperform) is the bootstrap share of mean differences
  below zero. The CVaR check uses the point estimate; its bootstrap CI is
  reported, not gated.
- Holdout discipline (W4): one evaluation per (domain, champion+rule hash,
  challenger hash, data hash), kept in `challenge_evaluations`; repeats are
  refused. Each record states how many challengers were tried on the same
  holdout and in the domain. No multiplicity correction is applied to the
  rule; the count is reported so the reader can apply one.
- Signals pairing: a month with no selected event earns 0 (capital stays in
  the benchmark), so a selective challenger is compared with the champion on
  the same months. Decisions use the `mid_cap` bucket at h63, delay 0, 25 bp;
  `all` and `other_cap` are reported descriptively.
- Market-making holdout: seeds 900000-900063 in the listed scenarios are
  reserved for `challenge`; parameter searches must use other seeds.

- W1 features (`apex_mm.signals.features`): every feature of an event uses
  only information before the SEC acceptance moment `m` of its completing
  filing. Purchases: accepted at or before `m`. Prices, market cap and
  liquidity: bars dated strictly before the New York acceptance date (an
  after-close filing does not use that day's close; conservative). Track
  record: an earlier purchase counts once its 63-day benchmark-adjusted
  open-to-open outcome has been realized strictly before `m`; per-insider mean
  and win rate are shrunk toward the population values realized before `m`
  with 5 pseudo-trades. Store purchase records carry the M4 routine status
  classified as of their own acceptance. Known gap: amendments accepted after
  `m` but before the study's end date can still alter a record (the store's
  visibility rule is applied at the study end, as in M6).
- W1 L0: `l0_cluster` is the M4 score; `l0_formula` is sum over member
  purchases of role weight (M4 table) × transaction weight (P = 1) ×
  min(value / insider's mean prior purchase value, 5) (1 with no prior) ×
  0.5^(age/90 days). L1 is a weighted sum of z-scored features with
  fixed prior weights (`configs/layers.yaml`, signs are hypotheses set before
  any evaluation); only feature means/SDs are estimated, from training-event
  features, never from returns. Every layer selects events scoring at or
  above the median of its training scores; selected events are equal-weighted
  per month, other months earn 0.
- W1 L0 choice: the L0 variant that L1 must beat is the one with the higher
  pooled pre-holdout walk-forward monthly mean (purged walk-forward, 5 folds
  after the first 40% of events). The holdout is not used for that choice.
- W1 synthetic insider world (`apex_mm.signals.insider_world`): rosters with
  latent skill {0, 1} (30%), routine insiders (25%) who buy in the same month
  each year and carry no information, lone purchases (skill-dependent drift),
  and clusters whose drift = effect + skill_effect × mean(skill × not
  routine) + distance_effect × depth below the 52-week high. The gate worlds
  are 20 years (2004–2023, holdout from 2014) with 2,400 events; the
  "feature" world plants skill 0.3, lone skill 0.15, depth 0.6. The longer
  world was chosen after a 10-year world gave only ~26 mid-cap holdout months
  and no power (1 of 6 feature worlds adopted at these effects); that
  calibration used synthetic seeds 1000–1005 and is a world-design choice, not
  holdout tuning.
- Walk-forward folds (`apex_mm.signals.walkforward`): forward folds train only
  on events whose labels (acceptance to exit open) end before the test block
  starts; purged K-fold drops overlapping labels and embargoes 10 days after a
  test block. Both are checked by `assert_purged` in every study fold.

- W1 L2 (`apex_mm.signals.l2`, `l2_run`): target = 1 if the 25 bp-net
  benchmark-adjusted return at the horizon is positive (a probability, so it
  can be calibrated and scored by Brier). Families: scikit-learn
  `HistGradientBoostingClassifier` (min leaf 30, no early stopping, seed
  20261127) and L2-regularized logistic regression (median imputation with
  missing indicators, standardization). Fixed grid of 4 GBT + 2 logistic
  configurations scored by OOF Brier on purged walk-forward folds of the
  pre-holdout events; the better family wins. The calibration method (none,
  Platt sigmoid, isotonic) is chosen by forward-chained validation over the
  OOF test blocks, ties to the simpler method. This replaced an always-isotonic
  calibrator after a 10-year synthetic world (seed 41) showed isotonic on ~300
  OOF points overfitting (holdout Brier 0.1454 calibrated vs 0.1392 raw); the
  change was made before any real data exists and is covered by a unit test.
- L2 selection: like L0/L1, events at or above the median of the training
  events' calibrated scores. L2 is challenged against the better of L0/L1 by
  pooled pre-holdout walk-forward mean (L1 on both gate worlds).
- L2 holdout reports compare Brier with the constant forecaster at the
  training base rate (fair) and show the holdout base rate only as an oracle
  reference. A model's holdout is evaluated once (`l2_holdout` ledger).
- L2 artifacts: joblib pickle under `<registry>/models/<run_id>/`, SHA-256 in
  the registry and checked before scoring. Reproduction retrains and requires
  every metric equal within 1e-12 (the pickle bytes are not compared because
  pickling is not guaranteed byte-stable across library builds).
- Dependency: scikit-learn 1.9.1 (with joblib 1.6.0, threadpoolctl 3.8.0)
  added to `pyproject.toml` and both lock files on 2026-11-27.

- W2 champion: minimum variance on Ledoit-Wolf covariance (the M7 default
  estimator), long-only. Decision metric: monthly negative annualised
  realised variance of daily net returns (every candidate is a risk-based
  allocator); monthly net return and full-period statistics are reported
  beside it. Holdout: months from 2019-01 on the synthetic universes.
- W2 candidates (`apex_mm.portfolio.compare`): equal weight; minimum variance
  on sample, Ledoit-Wolf, EWMA (lambda 0.94) and denoised covariance; risk
  parity (Ledoit-Wolf); HRP (sample and denoised). HRP uses single linkage
  on d = sqrt((1 - rho)/2) and inverse-variance cluster variances. Denoising
  replaces correlation eigenvalues below the Marchenko-Pastur edge
  (1 + sqrt(N/T))^2 by their mean and re-normalises to unit diagonal.
- W2 walk-forward: window 252 days, rebalance every 21, 10 bp of the traded
  fraction, cap 10% per name (40 names), one-way turnover limited to 0.5 per
  rebalance (the portfolio moves part of the way to its target). Weights at t
  use rows before t only.
- W2 robustness: covariance misspecification is measured two ways: weight
  instability (mean L1 change over 50 i.i.d. day-resamples of the estimation
  window at the sample midpoint) and the true variance of each rule's weights
  under the generator's known calm/stress covariance at every rebalance.
- W2 Black-Litterman: views may come only from an adopted, calibrated signal
  layer: view = the OOF mean abnormal return of the event's calibrated-
  probability bin (annualised, clipped to 8%), confidence = the layer's Brier
  skill score clipped to [0, 0.5]. No layer is adopted (W1 pending real
  data), so the `black_litterman_calibrated` challenger refuses to run.
- W2 synthetic universe (`apex_mm.portfolio.universe`): 40 assets, 6 sectors,
  market + sector + idiosyncratic Student-t (df 5) shocks, Markov calm/stress
  regime (enter 1%/day, exit 5%/day; stress scales factor vols 2.2x and
  idiosyncratic 1.5x), 3,000 days from 2012-01-02, benchmark = equal-weighted
  universe.

## Decision engine

- **Queue.** Persistent background depth is the default. When a level shrinks, its newest
  orders leave first, so a withdrawal never helps the agent more than the displayed size
  implies. Requoting at the same price loses priority (existing contract); keeping an
  unchanged quote is an option and is reported only as a sensitivity.
- **Fees** live in `configs/costs.yaml` with source and date. Defaults: Kraken Pro's lowest
  tier (40/80 bps) and Wealthsimple US stocks from a CAD account (1.5% FX each way). The SEC
  and FINRA sell fees are charged although Wealthsimple does not say it passes them all on.
  Slippage values are assumptions and are labelled so.
- **The challenge harness keeps `profile: legacy`** for market making, because its champion
  was chosen under those rules and its holdout seeds are used. New comparisons use D5/D8.
- **Limit fills** need the midpoint to trade one tick through the limit. Limit value is
  averaged over the drift posterior.
- **Problem inputs give `WAIT`.** A missing, stale or future quote, or unknown volatility,
  returns a `WAIT` ticket with the reason and no edge figures.
- **Privacy.** `decide`, `simulate-goal` and paper trading write to `private/` by default,
  including their registry.
- **Kraken data.** The recorder uses only the documented public WebSocket v2 API. Kraken's
  terms (global and Canadian, updated 2026-12-02) do not address storing public market data;
  they contain a general clause against extracting data from "Our Content" and limit use to
  "your own benefit", with no explicit API exception. Recordings are therefore for private
  research, stay in `data/` (ignored) and are never committed or shared; only aggregate
  statistics are. The owner can ask api@kraken.com for a definitive answer.
- **Fractional shares** default to 0.0001: Wealthsimple confirms fractional trading, but
  its exact increments and order-type rules could not be read (help centre returned 403).

- **Market data.** Files hold the exchange's exact digits and every checksum, so any day can be
  re-verified later. A checksum failure, disconnect, missing file or skipped trade id removes
  the affected windows; nothing is interpolated. Windows use the local receive clock, which
  on this host runs about 1.4 s behind Kraken's timestamps; latency is measured on one clock.
- **Replay fills.** A trade and its own book update are matched so queue progress is counted
  once. In the first recording the trade always came first, by 151 ms at most (949 trades).
- **Fill curve (2026-12-23, before any test window was replayed).** The first version fitted one
  exponential to all orders and also biased `k` upward. In the 2026-12-22 evening session, all
  of it training data, 60% of orders stopped at the touch and that curve was 3.4 times too low
  at 50 price units. It now fits the touch rate and the deeper orders separately, and the fill
  forecast is chosen on training probes.
- **Recording length was fixed in advance** at 3 hours, added to the 2026-12-22 evening session.
  The host lost power after 62 minutes on 2026-12-23, so the remaining 2 hours were recorded on
  2026-12-24. A preview comparison (run `ca4b0071`) and a live paper session had already shown
  results for windows on 2026-12-23. The 60/40 split therefore has to place every 2026-12-22
  and 2026-12-23 window in training; only new 2026-12-24 windows are test data.
- **Preview runs of 2026-12-23** were made before probes stopped resending passed prices. Their
  profit figures stand; their fill calibration does not, and calibration run `3e333e19` and paper
  run `58c1f31b` do not reproduce under the corrected probe.
  Two limits remain: hidden orders are invisible, and our orders have no market impact.
- **Replay parameters** are tuned on the first 60% of windows, four candidates per strategy,
  frozen, then tested on the rest. Any later evaluation of an overlapping test period is
  marked contaminated.
- **Signal portfolio.** Idle money sits in the benchmark ETF, so return minus benchmark is the
  signal's own contribution without cash drag. Each switch pays for the stock leg and the ETF
  leg. A Canadian-listed fund equivalent to VTI is assumed for the ETF leg.
- **Extra conditions, stricter than the rule.** A holdout with fewer than 30 trades cannot
  pass, a second look at the same holdout cannot pass, and every score row sampled is
  recomputed on data cut at its decision time.
- **Assumptions** in the signal backtest: 10 bps stock half-spread, 30% loss when prices stop.
- **Deflated Sharpe** uses every configuration recorded for the same data, across both signals.
- **Signal freshness.** A validated signal contributes drift only at the first close after it
  fires, because that is what the backtest measured.

## Champion/challenger decision records (generated)

Written by `apex-mm challenge`; each entry is regenerated from its registry run, never typed by hand.

### 2026-11-28 · mm · identity vs skew → **reject**

- Run `a556160934474587bf1b60569e8728c4`; evidence **simulation**; rule outcome `reject`; metric `session pnl (ticks)` per seed (maker/taker fees from configs/market.yaml per scenario).
- n=64 over 64 clusters. Champion mean +27.1944, challenger +27.1944; paired difference +0 [+0, +0], P(underperform) 0.000.
- Tail CVaR0.05: champion -12.33, challenger -12.33, difference +0 [+0, +0].
- Challengers tried on this holdout: 1 (domain total 1).
- Reject reasons: CI of the paired mean difference does not lie above zero.

### 2026-11-28 · mm · fixed vs skew → **reject**

- Run `2ee5c093617543e092110bb72e171895`; evidence **simulation**; rule outcome `reject`; metric `session pnl (ticks)` per seed (maker/taker fees from configs/market.yaml per scenario).
- n=64 over 64 clusters. Champion mean +27.1944, challenger +10.7275; paired difference -16.4669 [-22.1777, -11.1094], P(underperform) 1.000.
- Tail CVaR0.05: champion -12.33, challenger -42.77, difference -30.44 [-44.231, -18.169].
- Challengers tried on this holdout: 2 (domain total 2).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -30.44.

### 2026-11-28 · signals · cash vs cluster_v03 → **pending-real-data**

- Run `d58affc3041e4594966e746d30d57bc9`; evidence **synthetic**; rule outcome `adopt`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=16 over 16 clusters. Champion mean -0.366419, challenger +0; paired difference +0.366419 [+0.31565, +0.423598], P(underperform) 0.000.
- Tail CVaR0.05: champion -0.635546, challenger +0, difference +0.635546 [+0.417575, +0.635546].
- Challengers tried on this holdout: 1 (domain total 1).
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · cash vs cluster_v03 → **pending-real-data**

- Run `7875b170539345c3b9d25b2b47592867`; evidence **synthetic**; rule outcome `reject`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=20 over 20 clusters. Champion mean +0.467953, challenger +0; paired difference -0.467953 [-0.576282, -0.358292], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0559684, challenger +0, difference +0.0559684 [-0.23499, +0.0559684].
- Challengers tried on this holdout: 1 (domain total 2).
- Reject reasons: CI of the paired mean difference does not lie above zero.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · l1 vs l0_cluster → **pending-real-data**

- Run `cf8e18ff8558469b8af21e61753882d2`; evidence **synthetic**; rule outcome `adopt`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=102 over 102 clusters. Champion mean +0.20348, challenger +0.248016; paired difference +0.0445358 [+0.0155698, +0.0740911], P(underperform) 0.001.
- Tail CVaR0.05: champion -0.0490005, challenger -0.026018, difference +0.0229824 [-0.0276535, +0.0901419].
- Challengers tried on this holdout: 1 (domain total 3).
- Baseline `l0_cluster` is not the configured champion: this record ranks layers and cannot change the champion by itself.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · l1 vs l0_cluster → **pending-real-data**

- Run `cb21ba08da1c4574a19e4ddee52af5c7`; evidence **synthetic**; rule outcome `reject`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=103 over 103 clusters. Champion mean -0.00372162, challenger +0.00273764; paired difference +0.00645926 [-0.00917848, +0.0216858], P(underperform) 0.213.
- Tail CVaR0.05: champion -0.214292, challenger -0.213517, difference +0.000775141 [-0.0313006, +0.036458].
- Challengers tried on this holdout: 1 (domain total 4).
- Reject reasons: CI of the paired mean difference does not lie above zero.
- Baseline `l0_cluster` is not the configured champion: this record ranks layers and cannot change the champion by itself.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · l1 vs cluster_v03 → **pending-real-data**

- Run `b26b8177ad804a36b690d5db559f3a4e`; evidence **synthetic**; rule outcome `reject`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=102 over 102 clusters. Champion mean +0.231499, challenger +0.248016; paired difference +0.016517 [-0.00424611, +0.0367738], P(underperform) 0.058.
- Tail CVaR0.05: champion -0.0108024, challenger -0.026018, difference -0.0152156 [-0.0316962, -0.00224105].
- Challengers tried on this holdout: 1 (domain total 5).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.0152156.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · l2 vs l1 → **pending-real-data**

- Run `e84c8f2201394f1480d386e362af6027`; evidence **synthetic**; rule outcome `reject`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=102 over 102 clusters. Champion mean +0.248016, challenger +0.257325; paired difference +0.00930854 [-0.0200088, +0.0382107], P(underperform) 0.259.
- Tail CVaR0.05: champion -0.026018, challenger -0.00448493, difference +0.0215331 [-0.00275465, +0.0543706].
- Challengers tried on this holdout: 1 (domain total 6).
- Reject reasons: CI of the paired mean difference does not lie above zero.
- Baseline `l1` is not the configured champion: this record ranks layers and cannot change the champion by itself.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · l2 vs l1 → **pending-real-data**

- Run `62575e0722674739bc927181ded751f2`; evidence **synthetic**; rule outcome `reject`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=103 over 103 clusters. Champion mean +0.00273764, challenger -0.00951576; paired difference -0.0122534 [-0.0357259, +0.0117613], P(underperform) 0.828.
- Tail CVaR0.05: champion -0.213517, challenger -0.268986, difference -0.055469 [-0.113462, +0.0228555].
- Challengers tried on this holdout: 1 (domain total 7).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.055469.
- Baseline `l1` is not the configured champion: this record ranks layers and cannot change the champion by itself.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · signals · l2 vs cluster_v03 → **pending-real-data**

- Run `07967e5ed01249f385600c43aa726c61`; evidence **synthetic**; rule outcome `reject`; metric `net abnormal return, h63 d0, bucket mid_cap` per event_month (25 bp round trip per event).
- n=102 over 102 clusters. Champion mean +0.231499, challenger +0.257325; paired difference +0.0258255 [-0.00723596, +0.0578545], P(underperform) 0.064.
- Tail CVaR0.05: champion -0.0108024, challenger -0.00448493, difference +0.00631748 [-0.0194699, +0.0353694].
- Challengers tried on this holdout: 1 (domain total 8).
- Reject reasons: CI of the paired mean difference does not lie above zero.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · identity vs min_variance_lw → **pending-real-data**

- Run `3b70e66d83994da2b3df0ecead73ce5b`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0245026; paired difference +0 [+0, +0], P(underperform) 0.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.0627259, difference +0 [+0, +0].
- Challengers tried on this holdout: 1 (domain total 1).
- Reject reasons: CI of the paired mean difference does not lie above zero.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · equal_weight vs min_variance_lw → **pending-real-data**

- Run `797d55b532904b179933d1e90014c981`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0385006; paired difference -0.013998 [-0.0185283, -0.0102391], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.120632, difference -0.0579059 [-0.0707979, -0.0337666].
- Challengers tried on this holdout: 2 (domain total 2).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.0579059.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · min_variance_sample vs min_variance_lw → **pending-real-data**

- Run `16844428cee04b3ab9116b3ee7894906`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0245603; paired difference -5.76601e-05 [-0.000133057, +1.9678e-05], P(underperform) 0.927.
- Tail CVaR0.05: champion -0.0627259, challenger -0.0629722, difference -0.000246287 [-0.00112926, +0.000268476].
- Challengers tried on this holdout: 3 (domain total 3).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.000246287.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · min_variance_ewma vs min_variance_lw → **pending-real-data**

- Run `5e353858086e43fe85bef16e30361a09`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0295046; paired difference -0.00500199 [-0.0070795, -0.00315149], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.08333, difference -0.020604 [-0.0309218, -0.00372496].
- Challengers tried on this holdout: 4 (domain total 4).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.020604.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · min_variance_denoised vs min_variance_lw → **pending-real-data**

- Run `f060cf259e0448f296505e601e052ab1`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0256832; paired difference -0.0011806 [-0.00191746, -0.000513298], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.0667458, difference -0.00401989 [-0.00657722, -0.00203049].
- Challengers tried on this holdout: 5 (domain total 5).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.00401989.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · risk_parity_lw vs min_variance_lw → **pending-real-data**

- Run `f783955e462e4f4285fd588fd1d750ba`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0339104; paired difference -0.00940782 [-0.0127074, -0.00670614], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.103235, difference -0.0405089 [-0.0485924, -0.0226041].
- Challengers tried on this holdout: 6 (domain total 6).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.0405089.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · hrp vs min_variance_lw → **pending-real-data**

- Run `f5a4e0d0970b4527a26eb34ed5603fde`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0313764; paired difference -0.00687383 [-0.00950937, -0.00467185], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.0936286, difference -0.0309027 [-0.0394262, -0.0167426].
- Challengers tried on this holdout: 7 (domain total 7).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.0309027.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.

### 2026-11-28 · portfolio · hrp_denoised vs min_variance_lw → **pending-real-data**

- Run `18aebd57f0ec4a4f8340d434f8278d1f`; evidence **synthetic**; rule outcome `reject`; metric `monthly neg_variance (annualised), daily net returns` per event_month (10 bp of traded fraction; max one-way turnover 0.5 per rebalance).
- n=54 over 54 clusters. Champion mean -0.0245026, challenger -0.0322456; paired difference -0.00774297 [-0.0106907, -0.00527845], P(underperform) 1.000.
- Tail CVaR0.05: champion -0.0627259, challenger -0.097682, difference -0.034956 [-0.0439628, -0.0203211].
- Challengers tried on this holdout: 8 (domain total 8).
- Reject reasons: CI of the paired mean difference does not lie above zero; worse tail: CVaR0.05 difference -0.034956.
- SYNTHETIC evidence: validates the machinery only; the champion is unchanged until a real holdout is evaluated.
