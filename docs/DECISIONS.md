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
