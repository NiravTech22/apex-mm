# Development record

## Backend-first master prompt: current acceptance status

The sections below this update are historical records, not evidence that the
new APEX acceptance gates pass. Current work began on Windows on 2026-11-23.

Milestone 0 is in progress. Added `docs/ENVIRONMENT.md`, `docs/DECISIONS.md`,
`.python-version`, and a Windows test launcher; corrected the POSIX Make target
to clear ROS environment variables and disable pytest plugin autoload. Local
tool caches are ignored. Python and dependency bootstrap evidence is under
`artifacts/environment/`; no milestone is marked complete before actual
`make lint test` output is recorded here.

Observed bootstrap output:

```text
Successfully installed uv-0.13.9
Installed Python 3.12.16 in 11.22s
Using CPython 3.12.16
Creating virtual environment at: .venv
```

Current limitations: SEC probe returned HTTP 403 (live ingestion pending).
System Torch reports `2.15.0+cpu`, CUDA false; project Torch verification is
pending. The existing exchange has no append-only command log, and its current
randomized test uses one seed, not the required independent sequence coverage.
The existing simulator cash ledger uses floats. These are outstanding gates,
not validated capabilities. No new training or dashboard work has started.

Milestone 0 acceptance completed on this host. Actual `make lint test` output
is saved in `artifacts/environment/make-lint-test.txt`:

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
.venv/Scripts/python.exe scripts/run_tests.py
..............................................                           [100%]
46 passed in 99.37s (0:01:39)
```

`uv pip check --python .venv/Scripts/python.exe` reported all 86 installed
packages compatible. Project Torch is CPU-only, as captured in `torch.json`.
The existing PPO unit test exercised a tiny CPU save/reload run as part of the
full suite; no research training was launched. Next is Milestone 1.

### Milestone 1: exchange gates passed

Added immutable accepted-command snapshots, deterministic SHA-256 log hashes,
and full replay in the existing order book. Added synthetic Hypothesis coverage,
rejection/snapshot regression coverage, a Typer `apex-mm bench-exchange` command,
and measured RSS/latency/throughput reporting. See `docs/EXCHANGE.md` for scope.

Actual final `make lint test` output, saved to
`artifacts/bench/milestone1-tests.txt`:

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
.venv/Scripts/python.exe scripts/run_tests.py
................................................                         [100%]
============================ Hypothesis Statistics ============================
tests/invariants/test_synthetic_sequences.py::test_independent_seeded_sequences:
  - during generate phase (37.15 seconds):
    - Typical runtimes: ~ 2-5 ms, of which < 1ms in data generation
    - 10000 passing, 0 failing, and 0 invalid test cases
  - Stopped because settings.max_examples=10000
48 passed in 48.92s
```

`apex-mm bench-exchange --output artifacts/bench/exchange.json` completed with
50,000 orders per synthetic workload. Saved JSON and stdout report normal
throughput 65370.517478246 orders/s, p99 service 39.4010000000002 microseconds,
peak RSS 79548416 bytes; burst throughput 65225.96426478141 orders/s, p99 service
42.0 microseconds, p99 batch completion 2866.8190000000036 microseconds, peak RSS
96165888 bytes. Timing is host-specific and RSS is process-wide, not incremental.
Logging remains in-memory, and short generated sequences are not exhaustive.
Next: Milestone 2, shared registry and CSV portfolio valuation.

### Milestone 2: shared core and valuation passed

Added SQLite run and holdings snapshots, YAML column mapping, validated CAD/USD
holdings, offline price/FX provider and per-snapshot cache, exact decimal
valuation, hashed input copies, and valuation reproduction. Commands:

```text
apex-mm portfolio import tests/fixtures/synthetic/synthetic_holdings.csv tests/fixtures/synthetic/synthetic_prices.csv tests/fixtures/synthetic/synthetic_fx.csv 2026-01-02 --db artifacts/core/apex.sqlite --artifacts artifacts/core/runs
apex-mm reproduce 31ae1533b66643699dc7998e15d74d31 --db artifacts/core/apex.sqlite
```

Actual output is saved in `artifacts/core/import-output.json` and
`reproduce-output.json`: run `31ae1533b66643699dc7998e15d74d31`, value `157.60`
CAD, reproduction `identical: true`. These are synthetic fixture results,
not an investor portfolio. Raw calculation is covered by an analytic test.
Tests also reject future/stale prices and tampered snapshot content.

Final `make lint test` output, saved in `artifacts/core/milestone2-tests.txt`:

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
.venv/Scripts/python.exe scripts/run_tests.py
...................................................                      [100%]
============================ Hypothesis Statistics ============================
tests/invariants/test_synthetic_sequences.py::test_independent_seeded_sequences:
  - during generate phase (73.27 seconds):
    - Typical runtimes: ~ 2-15 ms, of which < 1ms in data generation
    - 10000 passing, 0 failing, and 0 invalid test cases
  - Stopped because settings.max_examples=10000
51 passed in 92.66s (0:01:32)
```

An initial SQL insert placeholder mismatch failed acceptance and was corrected
before the final run. Reproduction currently supports valuation only, uses
local absolute snapshot paths, and does not restore source revisions. No
network price provider, risk, optimization, or API is claimed yet. Test
temporary files now stay under `artifacts/pytest-temp`. Next: Milestone 3.

## Version roadmap

| Version | Scope | Status |
|---|---|---|
| v0.2 | Housekeeping H1–H9; M3 EDGAR Form 4 ingestion; M4 routine/opportunistic classification, clusters, scoring; M5 alerts; registry handlers for signal runs | Gates passed on fixtures; live EDGAR verification pending |
| v0.3 | Signal backtest (entry strictly after filing, costs, mid-cap buckets, bootstrap CIs, hold-out); portfolio analytics on holdings snapshots (returns, Ledoit–Wolf, VaR/CVaR, risk contributions, concentration, walk-forward optimizers vs baselines); holdings via read-only SnapTrade with CSV fallback; mid-cap recommendation engine with explanations | M6–M9 gates passed on synthetic data; integer ledger re-check done; real-data backtest, holdings and recommendations pending credentials (2026-11-25) |
| v0.4 | FastAPI service and background jobs; stream the exchange command log to disk; RL follow-ups (more than 16 evaluation seeds, matched quote sizes, CUDA training, Docker image); optional C++ matcher only if profiling justifies it | Not started |

## v0.2 housekeeping (H1–H9)

Baseline before any change, `make lint test` on 2026-11-23: Ruff clean,
`51 passed in 96.89s`, Hypothesis 10000 passing.

- H1: README now states only the verified platform (Windows 11, Python 3.12.16)
  and labels the Ubuntu 24.04 instructions as historical and not re-run.
- H2: `.github/workflows/test.yml` targets `ubuntu-24.04` and runs the same
  `make` targets (POSIX branch: `env -u PYTHONPATH -u AMENT_PREFIX_PATH
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`). Found: `requirements-cpu.lock`, which CI
  installs, did not pin `hypothesis`, although every pytest run loads the
  Hypothesis plugin, so CI as committed could not have passed. Added
  `hypothesis==6.170.17` and `sortedcontainers==2.4.0` (the versions verified
  in `requirements-windows.lock`). CI now runs `make PY=python lint test-gate`
  and uploads the gate output. **CI results are unverified**: the GitHub CLI is
  not installed on this host and no workflow run was inspected.
- H3: `tests/test_hygiene.py` asserts the brokerage wrapper's public surface is
  exactly the read operations, and AST-scans every non-simulator module for
  SnapTrade/ib_async/Alpaca order-entry attributes and endpoints, plus
  `connection_type="read"` and `readonly=True`.
- H4: `.gitignore` now covers `/data/` (EDGAR cache, datasets), `/.cache/`,
  `*.sqlite`/journals/`*.db` (the committed evidence DB is listed as an
  exception) and `.env`/`.env.*` (already present). A scan of tracked files
  found no credentials, tokens or email addresses. Finding, not rewritten: the
  tracked `artifacts/core/apex.sqlite` stores absolute snapshot paths that
  include the local Windows user-profile directory name. History was not
  rewritten.
- H5: roadmap above.
- H6: two mis-decoded micro signs in this file (U+00C2 U+00B5, UTF-8 read as
  cp1252) corrected to `µs`, and a UTF-8 BOM
  removed. Every text read/write in `src/` and `scripts/` now passes
  `encoding="utf-8"`; a test AST-checks this, and another fails on U+00C2,
  the U+00E2 U+20AC sequence, or a BOM in `README.md` or `docs/`. Saved artifacts were not edited (several
  earlier evidence files are UTF-16 PowerShell redirects and remain as-is).
- H7: the README headline benchmark is now the saved `apex-mm bench-exchange`
  output (65,371 orders/s, p99 39.4 µs, 79.5 MB peak RSS); the older table is
  labeled pre-replay-log history with a different memory metric.
- H8: `tests/conftest.py` registers Hypothesis profiles `default` (300
  examples) and `gate` (10000). `make test` uses the default; `make test-gate`
  runs the gate and writes `artifacts/gate/test-gate.txt`.
- H9: registry paths are stored relative to the registry database directory
  with POSIX separators; `reproduce` dispatches to per-run-kind handlers. A test
  copies the artifacts directory elsewhere, deletes the original and
  reproduces from the copy. A scratch copy of the committed legacy DB (absolute
  paths) still reproduces run `31ae1533…` with `identical: true`.

`make lint test` after H1–H9 (tail):

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
.venv/Scripts/python.exe scripts/run_tests.py
    - 300 passing, 0 failing, and 0 invalid test cases
  - Stopped because settings.max_examples=300
58 passed in 27.49s
```

`make test-gate`, saved in `artifacts/gate/housekeeping-test-gate.txt`:

```text
tests/invariants/test_synthetic_sequences.py::test_independent_seeded_sequences:
  - during generate phase (83.71 seconds):
    - Typical runtimes: ~ 4-15 ms, of which < 1ms in data generation
    - 10000 passing, 0 failing, and 0 invalid test cases
  - Stopped because settings.max_examples=10000
58 passed in 110.49s (0:01:50)
```

### Milestone 3: EDGAR Form 4 ingestion passed on fixtures (live verification pending)

**SEC 403 diagnosis, first action.** `APEX_SEC_USER_AGENT` is not set in this
session's process environment, nor at Windows user or machine scope, and the
owner's contact details were not supplied. Rule 4 forbids inventing or
committing contact details, so **no request was sent to sec.gov** and no new
status code exists. The earlier 403 came from `curl.exe -I` with no declared
User-Agent, which is consistent with SEC's rejection of undeclared clients
but does not prove it. `apex-mm sec probe` now sends exactly one uncached,
unretried request to `https://www.sec.gov/files/company_tickers.json` with
the configured User-Agent. Its output here (saved in `artifacts/m3/sec-probe.txt`):

```text
Usage: apex-mm sec probe [OPTIONS]
| Invalid value: Set APEX_SEC_USER_AGENT to a descriptive name and contact    |
| email, for example 'ApexResearch admin@yourdomain'. It is read from the     |
| environment only.                                                           |
exit=2
```

**Live EDGAR ingestion verified: no (as of 2026-11-23).** To verify, the owner
sets `APEX_SEC_USER_AGENT` (app name and contact email) and runs
`apex-mm sec probe`, then `apex-mm ingest edgar --since <date> --live`.

Added `signals/form4_parser.py` (Form 4/4A XML and full `.txt` submissions:
owners and relationships, non-derivative and derivative tables, footnotes,
10b5-1 checkbox and footnote text, acceptance time from
`<ACCEPTANCE-DATETIME>` converted from US/Eastern to UTC),
`data/providers/edgar.py` (rate-limited cached `SECClient`, current-filings
feed source, quarterly data set loader, directory source, ticker map) and
`data/insider_store.py` (migrations; tables `issuers`, `owners`, `filings`,
`filing_owners`, `insider_transactions`, `footnotes`, `quarantine`,
`ticker_map`; views `superseded_filings` and `real_buys`). All fixtures are
synthetic and labeled (`tests/fixtures/synthetic/edgar/`); there are no
captured real filings because none could be fetched (`tests/fixtures/real/`
was not created).

Gate command: `apex-mm ingest edgar --since 2026-01-01 --from-dataset
tests/fixtures/synthetic/edgar/dataset_2026q1 --db artifacts/m3/apex.sqlite`.
Expected and observed: 4 Form 4 filings inserted, the Form 3 skipped, the row
without an issuer CIK quarantined, one filing left undated (no acceptance
time). Output in `artifacts/m3/ingest-dataset.json`:

```text
"filings_inserted": 4, "filings_duplicate": 0, "acceptance_backfilled": 0,
"transactions_inserted": 4, "owners_linked": 5, "quarantined": 1,
"quarantine_reasons": ["0009999999-26-000031: invalid CIK: ''"]
store: issuers 1, owners 5, filings 4, filing_owners 5, insider_transactions 4,
quarantine 1, real_buys 4, undated_filings 1
```

Then the submissions folder into the same DB (`ingest-submissions.json`):
7 inserted, 3 duplicates, 1 acceptance backfilled (the undated joint filing),
9 transactions, 1 quarantined (truncated XML), 1 amendment linked; store
totals filings 11, transactions 13, real_buys 5, undated 0, content hash
`2b638276…05cb7`. Repeating it (`ingest-submissions-repeat.json`): 0 inserted,
11 duplicates, identical content hash, still 2 quarantine rows.

`make lint test`: `All checks passed!`, `74 passed in 14.97s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m3-test-gate.txt`:

```text
  - during generate phase (34.85 seconds):
    - Typical runtimes: ~ 2-5 ms, of which < 1ms in data generation
    - 10000 passing, 0 failing, and 0 invalid test cases
  - Stopped because settings.max_examples=10000
74 passed in 48.44s
```

Limitations: data set column names follow the SEC readme and are exercised
only on a synthetic subset; a real quarterly zip has not been loaded. The
Atom feed layout is likewise tested offline only. Acceptance times for data
set rows require the APEX `ACCEPTANCE.tsv` extension or a later live fetch.

### Milestone 4: classification, clusters and scoring passed on fixtures

Added `signals/classify.py` (Cohen–Malloy–Pomorski routine/opportunistic,
point-in-time, `insufficient_history` flag), `signals/clusters.py` (rolling
acceptance-time window, distinct primary owners, thresholds),
`signals/scoring.py` (additive terms with exact decomposition, point-in-time
liquidity CSV), `configs/signals.yaml`, `docs/SIGNALS.md`, and a
`signals.clusters` run kind with a reproducer. Reproduction compares a content
hash of the insider tables and fails loudly when it changed.

Commands run (outputs in `artifacts/m4/`, all on synthetic fixtures):

```text
apex-mm ingest edgar --since 2026-01-01 --from-dir tests/fixtures/synthetic/edgar/submissions --db artifacts/m4/apex.sqlite
apex-mm signals clusters --window 30 --min-insiders 3 --min-value 250000 --as-of 2026-03-31 --db artifacts/m4/apex.sqlite
apex-mm reproduce 0d2d050e77764ed6ba6e74a248e5b0db --db artifacts/m4/apex.sqlite
apex-mm ingest edgar --since 2026-01-01 --from-dir tests/fixtures/synthetic/edgar/extra --db artifacts/m4/apex.sqlite
apex-mm reproduce 0d2d050e77764ed6ba6e74a248e5b0db --db artifacts/m4/apex.sqlite
```

Observed: one cluster, SYNW, 4 insiders (CEO, CFO, director, 10% owner fund
with its GP as co-reporter), total `934000.00`, acceptance window
`(2026-03-02T03:59:59Z, 2026-04-01T03:59:59Z]`, first/last filing
`2026-03-03T22:05:00Z` / `2026-03-20T21:30:00Z`. The 10b5-1 sale, grant,
option exercise, tax withholding, gift, footnoted plan purchase and the
single-insider SYNB filings are excluded. Score (hand-computed in
`tests/signals/test_clusters.py`):

```text
"total": "6.9707"
breadth 1.3333, seniority 1.8667, dollar_size 1.2794, relative_size 0.4913,
opportunistic_share 2.0000, liquidity 0.0000
flags: liquidity unknown: no average daily dollar volume supplied
```

All four members are opportunistic with insufficient history (fixtures have
no earlier years). `reproduce` returned `"identical": true` with
`output_sha256` `1d934868…66f6d`; after ingesting one more filing it failed:

```text
| Invalid value: insider store snapshot changed since run: saved              |
| 21c8a16262f9a8eaa3d0d797be1ba5f6571bb2fb18febc0c87cb3e7714232fff, current   |
| 85d557924ee68bc8aae8b9aac3e678dff3a648203f674a00a9e8836f009d507e            |
exit=2
```

Tests cover known-answer routine/opportunistic histories (including fewer
than three years and late-accepted history), roles, configurable window and
thresholds, amendment supersession timing, liquidity, no look-ahead (windows
14/30/45 with and without filings accepted after the as-of date), terms
summing to the total (Hypothesis), and reproduction from a copied directory.

`make lint test`: `All checks passed!`, `91 passed in 46.87s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m4-test-gate.txt`:

```text
tests/invariants/test_synthetic_sequences.py::test_independent_seeded_sequences:
    - 10000 passing, 0 failing, and 0 invalid test cases
tests/signals/test_clusters.py::test_score_terms_sum_to_total:
    - 10000 passing, 0 failing, and 426 invalid test cases
91 passed in 228.36s (0:03:48)
```

Limitations: scoring weights are judgement-based defaults, not fitted or
backtested (backtesting is v0.3). Liquidity is unknown unless a CSV is
supplied. Routine classification has never been run on real multi-year data.

### Milestone 5: alerts passed on fixtures

Added `alerts/engine.py` (cluster-buy and informational held-name-selling
rules, state-change decisions, persisted `alerts` and `alert_deliveries`
tables, retry with backoff, quiet hours, dry-run isolation, daemon loop),
`alerts/channels.py` (stdout, SMTP email, Slack webhook, ntfy; all
configuration from environment variables), `alerts/runner.py` (ingest, detect,
fire; recorded as `alerts.run`), `configs/alerts.yaml`, and the CLI commands
`apex-mm alerts run [--dry-run]` and `apex-mm alerts daemon --interval 900`.
No real channel was contacted: email, Slack and ntfy are tested with fake
transports only.

Gate commands (outputs in `artifacts/m5/`):

```text
apex-mm alerts run --dry-run --as-of 2026-03-31 --db artifacts/m5/apex.sqlite --from-dir tests/fixtures/synthetic/edgar/submissions
apex-mm alerts run --dry-run --as-of 2026-03-31 --db artifacts/m5/apex.sqlite
apex-mm alerts run --dry-run --as-of 2026-03-31 --db artifacts/m5/apex.sqlite --from-dir tests/fixtures/synthetic/edgar/extra
```

Run 1 printed exactly one alert (1,669 bytes, `run1.stdout.txt`):

```text
[APEX insider alert] NEW cluster buy SYNW: 4 insiders, $934,000.00
Synthetic Widgets Corp (CIK 0009900001) | rule cluster-buy | as of 2026-04-01T03:59:59Z | window 30 days
Research signal only. Not investment advice; no order is placed.
Filings accepted 2026-03-03T22:05:00Z to 2026-03-20T21:30:00Z
Score 6.9707 = breadth 1.3333 + seniority 1.8667 + dollar_size 1.2794 + relative_size 0.4913 + opportunistic_share 2.0000 + liquidity 0.0000
Flags: liquidity unknown: no average daily dollar volume supplied
Buyers:
 - Doe Alex (ceo, officer, director; Chief Executive Officer), opportunistic, insufficient history: $250,000.00
   trade 2026-03-02, accepted 2026-03-03T22:05:00Z: 10000 @ 25.00 = $250,000.00
   https://www.sec.gov/Archives/edgar/data/9900001/000999999926000001/0009999999-26-000001-index.htm
 ... (CFO, director, and 10% owner fund with its GP, each with trade, acceptance, amount and link)
```

Run 2 printed nothing (`run2.stdout.txt` is 0 bytes; stderr summary
`"fired": 0`). Run 3, after one more qualifying filing, printed exactly one
escalation:

```text
[APEX insider alert] ESCALATION cluster buy SYNW: 5 insiders, $1,015,000.00
Score 7.6468 = breadth 1.6667 + seniority 2.0000 + dollar_size 1.2871 + relative_size 0.6930 + opportunistic_share 2.0000 + liquidity 0.0000
Escalation: new members Kim Finley; new thresholds value>=1000000
```

Tests cover dedupe, escalation, restart safety (deferred deliveries sent by a
fresh process without refiring), channel failure (recorded with attempts and
error, retried next pass, abandoned after the total limit), quiet hours
(push deferred, stdout printed), dry run sending nothing and keeping state
separate from live, rule filters (watchlist, CEO/CFO, opportunistic-only,
thresholds), the informational selling rule with its 10b5-1 label, secrets
not echoed in channel errors, daemon heartbeat and capped backoff, and
registry recording.

`make lint test`: `All checks passed!`, `104 passed in 57.88s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m5-test-gate.txt`:

```text
tests/invariants/test_synthetic_sequences.py::test_independent_seeded_sequences:
    - 10000 passing, 0 failing, and 0 invalid test cases
tests/signals/test_clusters.py::test_score_terms_sum_to_total:
    - 10000 passing, 0 failing, and 433 invalid test cases
104 passed in 496.34s (0:08:16)
```

The gate's wall time varied from 228 s (M4) to 496 s here with no change to the
gated tests; this host's load was not controlled.

Limitations: no real SMTP server, Slack workspace or ntfy topic was used. The
daemon has only been run in tests (`max_passes`), not as a long-lived process.
Live polling depends on the unverified live EDGAR path.

## v0.2 acceptance summary

H1–H9, M3, M4 and M5 gates passed on this Windows host, each with a commit.
**Live EDGAR ingestion verified: no** (2026-11-23): `APEX_SEC_USER_AGENT` is
not configured, so no SEC request was sent. CI results are unverified. Next
milestone: v0.3 signal backtest, after live ingestion is verified.

| Phase | Acceptance check |
|---|---|
| Exchange | FIFO, amendments, conservation and deterministic randomized replay |
| Environment | Gym API, accounting, queue, latency and hard risk tests |
| Baselines | Matched scenario comparison and analytical quote checks |
| PPO | Train, checkpoint, reload and evaluate on separate seeds |
| Research | Paired comparisons, stress scenarios and separately trained ablations |
| Terminal | Render dashboard using generated outputs |
| Performance | Measure normal and burst service time, throughput and memory |

The repository began with an empty Python 3.12.3 virtual environment and an NVIDIA RTX 3050 (8 GiB). Development uses synthetic order flow throughout.

## Milestone evidence

| Milestone and files | Verification and observed result | Limitation and next milestone |
|---|---|---|
| 1. Exchange objects and matching in `exchange/`, `tests/test_exchange.py` | 10 pytest cases passed, including a deterministic 3,000-order price and quantity invariant check. | In-memory order and trade archives grow with session length. Next integrated market events. |
| 2. Tape, ledger, Gym environment, risk controls and YAML in `simulator/`, `environments/`, `risk/`, `configs/` | 20 cumulative tests passed, including Gymnasium's checker, terminal cash reconciliation and stale/post-only risk rejection. | Synthetic depth and synchronized refresh. Next compared classical strategies. |
| 3. `baselines/policies.py`, `analytics/performance.py`, `training/evaluate.py` | 23 cumulative tests passed. Matched stable seed 50000 produced 77.92, 58.00 and 58.00 ticks for fixed, skew and AS. | Single-session demonstration only. Next trained PPO. |
| 4. `training/train.py`, reference policy and stage logs | 24 cumulative tests passed including save/load/inference. PPO completed 8,192 transitions. An independent full retrain reproduced all 12 policy tensors exactly. | CPU tested. Checkpoint resume starts fresh market sessions. Next evaluated frozen policies. |
| 5. `training/experiments.py`, registry, pilot CSVs, `scripts/report.py`, research report | Completed 1,312 holdout sessions and 262 paired comparisons, followed by 48 matched-size controls. Seven stress interventions and eight research experiments documented. | Synthetic pilot with limited seeds. Next connected the dashboard. |
| 6. `dashboard/app.py`, README screenshots | Headless Chromium advanced the live simulation and opened all six workspaces against actual artifacts. Saved market and comparison screenshots. | Stored comparison paths cover the first holdout seed per scenario. Next profiled the implementation. |
| 7. `scripts/benchmark.py`, benchmark JSON and profiles | Profiled 768 steps, then removed redundant best-price lookups. Normal p99 7.47 µs and burst completion p99 333.23 µs in the final measurements. | Host-specific timings. C++ acceleration deferred. |

## Final checks and open validation

The final 28-test suite adds adversarial mid-touch, cancel-latency, queue replacement and size-limit checks. Ruff passes. The 67-package environment passed the isolated dependency check. An inherited ROS Python path exposes unrelated plugins in the host shell. Use a clean shell or unset `PYTHONPATH` for installation verification. The Make test command disables external pytest plugin autoload.

Historical calibration, larger held-out studies and GPU performance validation remain future work. The host lacked a Docker executable. The saved policy and experiments run locally without Docker.

## Account analytics extension

Added a local read-only SnapTrade account terminal, individual execution CSV ingestion, historical quote adapters for IBKR TSE and Alpaca US equities, and midpoint matching using earlier quotes. The 18 additional cases cover provider request contracts and comparison failures. Browser verification exercised file upload, matching and report download. Personal account authorization and market-data entitlements remain required for live checks. See [account analysis](accounts.md).

## Kalshi engine (2026-12-30)

Added `src/apex_mm/kalshi/`, `apex-mm kalshi ...`, `configs/kalshi.yaml` and a dashboard. On Linux
with Python 3.12, `ruff` passed and the full suite gave 134 passed (104 existing, 30 new). The
Kalshi tests also passed with the 10,000-example Hypothesis profile.

**Live Kalshi data verified: no.** The development session could not reach the Kalshi API, so the
parser follows its published documentation and all results use synthetic markets. Next: run
`apex-mm kalshi probe`, then record a week of books and replay them.


## v0.3

### Milestone 6: signal backtest engine passed on synthetic worlds (real-data study pending)

**Real-data study: pending.** Exact blockers, from the commands run on
2026-11-25 (`artifacts/m6/real-data-blockers.txt`):

```text
$ apex-mm sec probe
| Invalid value: Set APEX_SEC_USER_AGENT to a descriptive name and contact    |
| email, for example 'ApexResearch admin@yourdomain'. It is read from the     |
exit=2
$ apex-mm prices fetch --symbols IJH --start 2006-01-01 --end 2026-09-30
| Invalid value: set APCA_API_KEY_ID and APCA_API_SECRET_KEY to fetch Alpaca  |
exit=2
$ apex-mm signals backtest --db artifacts/m6/real.sqlite
| Invalid value: real-data backtest blocked: insider store                    |
| artifacts\m6\real.sqlite has no Form 4 filings (ingest a backfill first;    |
| live SEC access needs APEX_SEC_USER_AGENT); no cached daily bars for        |
| benchmark IJH in data\prices\daily (apex-mm prices fetch needs              |
| APCA_API_KEY_ID/APCA_API_SECRET_KEY); securities file missing:              |
| data/reference/securities.csv; shares file missing:                         |
| data/reference/shares.csv                                                   |
exit=2
```

No SEC data set was downloaded (SEC asks automated clients for a contact
User-Agent and none was configured), no price vendor credentials exist in this
environment, and no synthetic data was substituted for the real study. To
unblock: set `APEX_SEC_USER_AGENT`, download the SEC Insider Transactions Data
Sets and ingest them (`apex-mm ingest edgar --from-dataset`, with acceptance
times), set Alpaca keys and `apex-mm prices fetch` the universe plus IJH,
build `data/reference/securities.csv` and `shares.csv` (XBRL company facts),
then run `apex-mm signals backtest` (in-sample) and, once, `--holdout`.

Added `data/providers/bars.py` (CSV bar cache, read-only Alpaca daily bars),
`data/reference.py` (sector/exchange, point-in-time shares from SEC company
facts, market cap), `signals/events.py` (filing-by-filing event replay over
the M4 rule), `signals/backtest.py` (engine), `signals/synthetic_world.py`
(labeled known-answer worlds), `signals/backtest_run.py` (registry run,
holdout ledger, multiple-testing record, `signals.backtest` reproducer),
`signals/backtest_report.py`, `configs/backtest.yaml`, and the commands
`signals backtest`, `signals backtest-report`, `prices fetch`.
`detect_clusters` gained an optional single-issuer filter (default unchanged).

Gate runs (all SYNTHETIC, `artifacts/m6/`, registry `artifacts/m6/apex.sqlite`):

```text
apex-mm signals backtest --synthetic-world 11 --effect 0.04 --holdout --db artifacts/m6/apex.sqlite --report artifacts/m6/report-planted.md
apex-mm signals backtest --synthetic-world 12 --holdout --db artifacts/m6/apex.sqlite --report artifacts/m6/report-null.md
apex-mm signals backtest --synthetic-world 13 --trade-lag-days 4 --pre-filing-move 0.05 --db artifacts/m6/apex.sqlite
apex-mm signals backtest --synthetic-world 13 --trade-lag-days 4 --pre-filing-move 0.05 --diagnostic-trade-date --db artifacts/m6/apex.sqlite
```

Pre-holdout, benchmark reference, all events (from the generated reports):

```text
world             h   events  mean     95% CI (month bootstrap)   p
planted (+4.08%)  21  297     +0.0422  [+0.0310, +0.0534]         <0.0001   truth net of cost +0.0383
null              21  303     -0.0133  [-0.0244, -0.0026]         0.0201    truth -0.0025
trap, acceptance  21  301     +0.0026  [-0.0099, +0.0152]         0.6800    truth -0.0025
trap, trade date  21  302     +0.0508  [+0.0376, +0.0639]         <0.0001   (look-ahead diagnostic)
```

The null world shown (seed 12) is itself a 5%-level false positive in the
negative direction at 21 days (its permutation test gives one-sided p 0.978,
placebo p 0.29). Rates over many seeds (`scripts/m6_known_answer_rates.py`,
`artifacts/m6/known-answer-rates.json`):

```text
"null_seeds": 400, "null_rejection_rate_p_lt_0.05": 0.065,
"planted_seeds": 40, "planted_ci95_coverage": 0.925, "planted_mean_error": 0.0016
```

The month-clustered test is slightly liberal at this size (6.5% vs 5%;
binomial SE about 1.1 points), and bootstrap coverage is 92.5% vs 95%.

**Power finding.** In the planted world, the frozen primary test (63 days,
mid-cap, holdout) was *not* significant: 29 mid-cap holdout events, mean
+0.0176, p 0.61, although all holdout events at 63 days gave +0.0382
(p 0.049). With a few dozen holdout events in a bucket, a real 4% effect is
often undetectable at 63 days. The real study should count primary-bucket
events before freezing; a null holdout from a small sample is weak evidence
either way.

A repeated `--holdout` with the same configuration and data was refused
(`planted-repeat-holdout.txt`): `holdout already evaluated for this frozen
configuration and data in run a872f9eecdb7499281dede10bc66a0d4`. `apex-mm
reproduce a872f9ee…` returned `identical: true`. `docs/SIGNAL_BACKTEST.md`
was generated by `apex-mm signals backtest-report` from that synthetic run
and says so at the top.

Tests (`tests/signals/test_backtest.py`, 28): clustered t and month bootstrap
against hand values; entry timing (pre-open, exactly 09:30, after close,
weekend, delay, halted bar); costs once; drop reasons; planted effect inside
its CI (single seed, and coverage over 12/40 seeds); null rejection rate over
80/400 seeds within [1%, 10%]; look-ahead trap; pre-holdout results identical
after corrupting every post-cut price and with the holdout included; holdout
once per configuration; synthetic and store-based reproduction, with loud
failure after the insider store changes; event replay on the M4 fixtures
(SYNW fires at `2026-03-11T22:00:00Z`, 3 insiders, $404,000, and not one
second earlier); bar cache validation; Alpaca adapter with a fake session;
company-facts shares dated by filing date.

`make lint test`: `All checks passed!`, `132 passed in 56.01s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m6-test-gate.txt`:

```text
    - 10000 passing, 0 failing, and 0 invalid test cases
    - 10000 passing, 0 failing, and 421 invalid test cases
132 passed in 256.57s (0:04:16)
```

### Milestone 7: portfolio analytics passed on synthetic inputs (real holdings pending)

**Real holdings and prices: pending.** `apex-mm portfolio snapshot --snaptrade`
(saved in `artifacts/m7/snaptrade-blocker.txt`):

```text
| Invalid value: set APEX_SNAPTRADE_CLIENT_ID and APEX_SNAPTRADE_CONSUMER_KEY |
exit=2
```

Real bars are blocked as in M6 (no Alpaca credentials), and no real holdings
CSV was supplied. Black–Litterman is disabled because no real holdout exists.

Added `portfolio/snapshot.py` (CSV and read-only SnapTrade positions into one
`holdings_snapshots` table), `accounts/providers.positions` (read-only
`get_all_account_positions`; the hygiene test's allowed surface now includes
it), `portfolio/returns.py`, `portfolio/risk.py`, `portfolio/optimize.py`,
`portfolio/walkforward.py`, `portfolio/analytics_run.py` (run kinds and
reproducers `portfolio.risk`, `portfolio.optimize`, `portfolio.backtest`),
`portfolio/synthetic.py`, `configs/portfolio.yaml`, and commands `portfolio
snapshot|risk|optimize|backtest`.

Gate commands (SYNTHETIC inputs generated by `portfolio.synthetic.write_world`
into `artifacts/m7/synthetic/`, benchmark and calendar `SYNMID`):

```text
apex-mm portfolio snapshot --csv artifacts/m7/synthetic/holdings.csv --as-of 2026-10-30 --base-currency CAD --db artifacts/m7/apex.sqlite
apex-mm portfolio risk|optimize|backtest --snapshot eebe5f8d586e4cff98ac8c5a91b71404 --config artifacts/m7/portfolio-synthetic.yaml --bars artifacts/m7/synthetic/bars --securities artifacts/m7/synthetic/securities.csv --db artifacts/m7/apex.sqlite
apex-mm reproduce <each run id> --db artifacts/m7/apex.sqlite      # identical: true (3/3)
```

Observed (synthetic portfolio, CAD base, eight assets in CAD and USD):

```text
value 59291.89 CAD; annual vol 0.1795; sum of risk contributions 0.1795; beta 0.851
Ledoit-Wolf shrinkage 0.0568; window rows 252, complete 249, dropped 3 (planted gap)
1-day 95% VaR/CVaR  historical 0.0184/0.0234  parametric 0.0190/0.0238  Monte Carlo 0.0190/0.0237
1-day 99% VaR/CVaR  historical 0.0252/0.0321  parametric 0.0267/0.0306  Monte Carlo 0.0267/0.0305
HHI 0.180 (effective positions 5.57), top-5 weight 0.828; max drawdown -0.230 (2025-12-01 to 2026-06-30)
optimizers (cap 25%): min variance vol 0.1527, turnover 0.346; risk parity 0.1632, 0.282; mean-variance 0.1837, 0.440
Black-Litterman: disabled - no completed real-data backtest with a holdout evaluation (M6 pending)
walk-forward 2022-12-21..2026-10-30 (ann return / vol / max DD / mean one-way turnover):
  minimum_variance -0.0766 / 0.1543 / -0.484 / 0.053
  risk_parity      -0.0610 / 0.1631 / -0.460 / 0.039
  mean_variance    -0.0904 / 0.1805 / -0.516 / 0.175
  equal_weight     -0.0546 / 0.1719 / -0.447 / 0.039
  benchmark        -0.0885 / 0.1694 / -0.444 / 0
```

These are properties of a random synthetic world, not evidence about any
strategy. Tests (`tests/portfolio/test_analytics.py`): two-asset minimum
variance closed form; risk parity equal contributions to 1e-6; contributions
sum to volatility (Hypothesis); Ledoit–Wolf equal to an independent loop
implementation; EWMA limit; normal-sample VaR/CVaR within 1% (historical) and
2% (Monte Carlo) of theory, parametric exact; FX conversion and gap handling
by hand; corporate-action flag; no parity assumption; walk-forward weights
unchanged when later rows change and equal-weight returns by hand; costs on
the traded fraction; SnapTrade rows and the shared snapshot table; signal gate
reads only real holdout runs; reproduction of risk and walk-forward runs and
loud failure after a bar file changes. The existing to-the-cent valuation test
still passes.

`make lint test`: `All checks passed!`, `154 passed in 52.13s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m7-test-gate.txt`:

```text
    - 10000 passing, 0 failing, and 0 invalid test cases
    - 10000 passing, 0 failing, and 0 invalid test cases
    - 10000 passing, 0 failing, and 417 invalid test cases
154 passed in 308.66s (0:05:08)
```

### Milestone 8: integer cash ledger and re-check of the archived study passed

`simulator/account.py` now keeps cash and fees as integers in hundredths of a
tick (rounding rule in DECISIONS). New `tests/invariants/test_integer_ledger.py`:
exact cash identity after any fill sequence, each fee applied once,
`Equity = Cash + Inventory × Mid` with no tolerance and a whole number of units,
realized + unrealized = gross exactly, and deterministic sessions that
reconcile to the unit after terminal liquidation.

Re-run of the archived study (same reference policy, sha256 `3be081b9…80a3`,
same seeds 50000–50015, same configs, six variants retrained), into a new
directory; `experiments/pilot/` was not modified:

```text
python -m apex_mm.training.experiments experiments/integer-ledger-2026-11-25 --reference artifacts/reference --seeds 16
{"completed": "experiments\integer-ledger-2026-11-25", "episodes": 1312, "paired_comparisons": 262}   real 3m56.574s
python scripts/size_control.py experiments/integer-ledger-2026-11-25                                    real 0m54.360s
python scripts/compare_ledger_study.py experiments/pilot experiments/integer-ledger-2026-11-25 artifacts/m8
```

Result (`artifacts/m8/comparison.md`, `comparison.json`, `diff-*.csv`,
`paired-conclusions.csv`):

```text
strategy      episodes  max |dPnL|   episodes > 1e-6
as/fixed/skew   256 each  < 1.3e-10   0
ppo             256       1.9e-10     0
seed23/seed31/high_penalty/zero_penalty/masked  48 each  <= 1.7e-10  0
scaled          48        248.24      38
paired comparisons 262; conclusion changes (95% interval verdict) 0
headline stable PPO - skew P&L: +1.0275 [-18.18, +20.24], unchanged
size control (skew at size 2): 54.15, unchanged
```

All differences except the `scaled` variant are float rounding (≤ 2e-10 ticks).
Control (`scripts/m8_scaled_control.py`, `artifacts/m8/control/summary.txt`):
retraining `scaled` on this host with the archived float ledger reproduces the
archive exactly (0/48 episodes differ), and retraining with the integer ledger
reproduces the re-run exactly (0/48). The change is therefore caused by the
ledger switch, not by host or training nondeterminism; rounding-level reward
differences presumably change that variant's PPO training path. Its estimates
moved substantially while every verdict stayed inconclusive:

```text
scaled - ppo P&L     archived   integer-ledger [95% interval]
stable               +0.300     +5.845 [-15.12, +26.81]
switching            +6.062     -7.183 [-31.25, +16.88]
vol_x1.7            +25.445     +0.368 [-57.14, +57.88]
scaled mean P&L      stable 34.68 -> 40.23, switching 30.54 -> 17.30, vol_x1.7 145.87 -> 120.79
```

Conclusion: no reported conclusion changes; the README headline numbers are
unchanged. The volatility-scaled-penalty ablation is sensitive to
rounding-level reward perturbations, so its point estimates (e.g. in
`docs/results.md`) should be read as one training draw. README gained a dated
note; archived reports were not edited.

`make lint test`: `All checks passed!`, `160 passed in 52.43s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m8-test-gate.txt`:

```text
tests/invariants/test_integer_ledger.py::test_cash_identity_equity_reconciliation_and_single_fees:
    - 10000 passing, 0 failing, and 925 invalid test cases
160 passed in 236.41s (0:03:56)
```

### Milestone 9: recommendations passed on synthetic inputs (real data pending)

**Real-data recommendations: pending** (`artifacts/m9/real-data-blocker.txt`):

```text
$ apex-mm recommend --top 10 --as-of 2026-11-24
| Invalid value: recommendations blocked: insider store                       |
| artifacts\m9\real.sqlite has no Form 4 filings (live SEC access needs       |
| APEX_SEC_USER_AGENT); no cached daily bars in data\prices\daily (apex-mm    |
| prices fetch needs APCA_API_KEY_ID/APCA_API_SECRET_KEY); securities file    |
| missing: data\reference\securities.csv; shares file missing:                |
| data\reference\shares.csv                                                   |
exit=2
```

Added `signals/recommend.py` (universe, fit adjustment, explanation objects,
evidence labels, text rendering, `signals.recommend` run and reproducer),
`configs/recommend.yaml`, `apex-mm recommend --top N --as-of DATE`
(`--snapshot` for portfolio fit, `--json` for JSON) and
`scripts/m9_synthetic_inputs.py`.

Gate run on SYNTHETIC filings, bars and holdings (`artifacts/m9/`):

```text
apex-mm recommend --as-of 2026-09-30 --top 10 --config artifacts/m9/recommend-synthetic.yaml --snapshot <id> --bars artifacts/m9/synthetic/bars --securities artifacts/m9/synthetic/securities.csv --shares artifacts/m9/synthetic/shares.csv --db artifacts/m9/synthetic/apex.sqlite
!! Research output only, not investment advice. Rankings are hypotheses for further research; ...
!! UNVALIDATED: no completed real-data signal backtest exists; this ranking has no historical evidence behind it.
1. MIDB Synthetic MIDB [unvalidated] cluster score 5.9842, fit-adjusted 5.7596
   what-if at an illustrative 5%: vol 0.1210 -> 0.1155; risk share 0.007; closest holding HOLD2 (corr 0.11)
2. MIDA Synthetic MIDA [unvalidated] cluster score 5.9842, fit-adjusted 2.5041
   what-if at an illustrative 5%: vol 0.1210 -> 0.1221; risk share 0.059; closest holding HOLD1 (corr 0.99)
excluded: BIGC market cap 59,319,993,843 outside [2e9, 1e10); ILLQ average dollar volume 33,465 below 5,000,000;
          OTCX exchange OTC not in filter; HOLD1 already held
apex-mm reproduce <run> -> "identical": true
```

The cluster that completes after the as-of cut (LATE, final filing 00:30 New
York on the next day) is absent, and prices after the as-of date (planted at
100× in the fixture) never appear. The first run of this command used a
Ledoit–Wolf fit whose shrinkage depended on the candidate, so the "before"
volatility differed between candidates (0.1274 vs 0.1212); the fit now uses
the sample covariance and a test asserts equal "before" values.

Tests (`tests/signals/test_recommend.py`, 6): universe filters with reasons;
a candidate nearly identical to the largest holding is penalised below an
otherwise identical one; no look-ahead in clusters, members or prices;
UNVALIDATED with no backtest and with only a synthetic one, WARNING after a
real unsupported holdout; text output starts with the disclaimer; the run
reproduces, is unaffected by later evidence, and fails after the store changes.

`make lint test`: `All checks passed!`, `166 passed in 31.10s`.
`make test-gate GATE_OUTPUT=artifacts/gate/m9-test-gate.txt` (the first
attempt was interrupted when the session ended; this is the complete re-run):

```text
    - 10000 passing, 0 failing, and 925 invalid test cases
    - 10000 passing, 0 failing, and 0 invalid test cases
    - 10000 passing, 0 failing, and 0 invalid test cases
    - 10000 passing, 0 failing, and 417 invalid test cases
166 passed in 296.25s (0:04:56)
```

## v0.3 acceptance summary (2026-11-25)

M6–M9 gates passed on this Windows host, one commit per milestone on branch
`v0.3`. **Real-data signal backtest: pending.** Blockers: `APEX_SEC_USER_AGENT`
unset (no Form 4 backfill), `APCA_API_KEY_ID`/`APCA_API_SECRET_KEY` unset (no
daily bars), no securities/shares reference files, and
`APEX_SNAPTRADE_CLIENT_ID`/`APEX_SNAPTRADE_CONSUMER_KEY` unset (no real
holdings). There is therefore no finding, positive or null, about insider
clusters in the owner's universe; all M6, M7 and M9 numbers above are
synthetic. M8 used the project's own simulator and is a real result. CI and
the Ubuntu path were not run from this host.

## v1.0 "Challenger" (branch `v1.0`, based on unmerged `v0.3`)

Started 2026-11-27 on Windows. Real-data inputs remain unavailable (no
`APEX_SEC_USER_AGENT`, Alpaca or SnapTrade credentials), so W1/W2 decisions on
this host are `pending-real-data`; see `docs/DECISIONS.md` (v1.0).

### Step 1: champion/challenger harness and decision records passed

`apex-mm challenge --domain signals|portfolio|mm --challenger X` (module
`apex_mm.challenge`) evaluates a registered challenger against the domain
champion on the frozen holdout, applies the adoption rule, stores a
`challenge.<domain>` run, a `decisions` row and a `challenge_evaluations`
ledger entry, and appends a generated record to `docs/DECISIONS.md`.
`apex-mm reproduce` re-runs it. Evidence: `artifacts/v1/step1/`, registry
`artifacts/v1/registry.sqlite`.

Trivial challengers (commands as run, outputs saved beside them):

| Command | Evidence | Rule | Decision | Paired diff [95% CI] | Tail diff | Clusters |
|---|---|---|---|---|---|---|
| `challenge --domain mm --challenger identity` | simulation | reject | reject | 0.0000 [0.0000, 0.0000] ticks | 0.00 | 64 seeds |
| `challenge --domain mm --challenger fixed` | simulation | reject | reject | −16.4669 [−22.1777, −11.1094] ticks | −30.44 | 64 seeds |
| `challenge --domain signals --challenger cash --synthetic-world 11 --effect -0.4` | SYNTHETIC | adopt | pending-real-data | +0.3664 [+0.3157, +0.4236] | +0.6355 | 16 months |
| `challenge --domain signals --challenger cash --synthetic-world 11 --effect 0.4` | SYNTHETIC | reject | pending-real-data | −0.4680 [−0.5763, −0.3583] | +0.0560 | 20 months |

The champion copy is rejected with an exactly-zero interval; fixed quotes lose
to inventory skew over the 64 holdout seeds (bootstrap P(underperform) 1.000)
and have a worse tail (CVaR5% −42.77 vs −12.33 ticks); "select nothing" wins
only in the world with a planted negative post-filing drift. Both synthetic
signal records leave the champion unchanged. A second `mm fixed` evaluation on
the same holdout was refused (exit 2, "already evaluated … in run
2ee5c093617543e092110bb72e171895"), and `apex-mm reproduce
2ee5c093617543e092110bb72e171895` returned `identical: true` with output hash
`29f4541b…05bb35`. Unit tests (`tests/challenge/test_harness.py`, 15) cover
the rule on constructed known answers: better mean with a worse tail is
rejected, fewer than 8 clusters is rejected, and duplicating observations
inside a cluster leaves the CI unchanged.

Gates (`artifacts/v1/step1/make-lint-test.txt`, `artifacts/v1/step1/test-gate.txt`):

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
181 passed in 59.68s
make test-gate: 181 passed in 234.99s (0:03:54)
```

### Step 2: W1 L0/L1 features and purged walk-forward passed on synthetic worlds (real data pending)

Added point-in-time event features (`apex_mm.signals.features`), store purchase
records with point-in-time routine status (`signals.purchases`), layers L0
(`l0_cluster`, `l0_formula`) and L1 with exact decompositions
(`signals.layers`, `configs/layers.yaml`), purged walk-forward / purged
K-fold folds (`signals.walkforward`), the pre-holdout layer study
`apex-mm signals walkforward`, a SYNTHETIC transaction-level insider world
(`signals.insider_world`) and layer challengers in the harness
(`--world insider`, `--against`). Evidence: `artifacts/v1/step2/`.

**Real data: blocked** (`artifacts/v1/step2/challenge-real-data-blocked.txt`,
exit 2): "insider store … has no Form 4 filings … live SEC access needs
APEX_SEC_USER_AGENT; no cached daily bars for benchmark IJH … needs
APCA_API_KEY_ID/APCA_API_SECRET_KEY; securities file missing; shares file
missing". `signals walkforward` without a synthetic world exits 2 likewise.

No-look-ahead tests (`tests/signals/test_layers.py`, 13 tests): features of an
event are unchanged when every later open, every same-day-or-later close and
volume, and every later purchase are scrambled or removed; the pre-holdout
walk-forward study is byte-identical when all holdout-period prices are
scrambled and holdout events and purchases are dropped; folds are disjoint,
purged and embargoed (Hypothesis, 300 examples in `make test`, 10,000 in the
gate); a single lucky trade is shrunk to 1/6 of its distance from the
population mean. Mutation check (run once, not committed): making the price
context include the acceptance day, letting the track record see unrealized
outcomes, letting the population prior see the future, or dating market cap
three days late each made one of these tests fail.

Pre-holdout walk-forward (20-year SYNTHETIC worlds, seed 1000, mid-cap,
h63, 25 bp; 5 folds; month-clustered bootstrap):

| World | cluster_v03 | l0_cluster | l0_formula | l1 | chosen L0 | l1 − l0_cluster [95% CI] |
|---|---|---|---|---|---|---|
| feature (`e65dda3f`) | 0.2199 | 0.2301 | 0.1811 | 0.2467 | l0_cluster | +0.0166 [−0.0111, +0.0435] |
| null (`04c327c9`) | −0.0198 | −0.0111 | −0.0161 | −0.0036 | l0_cluster | +0.0075 [−0.0116, +0.0264] |

Frozen-holdout decisions (recorded in `docs/DECISIONS.md`; all SYNTHETIC, so
every decision is `pending-real-data` and the champion is unchanged):

| Run | Comparison | World | Rule | Paired diff [95% CI] | Tail diff | P(under) | Months |
|---|---|---|---|---|---|---|---|
| `cf8e18ff` | l1 vs l0_cluster | feature | adopt | +0.0445 [+0.0156, +0.0741] | +0.0230 | 0.001 | 102 |
| `cb21ba08` | l1 vs l0_cluster | null | reject | +0.0065 [−0.0092, +0.0217] | +0.0008 | 0.213 | 103 |
| `b26b8177` | l1 vs cluster_v03 (champion) | feature | reject | +0.0165 [−0.0042, +0.0368] | −0.0152 | 0.058 | 102 |

L1 beats L0 where the planted structure exists and not where it does not; it
does not beat the select-everything champion even in the feature world, where
every cluster carries positive planted drift and halving the selection
forgoes some of it (CI includes zero and the tail is worse). Reproductions of
`cf8e18ff` and walk-forward `e65dda3f` returned `identical: true`.

Known-answer rates, l1 vs l0_cluster over 20 further seeds per world
(`scripts/w1_known_answer_rates.py`, `artifacts/v1/step2/rates-l1-vs-l0_cluster.json`):

| World | Adopted | Mean paired diff (SD across seeds) | CIs containing 0 |
|---|---|---|---|
| null | 0 / 20 | +0.0024 (0.0080) | 20 / 20 |
| feature | 12 / 20 | +0.0460 (0.0183) | 4 / 20 |

The rule's size is conservative (0 of 20 under the null) and its power at
these planted effects is 60%; the CVaR check rejects four seeds whose CI
excluded zero. Configurations tried on synthetic holdouts in this step:
layers config 1 (unchanged), worlds as listed; the 10-year calibration
attempts are described in `docs/DECISIONS.md`.

Gates (`artifacts/v1/step2/make-lint-test.txt`, `artifacts/v1/step2/test-gate.txt`):

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
194 passed in 112.27s (0:01:52)
make test-gate: 194 passed in 699.23s (0:11:39)
```

### Step 3: W1 L2 learned layer, calibration and model card passed on synthetic worlds (real data pending)

Added L2 (`apex_mm.signals.l2`, `signals.l2_run`): gradient-boosted trees and
an L2-regularized logistic baseline predicting P(net abnormal return > 0),
trained on purged walk-forward folds, calibration method chosen by
forward-chained OOF validation, ablations and permutation importances;
`apex-mm signals train|score|evaluate`, a generated model card
(`docs/SIGNAL_MODEL_CARD.md`, reliability plot `docs/signal_reliability.png`),
model artifacts with SHA-256 under `artifacts/v1/models/`, and an `l2`
challenger in the harness. Dependency added: scikit-learn 1.9.1. Evidence:
`artifacts/v1/step3/`. Real data remains blocked (`signals train` without a
synthetic world exits 2, "real-data L2 blocked: …", covered by a test).

L2 training on the 20-year SYNTHETIC feature world (seed 1000; pre-holdout
only; holdout from 2014-01-01):

| Run | Horizon | Family | Calibration | n train / OOF | Base rate | OOF Brier | Base-rate Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| `0d6b724b` | 63 | logistic C=0.1 | none | 1171 / 703 | 0.8480 | 0.12437 | 0.13778 | 0.0139 |
| `a734f06e` | 21 | gbt depth 2 | none | 1193 / 716 | 0.9170 | 0.08123 | 0.09045 | 0.0390 |

The forward-chained check chose no recalibration for h63 (mean Brier none
0.10787, sigmoid 0.11705, isotonic 0.11685). Ablations (h63, OOF Brier change
when removed): 52-week distance +0.00950, track record −0.00001, size vs
holdings −0.00010; `dist_high` has the largest permutation importance
(+0.0213). In this world the planted skill signal reaches the model mainly
through distance, not track record. Reproduction of `0d6b724b` retrained
with identical metrics (tolerance 1e-12).

Holdout calibration of the frozen h63 model (`b5c2403d`, evaluated once; a
second request exited 2):

| Bucket | n | Brier | Brier, training base rate | Log loss |
|---|---|---|---|---|
| all | 1192 | 0.12807 | 0.14047 | 0.40384 |
| mid_cap | 378 | 0.12492 | 0.13358 | 0.39965 |
| other_cap | 814 | 0.12954 | 0.14366 | 0.40578 |

Pre-holdout walk-forward with L2 (`22fc80f7` feature, `d591fa14` null): the
better of L0/L1 is L1 in both worlds; l2 − l1 = +0.0300 [−0.0090, +0.0717]
(feature) and +0.0086 [−0.0149, +0.0323] (null).

Frozen-holdout decisions (SYNTHETIC → `pending-real-data`; champion unchanged):

| Run | Comparison | World | Rule | Paired diff [95% CI] | Tail diff | P(under) | Months |
|---|---|---|---|---|---|---|---|
| `e84c8f22` | l2 vs l1 | feature | reject | +0.0093 [−0.0200, +0.0382] | +0.0215 | 0.259 | 102 |
| `62575e07` | l2 vs l1 | null | reject | −0.0123 [−0.0357, +0.0118] | −0.0555 | 0.828 | 103 |
| `07967e5e` | l2 vs cluster_v03 (champion) | feature | reject | +0.0258 [−0.0072, +0.0579] | +0.0063 | 0.064 | 102 |

Known-answer rates, l2 vs l1 over 20 seeds per world
(`artifacts/v1/step3/rates-l2-vs-l1.json`): null 1 / 20 adopted (mean diff
+0.0001, SD 0.0097); feature 1 / 20 adopted (+0.0090, SD 0.0166; 19 of 20 CIs
contain zero). **L2 is rejected against L1**: at this sample size the learned
layer has no reliable advantage over the transparent prior-weighted L1 on the
mid-cap decision bucket, although it calibrates better than a constant on the
holdout. Per the layer rule the simpler layer (L1) is kept. Reproduction of
`e84c8f22` returned `identical: true`.

Gates (`artifacts/v1/step3/make-lint-test.txt`, `artifacts/v1/step3/test-gate.txt`):

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
201 passed in 110.23s (0:01:50)
make test-gate: 201 passed in 879.90s (0:14:39)
```

### Step 4: W2 portfolio engine v2 passed on synthetic universes (real holdings pending)

Added HRP, Marchenko-Pastur denoising, a cap-redistribution helper and the
calibration-gated Black-Litterman view mapping (`apex_mm.portfolio.robust`),
a SYNTHETIC regime-switching fat-tailed universe with known covariance
(`portfolio.universe`), the walk-forward comparison with costs, caps and a
turnover limit plus perturbation and true-risk robustness
(`portfolio.compare`, `apex-mm portfolio compare`), and the harness portfolio
domain. Evidence: `artifacts/v1/step4/`. Real data: blocked
(`challenge-real-data-blocked.txt`, exit 2: no holdings snapshot with daily
bars; SnapTrade/CSV holdings and Alpaca bars not configured). The
`black_litterman_calibrated` challenger refuses to run (exit 2) because no
calibrated signal layer is adopted.

Walk-forward comparison, SYNTHETIC universe seed 1000 (`fa971262`,
2012-12-19 to 2023-06-30 out of sample; 40 assets, cap 10%, 10 bp, max
one-way turnover 0.5; instability = mean L1 weight change over 50 resampled
windows; true vol = sqrt of mean true variance of the chosen weights):

| Rule | Ann. vol | Ann. return | Max DD | Daily CVaR5% | Turnover | Cost | Instability | True vol |
|---|---|---|---|---|---|---|---|---|
| equal_weight | 0.1935 | +0.0241 | −0.4439 | 0.0274 | 0.034 | 0.0098 | 0.000 | 0.1955 |
| min_variance_lw (champion) | 0.1535 | +0.0148 | −0.3291 | 0.0215 | 0.087 | 0.0237 | 0.269 | 0.1525 |
| min_variance_sample | 0.1537 | +0.0142 | −0.3356 | 0.0215 | 0.089 | 0.0243 | 0.271 | 0.1526 |
| min_variance_ewma | 0.1676 | −0.0065 | −0.4048 | 0.0234 | 0.397 | 0.1041 | 1.000 | 0.1652 |
| min_variance_denoised | 0.1564 | +0.0165 | −0.3325 | 0.0219 | 0.094 | 0.0254 | 0.288 | 0.1549 |
| risk_parity_lw | 0.1814 | +0.0215 | −0.4090 | 0.0256 | 0.038 | 0.0110 | 0.082 | 0.1827 |
| hrp | 0.1742 | +0.0166 | −0.4115 | 0.0244 | 0.093 | 0.0251 | 0.210 | 0.1752 |
| hrp_denoised | 0.1764 | +0.0155 | −0.4112 | 0.0249 | 0.075 | 0.0205 | 0.166 | 0.1778 |
| benchmark | 0.1934 | +0.0258 | −0.4381 | 0.0274 | 0 | 0 | | |

Paired monthly comparisons against equal weight (month-block bootstrap, 95%):
champion −(variance) +0.01389 [+0.01133, +0.01661], net return −0.00114
[−0.00458, +0.00222]; HRP −(variance) +0.00712 [+0.00597, +0.00836], net return
−0.00080 [−0.00217, +0.00054]; denoised min-variance +0.01302 [+0.01058,
+0.01564]. Against the benchmark the figures are within 0.0002 of these. Every
risk-based rule lowers variance relative to 1/N; none shows a significant
return difference.

Frozen-holdout decisions vs the champion (holdout 2019-01 to 2023-06, 54
months, metric −annualised realised variance; SYNTHETIC → `pending-real-data`):

| Run | Challenger | Rule | Paired diff [95% CI] | Tail diff | P(under) |
|---|---|---|---|---|---|
| `3b70e66d` | identity | reject | +0.00000 [+0.00000, +0.00000] | 0 | 0.000 |
| `797d55b5` | equal_weight | reject | −0.01400 [−0.01853, −0.01024] | −0.05791 | 1.000 |
| `16844428` | min_variance_sample | reject | −0.00006 [−0.00013, +0.00002] | −0.00025 | 0.927 |
| `5e353858` | min_variance_ewma | reject | −0.00500 [−0.00708, −0.00315] | −0.02060 | 1.000 |
| `f060cf25` | min_variance_denoised | reject | −0.00118 [−0.00192, −0.00051] | −0.00402 | 1.000 |
| `f783955e` | risk_parity_lw | reject | −0.00941 [−0.01271, −0.00671] | −0.04051 | 1.000 |
| `f5a4e0d0` | hrp | reject | −0.00687 [−0.00951, −0.00467] | −0.03090 | 1.000 |
| `18aebd57` | hrp_denoised | reject | −0.00774 [−0.01069, −0.00528] | −0.03496 | 1.000 |

Across 10 further universes (`scripts/w2_seed_rates.py`,
`artifacts/v1/step4/seed-rates.json`) no challenger was adopted; equal
weight, EWMA, risk parity and both HRP variants had CIs entirely below zero
in 10 of 10; sample and denoised min-variance were indistinguishable from the
champion (mean differences −2e-5 and −5e-6; CI below zero in 2 of 10). **The
champion is kept.** HRP is the more stable allocator (instability 0.21 vs
0.27) but in these universes pays for it with about 2 points of extra
volatility; the recommendation engine's portfolio fit is unchanged.
Tests: `tests/portfolio/test_w2.py` (10; HRP = inverse variance on a diagonal
covariance and 1/4 each on two identical blocks, denoised noise = identity
correlation, cap redistribution, view gating, no look-ahead and the turnover
limit in the simulator, true covariance vs a 40,000-day calm sample).

Gates (`artifacts/v1/step4/make-lint-test.txt`, `artifacts/v1/step4/test-gate.txt`).
The first gate run failed one stale step-1 test (`test_unknown_names_are_refused`
expected the portfolio domain to have no challengers); it was updated and both
gates re-run:

```text
.venv/Scripts/python.exe -m ruff check src tests scripts
All checks passed!
211 passed in 449.19s (0:07:29)
make test-gate: 211 passed in 1336.17s (0:22:16)
```

## Decision engine (branch `feature/decision-engine`)

Spec: decision engine, market replay and pre-trade simulation (D0-D8). Evidence is under
`artifacts/decision/`. Simulator tables are SYNTHETIC.

### D0: repository inspection (2026-12-22)

Baseline at `b21dc8c` before any change: `make lint test` = Ruff clean, 211 passed in
298.98 s (`d0/make-lint-test.txt`). The checkout is ahead of the spec's section 3:

| Spec section 3 says | Found |
|---|---|
| Simulator ledger still floats | Already integer hundredths of a tick (M8); D1 only adds bps fees |
| Signal backtest, portfolio analytics, recommendations planned | Built (v0.3), plus L0-L2 signal layers, a challenger harness and portfolio v2 (v1.0) |
| Check whether Alpaca can supply daily prices | Adapter exists (`data/providers/bars.py`); no credentials on this host |
| Real insider data | Still pending: no `APEX_SEC_USER_AGENT` configured |

Known problems, checked on the unchanged code (`scripts/d0_queue_probe.py`, 200 sessions,
seeds 70000-70199, `stable`, skew):

- Queue jump **confirmed**: 12757 of 12757 refreshes with
  the agent behind other orders moved it ahead. Sending it to the back cut mean P&L from
  26.27 to 20.14 ticks per session.
- Fees too low **confirmed**: with 1/2-tick fees mean P&L is -13.79.
- AS ignores fees and the grid stops at 3 ticks: **confirmed** by reading the code.
- Simulator not calibrated: **confirmed**. Float ledger: **already fixed** in M8.

Plan: D1-D8 in order, reusing the registry, holdout ledger, bar store, event builder and
alert delivery; new code in `decision/`, `market/` and `simulator/`.

The test runner now runs independent processes in parallel (`make test JOBS=4`); the same
tests run.

### D1: simulator corrections passed

Background orders now persist between refreshes; shrinking levels lose their newest orders
first and new depth joins the back. Requoting stays cancel/replace. Fees can be charged in
bps of notional and default to Kraken's lowest tier (40/80 bps, `configs/costs.yaml`).
Classical policies can quote any whole-tick offset, and `as-fee` adds the maker fee to the
half-spread. `profile="legacy"` reproduces archived sessions exactly (tested against
`experiments/integer-ledger-2026-11-25`), and archived runs still reproduce under it.

Mean P&L ± SE, ticks per session, 200 paired SYNTHETIC sessions (run `a79bf16b`):

| Policy | legacy | persistent | persistent_keep | persistent_1_2bps | persistent_retail |
|---|---|---|---|---|---|
| fixed | +13.44 ± 2.02 | +11.56 ± 2.02 | +17.75 ± 2.06 | -27.39 ± 1.64 | -124.03 ± 2.38 |
| skew | +26.27 ± 1.58 | +21.42 ± 1.59 | +30.18 ± 1.49 | -14.54 ± 1.27 | -124.03 ± 2.38 |
| as | +19.35 ± 1.87 | +16.82 ± 1.85 | +23.59 ± 1.85 | -22.80 ± 1.54 | -124.03 ± 2.38 |
| as-free | +33.37 ± 1.76 | +28.04 ± 1.81 | +35.95 ± 1.79 | -8.18 ± 1.56 | -150.10 ± 5.63 |
| as-fee | +33.84 ± 1.75 | +28.58 ± 1.79 | +36.25 ± 1.80 | +5.41 ± 0.63 | +0.00 ± 0.00 |
| ppo-archived | +44.68 ± 3.31 | +40.71 ± 3.16 | +47.32 ± 3.28 | -10.18 ± 2.19 | -230.53 ± 4.07 |

Paired difference from skew, 95% interval:

| Rules | fixed | as | as-free | as-fee | ppo-archived |
|---|---|---|---|---|---|
| legacy | -12.8 [-15.4, -10.2] | -6.9 [-9.0, -4.9] | +7.1 [+5.6, +8.7] | +7.6 [+6.1, +9.1] | +18.4 [+13.1, +23.7] |
| persistent | -9.9 [-12.5, -7.2] | -4.6 [-6.8, -2.4] | +6.6 [+4.8, +8.4] | +7.2 [+5.4, +9.0] | +19.3 [+14.4, +24.1] |
| persistent_keep | -12.4 [-15.4, -9.5] | -6.6 [-8.8, -4.4] | +5.8 [+4.0, +7.5] | +6.1 [+4.3, +7.8] | +17.1 [+11.7, +22.5] |
| persistent_1_2bps | -12.8 [-15.4, -10.3] | -8.3 [-10.2, -6.3] | +6.4 [+4.7, +8.0] | +20.0 [+17.6, +22.3] | +4.4 [+1.1, +7.6] |
| persistent_retail | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | -26.1 [-36.6, -15.6] | +124.0 [+119.3, +128.7] | -106.5 [-115.1, -97.9] |

`legacy`: archived rules. `persistent`: queue fixed, old fees. `persistent_keep`: also lets
an unchanged quote keep its place. `persistent_1_2bps`: 1/2 bps. `persistent_retail`: 40/80 bps.

- The queue defect inflated every policy; correcting it costs skew
  4.8 ticks per session.
- At 1/2 bps only `as-fee` stays positive. The archived PPO policy becomes a loser.
- At real retail fees every policy that trades loses more than 120 ticks per session. The
  loss limit (40 ticks) stops nearly all of them after about one fill, which is why fixed,
  skew and AS are identical. `as-fee` quotes too wide to fill and earns exactly 0.
- PPO here quotes up to two units, so its comparison with one-unit baselines is not
  size-matched (D8).

### D2: mathematics passed

`docs/MATH.md`, `apex_mm.decision` and `simulator/hawkes.py`. Every known answer in the
spec's section 5 is a test, plus property tests.

### D3: costs, decisions, tickets and goal odds passed

`apex-mm decide` and `apex-mm simulate-goal`. Tests cover: zero drift always gives `WAIT`
(any spread, volatility or holding, even with zero costs); the entry half-spread is counted
once; stale or future quotes and same-day closes are not used; every size limit binds.
Two bugs were found by these tests and fixed: a linearized standard error let a limit price
hide its uncertainty, and the reported flip threshold ignored limit orders.

Cost finding: a US stock traded from a CAD Wealthsimple account costs about 320 bps per
round trip, 300 of it currency conversion. A 21-day signal needs roughly 344 bps of validated
drift before the engine would act (`d3/decide-wait.txt`, SYNTHETIC quote).

Goal odds for an example of 1,000 to 1,500 in 4 months (`d3/goal-*.json`):

| Sharpe | Vol | P(reach) | P(25% drawdown) | Median |
|---|---|---|---|---|
| 0 | 40% | 0.0643 | 0.463 | 975 |
| 1 | 40% | 0.1651 | 0.284 | 1,114 |
| 1 | 80% | 0.5004 | 0.913 | 1,177 |

Without any return the target needs 125 per month. Suite: 257 passed (`d3/full-suite.txt`).

### D4: market data and replay passed

`market record`, `market verify`, `market synthetic` and `mm replay`. Tests use SYNTHETIC
messages sent through the real recorder (no network): checksum failure, missed trade, missing
file, resync, rebuilt book equals live book, and one hand-worked case per fill rule.
Replays reproduce exactly. A cut in the future never changes earlier fills (property test).

Live Kraken BTC/USD, first 18 minutes (run `57a6dd2f`, `d4/verify-first-20min.json`):
600,012 rows, 250,765 checksums re-verified with 0 failures, 2,171 trades, 0 gaps.
Suite: 285 passed (`d4/make-lint-test.txt`).

### D6: signal evaluation passed on SYNTHETIC worlds; real data pending

`apex-mm backtest --signal insider-cluster|momentum-12-1 [--open-holdout]`. Net excess per
year with doubled costs, 95% interval (`d6/*.json`, all SYNTHETIC):

| World | Verdict | Mean [interval] | Trades |
|---|---|---|---|
| insider, 12% planted effect | validated | +20.2% [+12.3%, +28.7%] | 140 |
| insider, no effect | unvalidated | -11.6% [-16.3%, -7.1%] | 60 |
| momentum, planted drift | validated | +93.1% [+68.0%, +118.0%] | 38 |
| momentum, no effect | unvalidated | -24.1% [-36.1%, -11.6%] | 147 |

Over 96 no-effect worlds the rule validated 0; with costs removed 3 of 96 intervals were
above zero (2.5% expected). Over 16 planted worlds it validated 14 (`d6/worlds.json`). A signal
dated by trade date or using tomorrow's price is rejected with an error.

**Real data: pending.** No Alpaca or SEC settings on this host, so no signal is validated and
`decide` uses zero drift (`d6/real-*-pending.json`).

## Stock outlook and branch merge (2026-12-31)

Merged `backup/decision-engine-2026-12-25` (M6 to D6 plus work in progress) with the Kalshi engine,
and added `apex-mm stocks update|outlook|score` (`decision/outlook.py`). On SYNTHETIC fat-tailed
prices with changing volatility, 80% and 50% ranges held out of sample within 5 and 6 points at
1, 5 and 21 days. **Real stock data verified: no.** No signal is validated, so drift is zero.

## Monte Carlo upgrades (2026-12-31)

`kalshi mispricing` simulates all suggested bets jointly and scales them to a loss limit; new
commands `kalshi touch` and `kalshi average` (`kalshi/simulate.py`). Checked against the binomial
distribution, exact bivariate normal probabilities, the barrier formula and AR(1) variance. The
correlation settings are assumptions, and nothing here has run on live Kalshi data.

## Portfolio plan (2027-01-01)

`apex-mm stocks plan` (`portfolio/plan.py`) turns holdings and the limits in `configs/plan.yaml` into
trades to place by hand. Tested on SYNTHETIC prices only. The exchange rate is typed in, single-stock
buys need a validated signal (none exists), and capital gains tax is not calculated.
