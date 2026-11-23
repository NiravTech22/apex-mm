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
| v0.2 | Housekeeping H1–H9; M3 EDGAR Form 4 ingestion; M4 routine/opportunistic classification, clusters, scoring; M5 alerts; registry handlers for signal runs | In progress (this record) |
| v0.3 | Signal backtest (entry strictly after filing, costs, mid-cap buckets, bootstrap CIs, hold-out); portfolio analytics on holdings snapshots (returns, Ledoit–Wolf, VaR/CVaR, risk contributions, concentration, walk-forward optimizers vs baselines); holdings via read-only SnapTrade with CSV fallback; mid-cap recommendation engine with explanations | Not started |
| v0.4 | FastAPI service and background jobs; integer cash ledger then re-run and compare the affected study; stream the exchange command log to disk; RL follow-ups (more than 16 evaluation seeds, matched quote sizes, CUDA training, Docker image); optional C++ matcher only if profiling justifies it | Not started |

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

