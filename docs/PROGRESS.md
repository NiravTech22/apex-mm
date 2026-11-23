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
| 7. `scripts/benchmark.py`, benchmark JSON and profiles | Profiled 768 steps, then removed redundant best-price lookups. Normal p99 7.47 Âµs and burst completion p99 333.23 Âµs in the final measurements. | Host-specific timings. C++ acceleration deferred. |

## Final checks and open validation

The final 28-test suite adds adversarial mid-touch, cancel-latency, queue replacement and size-limit checks. Ruff passes. The 67-package environment passed the isolated dependency check. An inherited ROS Python path exposes unrelated plugins in the host shell. Use a clean shell or unset `PYTHONPATH` for installation verification. The Make test command disables external pytest plugin autoload.

Historical calibration, larger held-out studies and GPU performance validation remain future work. The host lacked a Docker executable. The saved policy and experiments run locally without Docker.

## Account analytics extension

Added a local read-only SnapTrade account terminal, individual execution CSV ingestion, historical quote adapters for IBKR TSE and Alpaca US equities, and midpoint matching using earlier quotes. The 18 additional cases cover provider request contracts and comparison failures. Browser verification exercised file upload, matching and report download. Personal account authorization and market-data entitlements remain required for live checks. See [account analysis](accounts.md).

