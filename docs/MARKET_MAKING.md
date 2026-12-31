# APEX-MM: market making, insider signals and account analysis

The original APEX-MM work, kept intact. See the [project overview](../README.md).

APEX-MM is a Python 3.12 research platform for testing market-making policies in a synthetic FIFO exchange. It includes a trained PPO policy, three classical benchmarks, a 1,312-session paired study, and a Streamlit terminal for inspecting executions and results.

**PPO did not establish a consistent advantage.** On 16 unseen stable-market seeds, PPO averaged **34.38** net ticks per session versus **33.35** for inventory skew. The paired difference was **+1.03** (95% interval **−18.18 to +20.24**). PPO also recorded a larger mean maximum drawdown, **45.19 versus 26.83**. At a matched two-unit quote size the skew benchmark averaged **54.15**. [Research report](research.md) · [Scenario results](results.md)

**Integer-ledger re-check (2026-11-25).** The simulator's cash ledger now uses integer hundredths of a tick. Re-running the archived study with the same seeds and configs changed no paired-comparison verdict (0 of 262) and left the figures above unchanged to within 2e-10 ticks. The one exception is the retrained volatility-scaled-penalty ablation: its estimates moved (stable mean P&L 34.68 to 40.23) while staying inconclusive against PPO. [Comparison](../artifacts/m8/comparison.md) · [details](PROGRESS.md)

![Strategy comparison dashboard](comparison.png)

## Run locally

The backend-first expansion is tracked in [PROGRESS](PROGRESS.md). The
historical study below does not establish the new acceptance gates.

The backend CLI provides `apex-mm bench-exchange`. Its measured,
synthetic workloads and replay semantics are documented in
[EXCHANGE](EXCHANGE.md). `apex-mm portfolio import` and `apex-mm reproduce`
provide CSV valuation and integrity-checked replay; see [PORTFOLIO](PORTFOLIO.md).
Portfolio analytics (v0.3) run on holdings snapshots; the HTTP API remains pending (v0.4).

**Insider signals (v0.2).** SEC Form 4 filings are ingested into SQLite, dated
by SEC acceptance time, classified as routine or opportunistic, grouped into
purchase clusters, scored with a term-by-term decomposition, and turned into
alerts. Research output only: nothing places orders. **Live EDGAR ingestion
verified: no (2026-11-23).** No `APEX_SEC_USER_AGENT` was configured, so every
result so far comes from synthetic fixtures. See [SIGNALS](SIGNALS.md).

**v0.3 (2026-11-25).** Added an event-study backtest of insider clusters
(`apex-mm signals backtest`), portfolio analytics on holdings snapshots
(`apex-mm portfolio risk|optimize|backtest`), and research candidates
(`apex-mm recommend`). **Real-data backtest: pending.** No SEC or price-vendor
credentials were available, so there is no measured result about insider
trading. On synthetic known-answer worlds, a planted +4.08% 21-day effect was
recovered as +4.22% [+3.10%, +5.34%]. Null worlds rejected at 6.5% (400 seeds,
nominal 5%), and the look-ahead trap showed a fake +5.08% edge only when events
were dated by trade date ([report](SIGNAL_BACKTEST.md),
[record](PROGRESS.md)). Every recommendation is labeled UNVALIDATED until
a real holdout exists.

```bash
export APEX_SEC_USER_AGENT="YourApp you@yourdomain"   # required for any SEC request
apex-mm sec probe                                      # one request; prints the HTTP status
apex-mm ingest edgar --since 2026-03-01 --live         # or --from-dataset PATH / --from-dir PATH
apex-mm signals transactions --ticker SYNW
apex-mm signals clusters --window 30 --min-insiders 3 --min-value 250000 --as-of 2026-03-31
apex-mm alerts run --dry-run                           # one pass: ingest, detect, fire
apex-mm alerts daemon --interval 900
apex-mm reproduce <run_id>                             # valuation and signals clusters runs
```

**Verified platform.** The current `make lint test` gate was run on Windows 11
Home with Python 3.12.16 in a repository-local `uv` virtual environment, CPU
PyTorch 2.15.0 ([environment record](ENVIRONMENT.md)). The Ubuntu 24.04
instructions below come from the original development host and have not been
re-run for the current code; GitHub Actions is configured for `ubuntu-24.04`,
but its results were not inspected from the development host.

On Windows, use Python 3.12 and a repository-local virtual environment. After
installing `.[dev]` (with the CPU PyTorch index if desired), prepend
`.venv\Scripts` to PATH and run `make lint test`. GNU Make is included in the
Windows development dependencies. Tests clear `PYTHONPATH` and
`AMENT_PREFIX_PATH` and disable automatic pytest plugin loading on both hosts.
`make test` runs a 300-example Hypothesis profile for quick iteration;
`make test-gate` runs the full 10,000-example gate and saves its output to
`artifacts/gate/test-gate.txt`. Gate evidence always comes from `make test-gate`.

Historical Ubuntu 24.04 setup (Python 3.12 with its venv module):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH
python -m pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.lock
python -m pip install --no-deps -e .
python -m pip check
make test
make dashboard-mm
```

Open the local Streamlit URL printed in the terminal. The archived study, training log CSVs and a 176 KB policy ship with the project. Choose **Advance one second** or **Run simulation** in Market microstructure, or select **Strategy comparison** for the held-out paths. The explorer downloads filtered CSVs and Plotly charts support PNG export. The dashboard respects the Streamlit theme setting.

![Simulated order book and trade history](market.png)

## Analyze brokerage executions

Run `make accounts` to open the personal terminal on **http://127.0.0.1:8502**. Connect Wealthsimple or another SnapTrade-supported account through its read-only portal, or import individual fills. Compare prices to historical TSX quotes through IBKR, US quotes through Alpaca, or a timestamped bid/ask file. The report shows signed midpoint cost, quote age, currency, benchmark source and unmatched records. [Account setup, data requirements and methodology](accounts.md)

## Architecture

```text
Seeded background instructions       Policy or classical offsets
             |                                    |
             |                      delayed messages and risk checks
             |                                    |
             +------------ FIFO exchange ---------+
                                |
                      executions and fee ledger
                                |
                      observation, reward, risk
                                |
               PPO training / paired holdout evaluation
                                |
                 experiment registry and dashboard
```

| Component | Responsibility |
|---|---|
| [Exchange](../src/apex_mm/exchange/orderbook.py) | Integer orders, partial fills, market sweeps, cancellation, amendment priority, and trade history |
| [Generator](../src/apex_mm/simulator/market.py) | Five market regimes, exogenous tapes and seven stress interventions |
| [Environment](../src/apex_mm/environments/market_making_env.py) | Gymnasium discrete policy API, delayed messages, observations and terminal liquidation |
| [Risk](../src/apex_mm/risk/risk_engine.py) and [ledger](../src/apex_mm/simulator/account.py) | Exposure limits, stale/volatile quote rejection, average cost and execution fees |
| [Classical policies](../src/apex_mm/baselines/policies.py) | Fixed spread, inventory skew and projected Avellaneda–Stoikov |
| [Training](../src/apex_mm/training/train.py) | Stable then mixed-regime PPO, validation callbacks, checkpoints, TensorBoard and CSV |
| [Evaluation](../src/apex_mm/training/experiments.py) | Independent training replicates, ablations, matched tapes and SQLite experiment registry |
| [Analytics](../src/apex_mm/analytics/performance.py) | Fill-based spreads, inventory holding times, tail metrics and paired intervals |

## Reproduce the study

```bash
source .venv/bin/activate
python -m apex_mm.training.evaluate
make train
make study
python scripts/size_control.py experiments/reproduction
python scripts/report.py experiments/reproduction docs
make benchmark
make lint
```

The default reproduction uses new directories `artifacts/reproduction` and `experiments/reproduction`. For repeated runs set `MODEL` and `STUDY` to fresh paths on the Make commands. The suite retrains six variants in addition to the reference. One completed study writes a manifest, per-session metrics, selected paths, scenario distributions, paired comparisons and an entry in `experiments/registry.sqlite`. The post hoc size control uses 48 additional sessions. The report command regenerates the scenario tables and figure in its specified destination.

Market, reward, risk and training parameters live in [configs](../configs). The pilot used CPU training. To use CUDA, install a compatible CUDA-enabled PyTorch wheel in a separate environment, install `.[dev]`, verify `torch.cuda.is_available()`, and change `device` in `configs/training.yaml`. A configured CUDA device falls back to CPU when unavailable.

```bash
python -m apex_mm.training.train artifacts/parallel --parallel
python -m apex_mm.training.train artifacts/resumed --resume artifacts/reproduction/stable/policy.zip
python -m tensorboard.main --logdir artifacts/reproduction
python -m apex_mm.training.train artifacts/dqn --algorithm dqn
```

Checkpoint resumption restores policy, optimizer and update count and starts fresh simulation sessions. A checkpoint past the curriculum continues in the mixed stage. DQN is an auxiliary discrete-action training option. Published comparisons use PPO. The Dockerfile provides a CPU dashboard entry point. Docker execution remains unverified on the development host.

## Exchange benchmark

Current headline: `apex-mm bench-exchange --output artifacts/bench/exchange.json`
on Windows 11, Python 3.12.16, at commit `3a1f452` (the exchange code has not
changed since). Each workload sends 50,000 synthetic limit orders through the
real matching book **including the accepted-command replay log**. Memory is the
process-wide peak resident set size, sampled in the same process for both
workloads, so the burst peak is not incremental. [Saved output](../artifacts/bench/exchange.json) · [method](EXCHANGE.md)

| Workload | Orders/s | Service p50 / p95 / p99 (µs) | Peak process RSS |
|---|---:|---:|---:|
| Normal | 65,371 | 13.0 / 24.3 / 39.4 | 79.5 MB |
| Burst | 65,226 | 12.9 / 25.1 / 42.0 | 96.2 MB |

Burst batch-completion p99 was 2,866.8 µs. These are single-host development
measurements, not production exchange performance.

**History: pre-replay-log measurements (not comparable).** Before replay
logging existed, `scripts/benchmark.py` on the original development host
reported the table below. It measured a different code path (no command log),
on a different host, and its memory column is Python *traced allocation*, not
RSS. Do not compare either column with the current table.

| Workload (pre-replay-log) | Orders/s | Service p50 / p95 / p99 (µs) | Peak traced allocation |
|---|---:|---:|---:|
| Normal | 315,257 | 1.28 / 5.57 / 7.47 | 16.1 MB |
| Burst | 447,445 | 1.13 / 5.03 / 6.68 | 16.2 MB |

That run's burst completion p99 was 333.23 µs; profiling motivated eliminating
duplicate best-price scans in midpoint reads (379,712 to 331,029 calls on the
same 12-session profile). [Initial results](benchmark.json) · [Final results](benchmark-optimized.json) · [Profile](benchmark-optimized.profile.txt)

## Scope and limitations

The simulator reproduces FIFO execution and inventory accounting under configured synthetic assumptions. Its coordinated background refresh, small quote grid and reliable deep liquidation liquidity affect achievable profits. Policies can alter the displayed midpoint and the queue encountered by later orders. Sixteen market seeds per condition and three training seeds give limited tail and training-stability precision. Historical execution, profitability in live markets and CUDA training performance remain unvalidated. [Research assumptions and failure analysis](research.md) · [Development record](PROGRESS.md)
