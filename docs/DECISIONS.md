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
