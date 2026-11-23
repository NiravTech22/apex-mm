# Integer exchange validation

Prices and quantities are positive integers. Calls at equal timestamps are
ordered by arrival. A price change or size increase loses queue priority;
a size reduction at the same price retains priority. Market-order residuals
expire. Cancellation leaves the unfilled residual on the archived order.

Accepted submit, cancel, and modify commands are serialized immediately to an
append-only in-memory log. `events` exposes immutable string snapshots;
`OrderBook.replay(events)` reconstructs the book. `log_hash` is SHA-256 over
newline-separated canonical JSON commands. Rejected commands are not recorded.
This is not a durable journal: a caller must save the event snapshots to disk.
All orders, trades, and commands are retained; memory grows with session length.

The synthetic Hypothesis test uses independent seed values from 0 through 9999
and requests 10000 examples, with deterministic generation and no example
database. Each seed generates 32 events with limits, markets, cancels, and
amendments. At each event it checks uncrossed prices, equal executed buy/sell
volume, and filled plus remaining quantity equal to the accepted amended total.
It then checks full replay and repeats the seed for equal hashes. This tests
short sequences extensively, not every possible market history. The original
longer randomized test remains in the suite.

Run `apex-mm bench-exchange --output artifacts/bench/exchange.json`. Both
workloads are labeled synthetic and use the real matching book and event log.
Order generation and memory probes are outside throughput timing. Burst
completion includes waiting behind earlier orders in the batch. On Windows,
RSS is the operating system process high-water mark; elsewhere it is a sampled
estimate. The output states that normal and burst memory peaks share a process.
The older `scripts/benchmark.py` remains available for historical comparison
but reports Python allocation peaks, which are not RSS.
