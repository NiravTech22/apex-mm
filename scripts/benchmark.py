import argparse
import cProfile
import json
import platform
import random
import time
import tracemalloc
from pathlib import Path

import numpy as np

from apex_mm.exchange.order import Order
from apex_mm.exchange.orderbook import OrderBook
from apex_mm.training.evaluate import environment


def workload(n, burst):
    rng = random.Random(71)
    return [
        Order(
            i,
            i,
            "buy" if rng.random() < 0.5 else "sell",
            "limit",
            10000 + rng.randint(-2 if burst else -20, 2 if burst else 20),
            rng.randint(1, 5),
            "bench",
        )
        for i in range(1, n + 1)
    ]


def measure(n, burst):
    orders = workload(n, burst)
    samples = []
    queued = []
    book = OrderBook()
    start = time.perf_counter_ns()
    for i, o in enumerate(orders):
        begin = time.perf_counter_ns()
        if i % 128 == 0:
            batch_start = begin
        book.submit(o)
        end = time.perf_counter_ns()
        samples.append(end - begin)
        if burst:
            queued.append(end - batch_start)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    tracemalloc.start()
    other = OrderBook()
    for o in workload(n, burst):
        other.submit(o)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    def percentiles(ns):
        return dict(zip(["p50", "p95", "p99"], (np.percentile(ns, [50, 95, 99]) / 1000).tolist()))

    return {
        "orders": n,
        "orders_per_second": n / elapsed,
        "service_us": percentiles(samples),
        "batch_completion_us": percentiles(queued) if burst else None,
        "peak_python_bytes": peak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=Path("docs/benchmark.json"))
    args = parser.parse_args()
    env = environment()
    profile = cProfile.Profile()
    profile.enable()
    for seed in range(12):
        env.reset(seed=seed)
        for _ in range(env.steps):
            env.step(0)
    profile.disable()
    import io
    import pstats

    buf = io.StringIO()
    pstats.Stats(profile, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".profile.txt").write_text(
        buf.getvalue().rstrip() + "\n", encoding="utf-8"
    )
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "normal": measure(args.orders, False),
        "burst": measure(args.orders, True),
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
