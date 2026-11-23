"""Measured synthetic exchange workloads, without training or market-data access."""

import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import psutil

from apex_mm.exchange.order import Order
from apex_mm.exchange.orderbook import OrderBook


def measure(orders: int, burst: bool) -> dict:
    rng = random.Random(71)
    book = OrderBook()
    latency, completion = [], []
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    elapsed = 0
    for first in range(1, orders + 1, 128):
        batch = [
            Order(
                i,
                i,
                rng.choice(["buy", "sell"]),
                "limit",
                10000 + rng.randint(-2 if burst else -20, 2 if burst else 20),
                rng.randint(1, 5),
                "synthetic",
            )
            for i in range(first, min(first + 128, orders + 1))
        ]
        released = time.perf_counter_ns()
        for order in batch:
            start = time.perf_counter_ns()
            book.submit(order)
            end = time.perf_counter_ns()
            latency.append(end - start)
            if burst:
                completion.append(end - released)
        elapsed += time.perf_counter_ns() - released
        memory = process.memory_info()
        peak_rss = max(peak_rss, getattr(memory, "peak_wset", memory.rss))
    return {
        "synthetic": True,
        "orders": orders,
        "seed": 71,
        "orders_per_second": orders / (elapsed / 1e9),
        "service_us": dict(
            zip(["p50", "p95", "p99"], (np.percentile(latency, [50, 95, 99]) / 1000).tolist())
        ),
        "batch_completion_us": dict(
            zip(["p50", "p95", "p99"], (np.percentile(completion, [50, 95, 99]) / 1000).tolist())
        )
        if burst
        else None,
        "peak_rss_bytes": peak_rss,
        "event_log_hash": book.log_hash,
    }


def benchmark(orders: int, output: Path) -> dict:
    if orders <= 0:
        raise ValueError("orders must be positive")
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "limitations": [
            "Synthetic flow, not exchange production performance.",
            "Throughput excludes order generation and RSS sampling; includes timing overhead.",
            "Peak RSS is process-wide Windows high-water mark, otherwise sampled every batch.",
            "Normal and burst workloads share a process; memory peaks are not incremental.",
            "Accepted-command event logging is included; no persistence or network transport.",
        ],
        "normal": measure(orders, False),
        "burst": measure(orders, True),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
