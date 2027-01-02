"""Measure the M6 known-answer rates on SYNTHETIC worlds (same settings as the gate tests)."""

import json
import sys
from pathlib import Path

import numpy as np

from apex_mm.signals.backtest import Backtest, find
from apex_mm.signals.synthetic_world import make_world

ONE = {"horizon": 21, "reference": "benchmark", "bucket": "all", "alpha": 0.05}


def stat(world, **config):
    base = {"holdout_start": world.calendar[int(len(world.calendar) * 0.72)].isoformat(),
            "permutations": 0, "placebo_peers": 0, "horizons": [21], "delays": [0],
            "primary": ONE}
    result = Backtest(world.events, world.bars, world.benchmark, world.master, world.activity,
                      {**base, **config}).run()
    return find(result["results"], split="pre_holdout", horizon=21, reference="benchmark",
                bucket="all", delay=0)


if __name__ == "__main__":
    null = [stat(make_world(s, tickers=120, days=1500, events=220, extra_buys=0), bootstrap=0,
                 cost_bps=0)["p_value"] < 0.05 for s in range(1000, 1400)]
    covered, bias = [], []
    for s in range(100, 140):
        world = make_world(s, effect=0.04, tickers=160, days=1800, events=260)
        row = stat(world, bootstrap=400)
        truth = world.expected_abnormal(21) - 0.0025
        covered.append(row["ci_lo"] <= truth <= row["ci_hi"])
        bias.append(row["mean"] - truth)
    out = {"synthetic": True, "null_seeds": len(null), "null_rejection_rate_p_lt_0.05":
           float(np.mean(null)), "planted_seeds": len(covered),
           "planted_ci95_coverage": float(np.mean(covered)),
           "planted_mean_error": float(np.mean(bias))}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
