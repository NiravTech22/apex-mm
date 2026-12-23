"""False-positive and power check of the validation rule on SYNTHETIC worlds.

Runs the whole select-freeze-holdout procedure on many independent worlds without costs
(the setting in which a no-effect world passes most easily) and with the configured costs.

    python scripts/signal_null_worlds.py --worlds 60 --output artifacts/decision/d6/worlds.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from apex_mm.decision import backtest as bt


def one(job):
    signal, seed, effect = job
    config = {**bt.load_config(), "holdout_start": "2018-01-01"}
    source = bt.synthetic_source(signal, seed, effect)
    if signal == "insider-cluster":
        source["world"] |= {"tickers": 120, "events": 300}
    panel, _ = bt.inputs(None, signal, source)
    chosen = bt.select(signal, panel, config)
    result = bt.holdout(signal, panel, config, chosen, chosen["trial_sharpes_daily"])
    free = result["results"]["zero_costs"]["excess_per_year"]
    return {"signal": signal, "seed": seed, "effect": effect, "passes": result["passes"],
            "passes_without_costs": free["lo"] > 0,
            "gross_excess_per_year": free["mean"], "mu_hat": result["drift"]["mu_hat"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(s, 1000 + i, False) for s in bt.SIGNALS for i in range(args.worlds)]
    jobs += [(s, 2000 + i, True) for s in bt.SIGNALS for i in range(args.worlds // 6)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    table = []
    for signal in bt.SIGNALS:
        for effect in (False, True):
            group = [r for r in rows if r["signal"] == signal and r["effect"] == effect]
            table.append({"signal": signal, "planted_effect": effect, "worlds": len(group),
                          "validated": sum(r["passes"] for r in group),
                          "interval_above_zero_without_costs":
                              sum(r["passes_without_costs"] for r in group)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"synthetic": True, "table": table, "worlds": rows}, indent=1),
                           encoding="utf-8")
    print(json.dumps(table, indent=1))
