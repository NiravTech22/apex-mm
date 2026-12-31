"""Known-answer rates for W1 layer comparisons on labeled SYNTHETIC insider worlds.

For each world (null: no planted effect; feature: planted skill, routine dilution
and 52-week-high depth) and each seed, run the frozen-holdout challenge of a
layer against a baseline in a throwaway registry and count rule outcomes. These
runs validate the machinery's power and size; they are not evidence about real
insider trading. Usage:

    python scripts/w1_known_answer_rates.py --challenger l1 --against l0_cluster \
        --seeds 20 --output artifacts/v1/step2/rates-l1-vs-l0.json
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from apex_mm.challenge.harness import run_challenge
from apex_mm.core.config import load_config

LONG = {"days": 5040, "events": 2400, "start": "2004-01-01", "holdout_start": "2014-01-01"}
WORLDS = {"null": {}, "feature": {"skill_effect": 0.3, "lone_skill_effect": 0.15,
                                   "distance_effect": 0.6}}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenger", default="l1")
    parser.add_argument("--against", default="l0_cluster")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--config", type=Path, default=Path("configs/challenge.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = load_config(args.config)
    report = {"synthetic": True, "challenger": args.challenger, "against": args.against,
              "world_base": LONG, "worlds": {}}
    for name, params in WORLDS.items():
        rows = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            with tempfile.TemporaryDirectory() as tmp:
                result = run_challenge(Path(tmp) / "a.sqlite", settings, "signals",
                                       args.challenger, {"synthetic_world": seed,
                                                         "world": "insider",
                                                         "world_params": {**LONG, **params}},
                                       None, args.against)
            stats = result["record"]["stats"]
            rows.append({"seed": seed, "rule_outcome": stats["rule_outcome"],
                         "mean_diff": stats["mean_diff"], "ci_lo": stats["ci_lo"],
                         "ci_hi": stats["ci_hi"], "tail_diff": stats["tail_diff"],
                         "months": stats["clusters"]})
        diffs = np.array([r["mean_diff"] for r in rows])
        report["worlds"][name] = {
            "params": params, "seeds": len(rows),
            "adopt": sum(r["rule_outcome"] == "adopt" for r in rows),
            "mean_diff_avg": float(diffs.mean()), "mean_diff_sd": float(diffs.std(ddof=1)),
            "ci_contains_zero": sum(r["ci_lo"] <= 0 <= r["ci_hi"] for r in rows),
            "runs": rows}
        print(name, {k: v for k, v in report["worlds"][name].items() if k != "runs"},
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
