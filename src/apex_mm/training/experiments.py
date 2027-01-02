import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import PPO

from apex_mm.analytics.performance import distribution, paired
from apex_mm.baselines.policies import Classical
from apex_mm.simulator.market import REGIMES, STRESSES
from apex_mm.training.evaluate import episode
from apex_mm.training.train import train

SCENARIOS = {name: {"regime": name} for name in (*REGIMES, "switching", *STRESSES)}
SCENARIOS.update(
    {
        "vol_x1.7": {"regime": "volatile", "vol_multiplier": 1.7},
        "lag_0": {"latency_ms": 0},
        "lag_1200": {"latency_ms": 1200},
        "fees_x2": {"maker_fee": 0.08, "taker_fee": 0.24},
    }
)
VARIANTS = {
    "zero_penalty": (17, {"penalty": 0.0}),
    "high_penalty": (17, {"penalty": 0.1}),
    "scaled": (17, {"vol_scaled": True}),
    "masked": (17, {"imbalance": False}),
    "seed23": (23, {}),
    "seed31": (31, {}),
}


def compare(data, lhs, rhs, scenario, metric="pnl"):
    wide = data[data.scenario == scenario].pivot(index="seed", columns="strategy", values=metric)
    return paired(wide[lhs], wide[rhs])


LEGACY = {"profile": "legacy"}  # this study is archived under the pre-D1 rules


def research(out: Path, reference: Path, count: int):
    if count < 2:
        raise ValueError("need multiple seeds")
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    policies = {name: Classical(name) for name in ("fixed", "skew", "as")}
    policies["ppo"] = PPO.load(reference / "policy", device="cpu")
    for name, (seed, config) in VARIANTS.items():
        policies[name] = train(out / "models" / name, seed, config | LEGACY)
    rows, traces = [], []
    for name, model in policies.items():
        configs = (
            SCENARIOS
            if name not in VARIANTS
            else {s: SCENARIOS[s] for s in ("stable", "switching", "vol_x1.7")}
        )
        for scenario, config in configs.items():
            for seed in range(50000, 50000 + count):
                params = VARIANTS.get(name, (0, {}))[1] | config | LEGACY
                metrics, env = episode(model, seed, **params)
                keys = {"strategy": name, "scenario": scenario, "seed": seed}
                rows.append(keys | metrics)
                if seed == 50000:
                    traces.extend([keys | h for h in env.history])
    data = pd.DataFrame(rows)
    data.to_csv(out / "episodes.csv", index=False, encoding="utf-8")
    pd.DataFrame(traces).to_csv(out / "traces.csv", index=False, encoding="utf-8")
    summary = [
        dict(
            strategy=n,
            scenario=s,
            **distribution(g.pnl),
            mean_max_drawdown=g.max_drawdown.mean(),
            mean_peak_inventory=g.max_inventory.mean(),
            mean_abs_inventory=g.avg_abs_inventory.mean(),
            breaker_rate=g.breaker.mean(),
            mean_rejects=g.rejects.mean(),
        )
        for (n, s), g in data.groupby(["strategy", "scenario"])
    ]
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False, encoding="utf-8")
    tests = []
    for s, g in data.groupby("scenario"):
        for l, r in [
            ("skew", "fixed"),
            ("ppo", "fixed"),
            ("ppo", "skew"),
            ("ppo", "as"),
            *((v, "ppo") for v in VARIANTS if v in set(g.strategy)),
        ]:
            for metric in ("pnl", "avg_abs_inventory", "max_drawdown"):
                tests.append(
                    dict(
                        scenario=s, left=l, right=r, metric=metric, **compare(data, l, r, s, metric)
                    )
                )
    # Within-policy sensitivities also pair by the exogenous random seed.
    for name in ("fixed", "skew", "as", "ppo"):
        subset = data[data.strategy == name]
        for left, right in [
            ("lag_0", "stable"),
            ("lag_1200", "stable"),
            ("fees_x2", "stable"),
            ("vol_x1.7", "volatile"),
        ]:
            wide = subset.pivot(index="seed", columns="scenario", values="pnl")
            tests.append(
                dict(
                    scenario=name,
                    left=left,
                    right=right,
                    metric="pnl",
                    **paired(wide[left], wide[right]),
                )
            )
    pd.DataFrame(tests).to_csv(out / "paired.csv", index=False, encoding="utf-8")
    manifest = {
        "reference": str(reference),
        "sha256": hashlib.sha256((reference / "policy.zip").read_bytes()).hexdigest(),
        "scenarios": SCENARIOS,
        "variants": VARIANTS,
        "first_seed": 50000,
        "count": count,
        "episodes": len(rows),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with sqlite3.connect(out.parent / "registry.sqlite") as db:
        db.execute("create table if not exists runs (path text primary key, manifest text)")
        db.execute("insert into runs values (?,?)", (out.name, json.dumps(manifest)))
    print(
        json.dumps({"completed": str(out), "episodes": len(rows), "paired_comparisons": len(tests)})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("artifacts/reference"))
    parser.add_argument("--seeds", type=int, default=16)
    args = parser.parse_args()
    research(args.output, args.reference, args.seeds)
