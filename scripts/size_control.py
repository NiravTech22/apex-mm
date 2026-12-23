"""Post hoc quote-size control. Uses frozen PPO and archived holdout episodes."""

import argparse
from pathlib import Path

import pandas as pd

from apex_mm.analytics.performance import paired
from apex_mm.baselines.policies import Classical
from apex_mm.training.evaluate import episode


def comparison(run: Path) -> pd.DataFrame:
    episodes = pd.read_csv(run / "episodes.csv")
    ppo = episodes[(episodes.scenario == "stable") & (episodes.strategy == "ppo")].set_index("seed")
    rows = []
    for name in ("fixed", "skew", "as"):
        values = [episode(Classical(name, size=2), int(seed), profile="legacy")[0] for seed in ppo.index]
        control = pd.DataFrame(values, index=ppo.index)
        rows.append(
            {
                "baseline": name,
                "size": 2,
                "mean_pnl": control.pnl.mean(),
                "mean_abs_inventory": control.avg_abs_inventory.mean(),
                "mean_max_drawdown": control.max_drawdown.mean(),
                **paired(ppo.pnl, control.pnl),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    table = comparison(args.run)
    table.to_csv(args.run / "size-control.csv", index=False, encoding="utf-8")
    print(table.round(2).to_string(index=False))
