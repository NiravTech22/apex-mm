"""Render empirical appendices and a paired-comparison plot from a completed registry entry."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def render(run: Path, destination: Path):
    frames = pd.read_csv(run / "summary.csv")
    tests = pd.read_csv(run / "paired.csv")
    with (destination / "results.md").open("w", encoding="utf-8") as doc:
        doc.write(
            "# Holdout results\n\nAll entries use independent sessions within each scenario. "
            "Amounts are ticks times units. Drawdown and peak inventory are session maxima averaged across seeds. "
            "Rejections include post-only and risk decisions.\n\n"
        )
        for scenario, group in frames.groupby("scenario"):
            doc.write(
                f"## {scenario}\n\n| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|\n"
            )
            for r in group.itertuples():
                doc.write(
                    f"| {r.strategy} | {r.mean:.2f} | {r.sd:.2f} | {r.mean_max_drawdown:.2f} | "
                    f"{r.mean_abs_inventory:.2f} | {r.mean_peak_inventory:.2f} | {100 * r.breaker_rate:.1f} | {r.mean_rejects:.2f} |\n"
                )
            doc.write("\n")
    results = destination / "results.md"
    results.write_text(results.read_text(encoding="utf-8").rstrip() + "\n", encoding="utf-8")
    d = tests[(tests.left == "ppo") & (tests.right == "as") & (tests.metric == "pnl")].sort_values(
        "delta"
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(
        d.delta,
        d.scenario,
        xerr=[d.delta - d.lo, d.hi - d.delta],
        fmt="o",
        color="#166960",
        capsize=3,
    )
    ax.axvline(0, color=".5", linewidth=1)
    ax.set_xlabel("Mean paired net P&L difference (ticks × units), 95% interval")
    ax.set_title("PPO versus Avellaneda–Stoikov", loc="left")
    fig.tight_layout()
    fig.savefig(destination / "paired.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(args.run, args.destination)
