"""D0 probe of the review's findings on the ORIGINAL (legacy) simulator rules.

Counts how often a background refresh moves a resting agent quote ahead of orders that
were in front of it, then re-runs the same tapes with the agent sent to the back, and
with 1-tick maker / 2-tick taker fees. SYNTHETIC simulator output, not market data.

Usage: python scripts/d0_queue_probe.py OUTPUT.json
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from apex_mm.baselines.policies import Classical
from apex_mm.config import settings
from apex_mm.environments.market_making_env import MarketMakingEnv
from apex_mm.exchange.order import Order
from apex_mm.risk.risk_engine import Limits

SEEDS = range(70000, 70200)
RULES = {"queue": "legacy"} if "queue" in MarketMakingEnv.__init__.__code__.co_varnames else {}


def ahead(book, order) -> int:
    total = 0
    for other in book.levels[order.side].get(order.price_ticks, {}).values():
        if other.order_id == order.order_id:
            return total
        total += other.remaining_quantity
    raise ValueError("order is not resting")


class Probe(MarketMakingEnv):
    to_back = False

    def reset(self, **kwargs):
        self.behind = self.jumped = 0
        return super().reset(**kwargs)

    def _refresh(self, ts, f):
        resting = [o for o in self.live if o.status in ("open", "partial")]
        before = {o.order_id: ahead(self.book, o) for o in resting}
        super()._refresh(ts, f)
        for order in resting:
            if order.status not in ("open", "partial") or not before[order.order_id]:
                continue
            self.behind += 1
            self.jumped += int(ahead(self.book, order) < before[order.order_id])
        if self.to_back:  # counterfactual: every surviving agent quote re-joins at the back
            for i, order in enumerate(self.live):
                if order.status in ("open", "partial"):
                    self.book.cancel(order.order_id, ts)
                    self.serial += 1
                    clone = Order(self.serial, ts, order.side, "limit", order.price_ticks,
                                  order.remaining_quantity, "agent")
                    self.book.submit(clone)
                    self.live[i] = clone


def run(name: str, to_back: bool, **fees) -> dict:
    pnl, behind, jumped = [], 0, 0
    config = settings("market") | settings("agent") | {"regime": "stable"} | fees | RULES
    for key in ("maker_fee_bps", "taker_fee_bps"):
        config.pop(key, None)
    policy = replace(Classical(name))
    for seed in SEEDS:
        env = Probe(**config, limits=Limits(**settings("risk")))
        env.to_back = to_back
        env.reset(seed=seed)
        for _ in range(env.steps):
            env.step(policy.action(env))
        pnl.append(env.account.cash)
        behind, jumped = behind + env.behind, jumped + env.jumped
    return {"mean_pnl": float(np.mean(pnl)), "se": float(np.std(pnl, ddof=1) / len(pnl) ** 0.5),
            "refreshes_with_agent_behind": behind, "moved_ahead": jumped}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    low = {"maker_fee": 0.04, "taker_fee": 0.12}
    result = {"label": "SYNTHETIC simulator, 200 stable sessions, seeds 70000-70199, skew policy",
              "original": run("skew", False, **low), "agent_to_back": run("skew", True, **low),
              "original_fee_1_and_2_ticks": run("skew", False, maker_fee=1.0, taker_fee=2.0),
              "back_fee_1_and_2_ticks": run("skew", True, maker_fee=1.0, taker_fee=2.0)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
