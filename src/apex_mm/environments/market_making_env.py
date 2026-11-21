import heapq
import math
from typing import ClassVar

import gymnasium as gym
import numpy as np

from apex_mm.exchange.order import Order
from apex_mm.exchange.orderbook import OrderBook
from apex_mm.risk.risk_engine import Limits
from apex_mm.simulator.account import Account
from apex_mm.simulator.market import REGIMES, STRESSES, tape

# Offsets measured from the last observed midpoint, in ticks.
ACTIONS = [
    (b, a, q) for q in (1, 2) for b, a in [(1, 1), (2, 2), (3, 3), (1, 2), (2, 1), (1, 3), (3, 1)]
]
CANCEL, REDUCE = len(ACTIONS), len(ACTIONS) + 1


class MarketMakingEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["ansi"]}

    def __init__(
        self,
        steps=64,
        latency_ms=200,
        maker_fee=0.04,
        taker_fee=0.12,
        vol_multiplier=1.0,
        regime="stable",
        penalty=0.025,
        vol_scaled=False,
        imbalance=True,
        limits=None,
        render_mode=None,
        parameters=None,
    ):
        super().__init__()
        if (
            steps < 2
            or latency_ms < 0
            or min(maker_fee, taker_fee, penalty) < 0
            or vol_multiplier <= 0
            or regime not in (*REGIMES, *STRESSES, "mixed", "switching")
        ):
            raise ValueError("invalid session configuration")
        self.steps, self.latency, self.regime = steps, latency_ms, regime
        self.maker_fee, self.taker_fee = maker_fee, taker_fee
        self.multiplier, self.penalty = vol_multiplier, penalty
        self.imbalance, self.vol_scaled = imbalance, vol_scaled
        self.limits = limits or Limits()
        self.parameters = parameters
        self.action_space = gym.spaces.Discrete(REDUCE + 1)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (19,), np.float32)
        self.render_mode = render_mode

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        regime = (
            self.np_random.choice(["stable", "trend", "volatile"])
            if self.regime == "mixed"
            else self.regime
        )
        self.frames = tape(self.np_random, self.steps, regime, self.multiplier, self.parameters)
        self.book, self.account = OrderBook(), Account()
        self.t = self.serial = self.rejects = self.cancels = self.submitted = 0
        self.quoted_units = self.passive_units = self.peak_inventory = 0
        self.halted = False
        self.peak = self.max_dd = self.vol = 0.0
        self.mid = 10000.0
        self.pending, self.lp, self.live, self.fills, self.history = [], [], [], [], []
        self.mids, self.flow, self.counts = [self.mid], [], []
        self._refresh(0, self.frames[0])
        return self._observation(), {}

    def _send(self, ts, side, price, size, trader):
        self.serial += 1
        o = Order(
            self.serial, ts, side, "market" if price is None else "limit", price, size, trader
        )
        arrival_mid = self.book.midprice or self.mid
        for trade in self.book.submit(o):
            passive = trade.maker == "agent"
            if not passive and trade.taker != "agent":
                continue
            sign = (1 if trade.side == "buy" else -1) * (-1 if passive else 1)
            self.account.fill(
                sign * trade.quantity, trade.price, self.maker_fee if passive else self.taker_fee
            )
            self.peak_inventory = max(self.peak_inventory, abs(self.account.inventory))
            self.passive_units += trade.quantity if passive else 0
            self.fills.append(
                {
                    "ms": ts,
                    "price": trade.price,
                    "signed": sign * trade.quantity,
                    "mid": arrival_mid,
                    "passive": passive,
                }
            )
        return o

    def _clear(self, orders, ts):
        for o in orders:
            if o.status in ("open", "partial"):
                self.book.cancel(o.order_id, ts)
                self.cancels += int(o.trader_id == "agent")
        orders.clear()

    def _refresh(self, ts, f):
        self._clear(self.lp, ts)
        for side, sign, size in [("buy", -1, f.bids), ("sell", 1, f.asks)]:
            for offset, qty in [
                (f.half, size),
                (f.half + 2, size * 2),
                (f.half + 12, max(self.limits.long, self.limits.short) + 64),
            ]:
                self.lp.append(self._send(ts, side, f.center + sign * offset, qty, "lp"))

    def outstanding(self, side):
        return sum(
            o.remaining_quantity
            for o in self.live
            if o.side == side and o.status in ("open", "partial")
        )

    def _liquidate(self, ts, all_units=False):
        while self.account.inventory:
            old = self.account.inventory
            self._send(
                ts, "sell" if old > 0 else "buy", None, min(abs(old), self.limits.max_size), "agent"
            )
            if not all_units or old == self.account.inventory:
                break

    def _deliver(self, ts, decision, action, mid):
        self._clear(self.live, ts)
        if action == REDUCE or self.halted:
            self._liquidate(ts)
        elif action != CANCEL:
            b, a, size = ACTIONS[action]
            for side, price in [("buy", math.floor(mid - b)), ("sell", math.ceil(mid + a))]:
                opposite = self.book.best("sell" if side == "buy" else "buy")
                crossing = opposite is not None and (
                    price >= opposite if side == "buy" else price <= opposite
                )
                if crossing or not self.limits.permits(
                    side,
                    size,
                    self.account.inventory,
                    self.outstanding("buy"),
                    self.outstanding("sell"),
                    ts - decision,
                    self.vol,
                    self.halted,
                ):
                    self.rejects += 1
                    continue
                self.live.append(self._send(ts, side, price, size, "agent"))
                self.quoted_units += size
                self.submitted += 1

    def _risk_mark(self, ts):
        mark = self.book.midprice or self.mid
        equity = self.account.equity(mark)
        self.peak = max(self.peak, equity)
        self.max_dd = max(self.max_dd, self.peak - equity)
        if self.max_dd >= self.limits.drawdown and not self.halted:
            self.halted = True
            self._clear(self.live, ts)
            self.pending.clear()

    def step(self, action):
        if self.t >= self.steps:
            raise RuntimeError("reset after termination")
        if not self.action_space.contains(action):
            raise ValueError("invalid discrete action")
        action = int(action)
        now = self.t * 1000
        before = self.account.equity(self.mid)
        frame = self.frames[self.t + 1]
        latency = self.latency + (
            1800
            if self.regime == "delay" and self.steps // 3 <= self.t < 2 * self.steps // 3
            else 0
        )
        heapq.heappush(self.pending, (now + latency, now, action, self.mid))
        events = [(now + offset, 1, (side, size)) for offset, side, size in frame.flow]
        events.append((now + 900, 2, frame))
        while self.pending and self.pending[0][0] < now + 1000:
            ts, decision, act, mark = heapq.heappop(self.pending)
            events.append((ts, 0, (decision, act, mark)))
        first_trade = len(self.book.trades)
        for ts, kind, payload in sorted(events, key=lambda e: (e[0], e[1])):
            if kind == 0:
                self._deliver(ts, *payload)
            elif kind == 1:
                self._send(ts, payload[0], None, payload[1], "flow")
            else:
                self._refresh(ts, payload)
            self._risk_mark(ts)
        self.t += 1
        done = self.t == self.steps
        inv = self.account.inventory
        if done:
            self.pending.clear()
            self._clear(self.live, now + 999)
            self._liquidate(now + 999, all_units=True)
            if self.account.inventory:
                raise RuntimeError("terminal depth exhausted")
            self._risk_mark(now + 999)
        self.mid = self.book.midprice or self.mid
        self.mids.append(self.mid)
        trades = self.book.trades[first_trade:]
        self.flow.append(sum(t.quantity * (1 if t.side == "buy" else -1) for t in trades))
        self.counts.append(len(trades))
        self.vol = float(np.std(np.diff(self.mids[-9:])))
        equity = self.account.equity(self.mid)
        cost = self.penalty * inv**2 * (max(0.25, self.vol) if self.vol_scaled else 1.0)
        bids, asks = self.outstanding("buy"), self.outstanding("sell")
        row = {
            "step": self.t,
            "equity": equity,
            "inventory": self.account.inventory,
            "exposure": inv,
            "drawdown": self.peak - equity,
            "mid": self.mid,
            "action": action,
            "max_drawdown": self.max_dd,
            "peak_inventory": self.peak_inventory,
            "fill_rate": self.passive_units / max(1, self.quoted_units),
            "fees": self.account.fees,
            "realized": self.account.gross_realized - self.account.fees,
            "unrealized": self.account.inventory * (self.mid - self.account.basis),
            "bids": bids,
            "asks": asks,
            "rejects": self.rejects,
            "breaker": int(self.halted),
            "quoted_spread": next(
                (
                    y.price_ticks - x.price_ticks
                    for x in self.live
                    for y in self.live
                    if x.side == "buy" and y.side == "sell" and bids and asks
                ),
                None,
            ),
            "reward": equity - before - cost,
        }
        self.history.append(row)
        return self._observation(), row["reward"], done, False, row.copy()

    def _observation(self):
        depth = [sum(q for _, q in self.book.depth(s)[:2]) for s in ("buy", "sell")]
        total = sum(depth)
        acc = self.account
        util = acc.inventory / (self.limits.long if acc.inventory >= 0 else self.limits.short)
        # Mask side depths as well as their ratio in the imbalance ablation.
        b, a = depth if self.imbalance else (total / 2, total / 2)
        values = [
            (self.mid - self.mids[-2]) / 3 if len(self.mids) > 1 else 0,
            (self.book.spread or 0) / 5,
            b / 20,
            a / 20,
            (b - a) / max(1, total),
            self.vol / 3,
            sum(self.counts[-4:]) / 12,
            sum(self.flow[-4:]) / 15,
            util,
            acc.cash / 100000,
            acc.inventory * (self.mid - acc.basis) / 30,
            (acc.gross_realized - acc.fees) / 50,
            self.outstanding("buy") / 3,
            self.outstanding("sell") / 3,
            abs(util),
            (self.mid - self.mids[-8:][0]) / 8,
            self.passive_units / max(1, self.quoted_units),
            self.t / self.steps,
            float(self.halted),
        ]
        return np.tanh(values).astype(np.float32)

    def render(self):
        return f"t={self.t} bid={self.book.best('buy')} ask={self.book.best('sell')} inventory={self.account.inventory}"

    def close(self):
        pass
