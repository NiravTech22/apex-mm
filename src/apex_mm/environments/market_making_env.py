"""Discrete-time market-making session on the FIFO exchange (SYNTHETIC tape).

`queue="persistent"` (default) keeps background orders resting between refreshes:
an unchanged level is not touched, a shrinking level loses its newest orders first,
and added depth joins the back. Requoting is cancel/replace, so it loses priority;
`keep_quotes=True` instead leaves an agent quote resting when price and size are
unchanged (a sensitivity case, more favourable to the agent). `queue="legacy"` cancels and resubmits every order each second, which
moved agent quotes to the front for free; it exists only to reproduce archived runs.

Fees are either per-unit ticks (`maker_fee`, `taker_fee`) or, when set, basis
points of notional (`maker_fee_bps`, `taker_fee_bps`), which take precedence.
"""

import heapq
import math
from dataclasses import dataclass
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
QUEUES = ("persistent", "legacy")


@dataclass(frozen=True)
class Quote:
    """Whole-tick offsets from the decision midpoint; None leaves that side unquoted."""

    bid: int | None
    ask: int | None
    size: int = 1

    def __post_init__(self):
        offsets = [x for x in (self.bid, self.ask) if x is not None]
        if any(type(x) is not int or x < 0 for x in offsets) or type(self.size) is not int \
                or self.size < 1:
            raise ValueError("quotes need nonnegative integer offsets and a positive integer size")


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
        queue="persistent",
        maker_fee_bps=None,
        taker_fee_bps=None,
        keep_quotes=False,
    ):
        super().__init__()
        if (
            steps < 2
            or latency_ms < 0
            or min(maker_fee, taker_fee, penalty) < 0
            or vol_multiplier <= 0
            or queue not in QUEUES
            or (keep_quotes and queue == "legacy")
            or min(maker_fee_bps or 0, taker_fee_bps or 0) < 0
            or (maker_fee_bps is None) != (taker_fee_bps is None)
            or regime not in (*REGIMES, *STRESSES, "mixed", "switching")
        ):
            raise ValueError("invalid session configuration")
        self.steps, self.latency, self.regime = steps, latency_ms, regime
        self.maker_fee, self.taker_fee = maker_fee, taker_fee
        self.queue, self.keep_quotes = queue, keep_quotes
        self.maker_fee_bps, self.taker_fee_bps = maker_fee_bps, taker_fee_bps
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
                sign * trade.quantity,
                trade.price,
                self.maker_fee if passive else self.taker_fee,
                fee_bps=self.maker_fee_bps if passive else self.taker_fee_bps,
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

    def _target(self, f):
        """Background depth of a frame as (side, price, quantity), in submission order."""
        return [
            (side, f.center + sign * offset, qty)
            for side, sign, size in [("buy", -1, f.bids), ("sell", 1, f.asks)]
            for offset, qty in [
                (f.half, size),
                (f.half + 2, size * 2),
                (f.half + 12, max(self.limits.long, self.limits.short) + 64),
            ]
        ]

    def _refresh(self, ts, f):
        target = self._target(f)
        if self.queue == "legacy":
            self._clear(self.lp, ts)
            for side, price, qty in target:
                self.lp.append(self._send(ts, side, price, qty, "lp"))
            return
        resting = {}
        for o in self.lp:
            if o.status in ("open", "partial"):
                resting.setdefault((o.side, o.price_ticks), []).append(o)
        wanted = {(side, price): qty for side, price, qty in target}
        # Withdraw first on both sides, so new background quotes never meet stale ones.
        for key, orders in resting.items():
            excess = sum(o.remaining_quantity for o in orders) - wanted.get(key, 0)
            for o in reversed(orders):  # newest first: nothing ahead of the agent disappears early
                if excess <= 0:
                    break
                if o.remaining_quantity <= excess:
                    excess -= o.remaining_quantity
                    self.book.cancel(o.order_id, ts)
                else:
                    self.book.modify(o.order_id, ts, o.price_ticks, o.remaining_quantity - excess)
                    excess = 0
        for side, price, qty in target:
            held = sum(o.remaining_quantity for o in resting.get((side, price), [])
                       if o.status in ("open", "partial"))
            if qty > held:
                self.lp.append(self._send(ts, side, price, qty - held, "lp"))
        self.lp = [o for o in self.lp if o.status in ("open", "partial")]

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

    def _keep_unchanged(self, ts, wanted):
        """Cancel agent orders except one per side already resting at the wanted price and size."""
        kept, stale = {}, []
        for o in self.live:
            if o.status not in ("open", "partial"):
                continue
            price, size = wanted.get(o.side, (None, 0))
            if o.side not in kept and o.price_ticks == price and o.remaining_quantity == size:
                kept[o.side] = o
            else:
                stale.append(o)
        self._clear(stale, ts)
        self.live[:] = list(kept.values())
        return kept

    def _deliver(self, ts, decision, action, mid):
        quoting = isinstance(action, Quote) or action not in (CANCEL, REDUCE)
        kept = {}
        if quoting and not self.halted:
            b, a, size = ((action.bid, action.ask, action.size) if isinstance(action, Quote)
                          else ACTIONS[action])
            prices = {"buy": None if b is None else math.floor(mid - b),
                      "sell": None if a is None else math.ceil(mid + a)}
            if self.keep_quotes and self._fresh(ts, decision):
                kept = self._keep_unchanged(ts, {s: (p, size) for s, p in prices.items()})
            else:
                self._clear(self.live, ts)
        else:
            self._clear(self.live, ts)
        if self.halted or not quoting:
            if self.halted or action == REDUCE:
                self._liquidate(ts)
        else:
            for side, price in prices.items():
                if price is None or side in kept:
                    continue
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

    def _fresh(self, ts, decision):
        """Resting quotes may stay only while a new quote would pass the global risk checks."""
        return 0 <= ts - decision <= self.limits.stale_ms and self.vol <= self.limits.vol_limit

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
        if not isinstance(action, Quote):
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
        heapq.heappush(self.pending, (now + latency, now, self.t, action, self.mid))
        events = [(now + offset, 1, (side, size)) for offset, side, size in frame.flow]
        events.append((now + 900, 2, frame))
        while self.pending and self.pending[0][0] < now + 1000:
            ts, decision, _, act, mark = heapq.heappop(self.pending)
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
            "action": -1 if isinstance(action, Quote) else action,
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
