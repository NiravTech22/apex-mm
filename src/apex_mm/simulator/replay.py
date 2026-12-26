"""Replay recorded order-book events through quoting strategies. No orders leave the process.

Assumptions (all reported with results):
* Our orders have no market impact: recorded participants never react to them.
* An order arrives `latency_ms` after its decision, on the local receive clock, and joins the
  BACK of the displayed queue. Cancels take equally long; until then an order can fill.
* A trade at our price first consumes the queue ahead. A touch alone is never a fill.
* A trade beyond our price, or an opposite best quote at or through it, fills us: the market
  could not have moved past a resting order without trading with it.
* `conservative`: every cancellation at our price was behind us, so only trades, or the
  displayed size falling below the queue ahead, move us forward. `proportional`: cancels are
  spread evenly over the displayed queue.
* An order outside the recorded depth has an unknown queue. It joins behind the full size
  displayed when its level first becomes visible.

Money is integer: price units x quantity units, fees rounded up against us.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise

from apex_mm.market.tape import ASK, BID, CHECK, DROP_ASK, DROP_BID, TRADE_BUY, TRADE_SELL, Window

QUEUES = ("conservative", "proportional")
# Matching a trade with its own book update. In the first Kraken recording (949 trades) the
# trade always arrived first, by 151 ms at most; the reverse order is allowed for briefly.
TRADE_FIRST_NS = 500 * 10**6
BOOK_FIRST_NS = 50 * 10**6


@dataclass(frozen=True)
class ReplayConfig:
    latency_ms: float = 250.0
    decision_ms: float = 1000.0
    queue: str = "conservative"
    maker_bps: float = 40.0
    taker_bps: float = 80.0
    size: int = 100_000  # quantity units per quote
    max_units: int = 5  # inventory limit in quote sizes, either side
    volatility_seconds: int = 60

    def __post_init__(self):
        if self.queue not in QUEUES or min(self.latency_ms, self.maker_bps, self.taker_bps) < 0 \
                or self.decision_ms <= 0 or self.size <= 0 or self.max_units < 1:
            raise ValueError("invalid replay configuration")


@dataclass
class Resting:
    side: int  # +1 buy, -1 sell
    price: int
    remaining: int
    active_at: int
    placed_mid: float
    placed_ns: int
    ahead: int | None = None  # None: queue not visible yet
    live: bool = False
    cancel_at: int | None = None
    traded: list = field(default_factory=list)  # [time, size] not yet matched to a book decrease
    credit: list = field(default_factory=list)  # [time, size] decreases not yet matched to a trade
    first_live: int = 0


@dataclass(frozen=True)
class View:
    """What a strategy may use: the book strictly before the decision time."""

    bid: int
    ask: int
    bid_size: int
    ask_size: int
    volatility: float  # price units per sqrt(second)
    inventory: float  # in quote sizes
    seconds_left: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


Strategy = Callable[[View], tuple[int | None, int | None]]


def _take(pool: list, amount: int, now: int, within: int) -> int:
    """Remove up to `amount` from recent entries; returns how much was matched."""
    pool[:] = [e for e in pool if now - e[0] <= within]
    matched = 0
    while pool and matched < amount:
        used = min(pool[0][1], amount - matched)
        matched += used
        pool[0][1] -= used
        if not pool[0][1]:
            pool.pop(0)
    return matched


class Agent:
    def __init__(self, name: str, strategy: Strategy, config: ReplayConfig):
        self.name, self.strategy, self.config = name, strategy, config
        self.orders: list[Resting] = []
        self.cash = self.fees = self.inventory = 0  # price x quantity units; quantity units
        self.fills: list[dict] = []
        self.done: list[dict] = []
        self.rejects = 0
        self.next_wake = 0

    # -- money ----------------------------------------------------------------------------
    def _book_fill(self, now, order_side, price, qty, bps, mid, passive):
        notional = price * qty
        fee = -(-notional * round(bps * 100) // 1_000_000)  # rounded up
        self.cash -= order_side * notional + fee
        self.fees += fee
        self.inventory += order_side * qty
        self.fills.append({"ns": now, "side": order_side, "price": price, "qty": qty,
                           "mid": mid, "passive": passive})

    def _passive(self, order, qty, now, mid):
        order.remaining -= qty
        self._book_fill(now, order.side, order.price, qty, self.config.maker_bps, mid, True)
        if not order.remaining:
            self._finish(order, now, True)

    def _finish(self, order, now, filled):
        self.orders.remove(order)
        if order.live:
            self.done.append({"side": order.side, "placed_ns": order.placed_ns, "distance": order.side
                              * (order.placed_mid - order.price),
                              "seconds": (now - order.first_live) / 1e9, "filled": filled})

    # -- market events --------------------------------------------------------------------
    def level(self, side: int, price: int, old: int, new: int, now: int, known: bool) -> None:
        """Displayed size at a price changed. `known` is False when the level left the depth."""
        for o in self.orders:
            if not o.live or o.side != side or o.price != price:
                continue
            if not known:
                continue  # keep the last queue estimate while the level is out of view
            if o.ahead is None:
                o.ahead = new
                continue
            decrease = old - new
            if decrease <= 0:
                continue
            cancelled = decrease - _take(o.traded, decrease, now, TRADE_FIRST_NS)
            before = o.ahead
            if cancelled > 0 and self.config.queue == "proportional" and old > 0:
                o.ahead -= cancelled * min(o.ahead, old) // old
            o.ahead = min(o.ahead, new)
            if before > o.ahead:
                o.credit.append([now, before - o.ahead])

    def trade(self, taker: int, price: int, qty: int, now: int, mid: float) -> None:
        for o in list(self.orders):
            if not o.live or o.side == taker:
                continue
            beyond = price < o.price if o.side > 0 else price > o.price
            if beyond:
                self._passive(o, o.remaining, now, mid)
            elif price == o.price:
                if o.ahead is None:
                    continue  # never displayed: cannot place ourselves, so no fill
                fresh = qty - _take(o.credit, qty, now, BOOK_FIRST_NS)
                consumed = min(o.ahead, fresh)
                o.ahead -= consumed
                o.traded.append([now, qty])
                if fresh > consumed:
                    self._passive(o, min(o.remaining, fresh - consumed), now, mid)

    def crossed(self, bid: int, ask: int, now: int) -> None:
        for o in list(self.orders):
            if o.live and (ask <= o.price if o.side > 0 else bid >= o.price):
                self._passive(o, o.remaining, now, (bid + ask) / 2)

    # -- own actions ----------------------------------------------------------------------
    def wake(self, now, bid, ask, bids, asks, volatility, next_decision, end) -> None:
        for o in list(self.orders):
            if o.cancel_at is not None and o.cancel_at <= now:
                self._finish(o, now, False)
            elif not o.live and o.active_at <= now:
                if ask <= o.price if o.side > 0 else bid >= o.price:  # post-only
                    self.rejects += 1
                    self.orders.remove(o)
                    continue
                o.live, o.first_live = True, now
                book, edge = (bids, min(bids)) if o.side > 0 else (asks, max(asks))
                visible = o.price >= edge if o.side > 0 else o.price <= edge
                o.ahead = book.get(o.price, 0) if visible else None
        if next_decision <= now < end:
            self._decide(now, bid, ask, bids, asks, volatility, end)

    def _decide(self, now, bid, ask, bids, asks, volatility, end) -> None:
        size, arrive = self.config.size, now + int(self.config.latency_ms * 1e6)
        view = View(bid, ask, bids[bid], asks[ask], volatility, self.inventory / size,
                    (end - now) / 1e9)
        limit = self.config.max_units * size
        for side, price in zip((1, -1), self.strategy(view), strict=True):
            if price is not None and side * self.inventory + size > limit:
                price = None
            keep = False
            for o in self.orders:
                if o.side == side and o.cancel_at is None:
                    if o.price == price and o.remaining == size:
                        keep = True
                    else:
                        o.cancel_at = arrive
            if price is not None and not keep:
                # Orders still waiting to be cancelled count toward the limit.
                exposed = sum(o.remaining for o in self.orders if o.side == side)
                if side * self.inventory + exposed + size <= limit:
                    self.orders.append(Resting(side, price, size, arrive, view.mid, now))

    def due(self, next_decision: int) -> int:
        times = [next_decision]
        for o in self.orders:
            times += [t for t in (None if o.live else o.active_at, o.cancel_at) if t is not None]
        return min(times)

    def liquidate(self, now, bids, asks) -> None:
        """Cross the displayed book at the end of a window, paying taker fees."""
        for o in list(self.orders):
            self._finish(o, now, False)
        mid = (max(bids) + min(asks)) / 2
        while self.inventory:
            side = -1 if self.inventory > 0 else 1
            levels = sorted(bids.items(), reverse=True) if side < 0 else sorted(asks.items())
            for price, shown in levels:
                qty = min(abs(self.inventory), shown)
                self._book_fill(now, side, price, qty, self.config.taker_bps, mid, False)
                if not self.inventory:
                    return
            raise RuntimeError("displayed depth cannot absorb the final inventory")


class Engine:
    """Feeds one stream of book events to every strategy. Used by replay and by paper trading."""

    def __init__(self, strategies: dict[str, Strategy], config: ReplayConfig, start_ns: int,
                 end_ns: int, bids: dict[int, int], asks: dict[int, int]):
        self.agents = [Agent(name, s, config) for name, s in strategies.items()]
        self.config, self.end_ns = config, end_ns
        self.bids, self.asks = dict(bids), dict(asks)
        self.bid, self.ask = max(self.bids), min(self.asks)
        self.step = int(config.decision_ms * 1e6)
        self.decision, self.second = start_ns + self.step, start_ns
        self.wake = self.decision
        self.mids: list[float] = []
        self.volatility = 0.0

    def timers(self, now: int) -> None:
        """Fire everything due by `now`, with the book as it stood before this event."""
        while now >= self.wake and self.wake < self.end_ns:
            wake = self.wake
            while self.second <= wake:
                self.mids.append((self.bid + self.ask) / 2)
                self.second += 10**9
            if wake >= self.decision:
                recent = self.mids[-self.config.volatility_seconds - 1:]
                if len(recent) > 1:
                    moves = [b - a for a, b in pairwise(recent)]
                    self.volatility = (sum(m * m for m in moves) / len(moves)) ** 0.5
            for agent in self.agents:
                agent.wake(wake, self.bid, self.ask, self.bids, self.asks, self.volatility,
                           self.decision, self.end_ns)
            if wake >= self.decision:
                self.decision += self.step
            self.wake = min(agent.due(self.decision) for agent in self.agents)

    def event(self, kind: int, now: int, price: int, qty: int) -> bool:
        """Apply one event; returns False once the window is over."""
        if now >= self.wake:
            self.timers(now)
        if now >= self.end_ns:
            return False
        if kind in (BID, ASK, DROP_BID, DROP_ASK):
            side = 1 if kind in (BID, DROP_BID) else -1
            levels = self.bids if side > 0 else self.asks
            old = levels.get(price, 0)
            if qty:
                levels[price] = qty
            else:
                levels.pop(price, None)
            known = kind in (BID, ASK)
            for agent in self.agents:
                if agent.orders:
                    agent.level(side, price, old, qty, now, known)
        elif kind == CHECK:
            bid, ask = max(self.bids), min(self.asks)
            if bid != self.bid or ask != self.ask:
                self.bid, self.ask = bid, ask
                for agent in self.agents:
                    if agent.orders:
                        agent.crossed(bid, ask, now)
        elif kind in (TRADE_BUY, TRADE_SELL):
            taker, mid = (1 if kind == TRADE_BUY else -1), (self.bid + self.ask) / 2
            for agent in self.agents:
                if agent.orders:
                    agent.trade(taker, price, qty, now, mid)
        return True

    def finish(self, now: int) -> dict:
        out = {}
        for agent in self.agents:
            agent.liquidate(now, self.bids, self.asks)
            passive = [f for f in agent.fills if f["passive"]]
            out[agent.name] = {
                "pnl": agent.cash, "fees": agent.fees, "gross": agent.cash + agent.fees,
                "passive_qty": sum(f["qty"] for f in passive), "passive_fills": len(passive),
                "taker_qty": sum(f["qty"] for f in agent.fills if not f["passive"]),
                "turnover": sum(f["price"] * f["qty"] for f in agent.fills),
                "quotes": len(agent.done), "rejects": agent.rejects,
                "fills": agent.fills, "orders": agent.done}
        return out


def replay(window: Window, strategies: dict[str, Strategy], config: ReplayConfig) -> dict:
    """Run every strategy over one window. They never interact with each other."""
    engine = Engine(strategies, config, window.start_ns, window.end_ns, window.bids, window.asks)
    for event in zip(window.kinds, window.times, window.prices, window.sizes, strict=True):
        if not engine.event(*event):
            break
    return engine.finish(window.end_ns)
