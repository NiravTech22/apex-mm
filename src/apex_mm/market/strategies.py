"""Quoting rules on recorded books, in price units. Offsets are whole ticks."""

import math

from apex_mm.baselines.policies import as_half_spread
from apex_mm.simulator.replay import View

GRIDS = {  # equal trial budgets: four candidates each
    "fixed": [{"back": b} for b in (0, 20, 200, 2000)],
    "skew": [{"back": b, "step": s} for b in (0, 200) for s in (0.5, 2.0)],
    "as": [{"risk": g, "horizon": h} for g in (0.01, 0.1) for h in (10, 60)],
    "as-fee": [{"risk": g, "horizon": h} for g in (0.01, 0.1) for h in (10, 60)],
}


class Quoter:
    """fixed/skew quote relative to the touch; as/as-fee around a reservation price.

    `risk` is gamma/k, the dimensionless risk aversion; `step` is the skew per unit of
    inventory in one-second standard deviations. Quotes move only when the target moves by
    more than a tenth of its distance from mid, so small ticks do not reset queue priority.
    """

    def __init__(self, name: str, params: dict, k: float, tick: int, maker_bps: float):
        if name not in GRIDS:
            raise ValueError(f"unknown strategy {name!r}; choose from {', '.join(GRIDS)}")
        self.name, self.params, self.k, self.tick = name, params, k, tick
        self.maker_bps = maker_bps
        self.last: list[int | None] = [None, None]

    def targets(self, v: View) -> tuple[float, float]:
        p = self.params
        if self.name in ("fixed", "skew"):
            shift = p.get("step", 0.0) * v.volatility * v.inventory
            back = p["back"] * self.tick
            return v.bid - back - max(0.0, shift), v.ask + back + max(0.0, -shift)
        gamma = p["risk"] * self.k
        variance = v.volatility**2 * min(p["horizon"], v.seconds_left)
        fee = self.maker_bps * 1e-4 * v.mid if self.name == "as-fee" else 0.0
        half = as_half_spread(gamma, self.k, variance, fee)
        center = v.mid - v.inventory * gamma * variance
        return center - half, center + half

    def __call__(self, v: View) -> tuple[int, int]:
        low, high = self.targets(v)
        prices = [min(math.floor(low / self.tick) * self.tick, v.ask - self.tick),
                  max(math.ceil(high / self.tick) * self.tick, v.bid + self.tick)]
        for i, best in enumerate((v.bid, v.ask)):
            old = self.last[i]
            slack = 0.1 * abs(prices[i] - v.mid)
            if self.name in ("fixed", "skew") and prices[i] == best:
                slack = 0
            crosses = old is not None and (old >= v.ask if i == 0 else old <= v.bid)
            if old is not None and not crosses and abs(old - prices[i]) <= slack:
                prices[i] = old
            self.last[i] = prices[i]
        return prices[0], prices[1]


class Probe:
    """Rests at a fixed distance for `hold` seconds, then re-quotes: measures fill odds."""

    def __init__(self, distance: int, hold: float, tick: int):
        self.distance, self.hold, self.tick = distance, hold, tick
        self.since: float | None = None
        self.prices: tuple[int | None, int | None] = (None, None)

    def __call__(self, v: View) -> tuple[int | None, int | None]:
        if self.since is not None and self.since - v.seconds_left < self.hold:
            # Once the market has passed a price the probe is over; sending it again would
            # only be rejected. A side that went silent stays silent until the next probe.
            bid, ask = self.prices
            self.prices = (bid if bid is not None and bid < v.ask else None,
                           ask if ask is not None and ask > v.bid else None)
            return self.prices
        if self.since is not None:
            self.since, self.prices = None, (None, None)  # one silent decision between probes
            return self.prices
        if v.seconds_left < self.hold + 5:
            return None, None
        self.since = v.seconds_left
        self.prices = (min(v.bid, math.floor((v.mid - self.distance) / self.tick) * self.tick),
                       max(v.ask, math.ceil((v.mid + self.distance) / self.tick) * self.tick))
        return self.prices
