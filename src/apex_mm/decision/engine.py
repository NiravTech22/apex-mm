"""Buy now, sell now, rest a limit order, or wait (docs/MATH.md, 4).

Edges are in basis points, after costs. The expected price starts from the current
midpoint: without a validated drift the best forecast of a price is that price, every
action loses its costs, and the answer is WAIT.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from apex_mm.decision.costs import CostModel, total
from apex_mm.decision.touch import touch_grid, touch_probability, value_after_touch

YEAR = 252


@dataclass(frozen=True)
class Market:
    bid: float
    ask: float
    sigma: float  # annualized volatility

    def __post_init__(self):
        if not 0 < self.bid <= self.ask or not self.sigma > 0:
            raise ValueError("need 0 < bid <= ask and a positive volatility")

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def half_spread_bps(self) -> float:
        return 1e4 * (self.ask - self.bid) / 2 / self.mid


@dataclass(frozen=True)
class Policy:
    horizon_days: float = 21
    min_edge_bps: float = 25
    z: float = 1.645
    expiry_days: float = 5
    through: float = 0.01  # price the market must trade beyond the limit
    max_sd: float = 2.0
    candidates: int = 40
    value_if_unfilled_bps: float = 0.0


@dataclass(frozen=True)
class Option:
    action: str
    price: float
    edge_bps: float
    se_bps: float
    probability_positive: float
    costs: dict = field(default_factory=dict)
    fill_probability: float = 1.0
    value_given_fill: float | None = None

    def required(self, policy: Policy) -> float:
        return policy.min_edge_bps + policy.z * self.se_bps


def probability_positive(edge: float, se: float) -> float:
    return float(stats.norm.cdf(edge / se)) if se > 0 else float(edge > 0)


def buy_edge(expected: float, ask: float, costs_bps: float) -> float:
    return 1e4 * (expected / ask - 1) - costs_bps


def sell_edge(expected: float, bid: float, costs_bps: float) -> float:
    return 1e4 * (1 - expected / bid) - costs_bps


def limit_ev(market: Market, limit: float, mu: float, policy: Policy, costs_bps: float,
             side: str = "buy") -> tuple[float, float, float]:
    """(EV in bps, P(fill), E[F | fill]) for a limit resting until expiry; mu is annualized.

    A fill needs the midpoint to reach `through` beyond the limit. After the fill the
    price keeps drifting to the end of the decision horizon.
    """
    expiry, horizon = policy.expiry_days / YEAR, policy.horizon_days / YEAR
    if expiry > horizon:
        raise ValueError("a limit cannot outlive the decision horizon")
    barrier = limit - policy.through if side == "buy" else limit + policy.through
    p = touch_probability(market.mid, barrier, mu, market.sigma, expiry, side)
    value = value_after_touch(market.mid, barrier, mu, market.sigma, expiry, side)
    value *= math.exp(mu * (horizon - expiry))
    gain = value / limit - 1 if side == "buy" else 1 - value / limit
    ev = p * (1e4 * gain - costs_bps) + (1 - p) * policy.value_if_unfilled_bps
    return ev, p, value


def limit_ev_grid(market: Market, limits, mus, policy: Policy, costs_bps: float,
                  side: str = "buy") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`limit_ev` for many limits (rows) and annualized drifts (columns) at once."""
    expiry, horizon = policy.expiry_days / YEAR, policy.horizon_days / YEAR
    if expiry > horizon:
        raise ValueError("a limit cannot outlive the decision horizon")
    limits, mus = np.asarray(limits, float), np.asarray(mus, float)
    barriers = limits - policy.through if side == "buy" else limits + policy.through
    p, value = touch_grid(market.mid, barriers, mus, market.sigma, expiry, side)
    value = value * np.exp(mus * (horizon - expiry))[None, :]
    ratio = value / limits[:, None]
    gain = ratio - 1 if side == "buy" else 1 - ratio
    return p * (1e4 * gain - costs_bps) + (1 - p) * policy.value_if_unfilled_bps, p, value


# Equal-probability standard normal nodes, rescaled to unit variance.
_NODES = stats.norm.ppf((np.arange(21) + 0.5) / 21)
_NODES = _NODES / np.sqrt(np.mean(_NODES**2))


def _limit_option(market, mu, mu_sd, policy, costs, side) -> Option:
    width = market.sigma * math.sqrt(policy.expiry_days / YEAR) * policy.max_sd
    sign = -1 if side == "buy" else 1
    touch_price = market.bid if side == "buy" else market.ask
    # Average over the drift posterior: limits fill more often exactly when the true drift is
    # worse, and a slope at the mean can vanish and understate the uncertainty.
    drifts = mu + mu_sd * _NODES if mu_sd > 0 else np.array([mu])
    steps = np.arange(policy.candidates + 1) / policy.candidates
    limits = touch_price * np.exp(sign * width * steps)
    evs, fills, values = limit_ev_grid(market, limits, drifts, policy, total(costs), side)
    mean, sd = evs.mean(axis=1), evs.std(axis=1) if mu_sd > 0 else np.zeros(len(limits))
    i = int(np.argmax(mean - policy.z * sd))
    p, limit = float(fills[i].mean()), float(limits[i])
    value = float((fills[i] * values[i]).sum() / fills[i].sum()) if p > 0 else limit
    return Option("LIMIT_BUY" if side == "buy" else "LIMIT_SELL", limit, float(mean[i]),
                  float(sd[i]), float((evs[i] > 0).mean()), costs, p, value)


def _buy_options(market, drift, drift_var, costs, policy) -> list[Option]:
    years = policy.horizon_days / YEAR
    sd = math.sqrt(drift_var)
    expected = market.mid * math.exp(drift)
    edge = buy_edge(expected, market.ask, total(costs))
    se = 1e4 * expected / market.ask * sd
    return [Option("BUY_NOW", market.ask, edge, se, probability_positive(edge, se), costs),
            _limit_option(market, drift / years, sd / years, policy, costs, "buy")]


def needed_drift(market: Market, drift: float, drift_var: float, costs: dict,
                 policy: Policy) -> float:
    """Smallest horizon drift, at the same uncertainty, for which some buy clears the rule."""
    required = policy.min_edge_bps + policy.z * 1e4 * math.sqrt(drift_var) + total(costs)
    low, high = min(drift, 0.0), math.log((1 + 1.5 * required / 1e4) * market.ask / market.mid)
    for _ in range(18):
        middle = (low + high) / 2
        passes = any(o.edge_bps > o.required(policy)
                     for o in _buy_options(market, middle, drift_var, costs, policy))
        low, high = (low, middle) if passes else (middle, high)
    return high


def evaluate(market: Market, drift: float, drift_var: float, model: CostModel, policy: Policy,
             shares: float, held: float = 0.0) -> dict:
    """Value every permitted action and choose one.

    `drift` is the posterior excess log return over the horizon and `drift_var` its
    variance. Sells are considered only for shares already held.
    """
    if shares <= 0 or held < 0 or drift_var < 0:
        raise ValueError("need a positive trial size and nonnegative holdings and variance")
    years = policy.horizon_days / YEAR
    mu, mu_sd = drift / years, math.sqrt(drift_var) / years
    expected = market.mid * math.exp(drift)
    sd = math.sqrt(drift_var)
    trip = model.round_trip(market.mid, shares, market.half_spread_bps)
    options = _buy_options(market, drift, drift_var, trip, policy)
    if held > 0:
        leave = model.order("sell", market.mid, held)
        sell = sell_edge(expected, market.bid, total(leave))
        sell_se = 1e4 * expected / market.bid * sd
        options += [Option("SELL_NOW", market.bid, sell, sell_se,
                           probability_positive(sell, sell_se), leave),
                    _limit_option(market, mu, mu_sd, policy, leave, "sell")]
    passing = [o for o in options if o.edge_bps > o.required(policy)]
    chosen = max(passing, key=lambda o: o.edge_bps - policy.z * o.se_bps) if passing else None
    # What would flip a WAIT: more validated drift, or a lower ask if fair value stayed put.
    needed = policy.min_edge_bps + policy.z * options[0].se_bps + total(trip)
    flip = {"needed_drift_bps": None, "ask_if_fair_value_unchanged": expected / (1 + needed / 1e4)}
    if chosen is None:
        flip["needed_drift_bps"] = 1e4 * needed_drift(market, drift, drift_var, trip, policy)
    return {"action": chosen.action if chosen else "WAIT", "chosen": chosen, "options": options,
            "expected_price": expected,
            "price_sd_bps": 1e4 * market.sigma * math.sqrt(years), "flip": flip}
