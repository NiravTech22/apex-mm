"""Quarter-Kelly sizing with hard, long-only limits (docs/MATH.md, 7)."""

import math
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal


@dataclass(frozen=True)
class SizeLimits:
    kelly_fraction: float = 0.25
    max_position: float = 0.10
    max_equity: float = 1.00
    max_volatility: float = 0.60  # annualized; above this no new position
    max_cost_share: float = 0.25  # costs at most this share of expected gross edge
    max_drawdown: float = 0.15
    share_step: Decimal = Decimal(1)

    def __post_init__(self):
        if not (0 < self.kelly_fraction <= 0.25 and 0 < self.max_position <= 1
                and 0 < self.max_equity <= 1 and 0 < self.max_drawdown < 1
                and self.max_volatility > 0 and 0 < self.max_cost_share <= 1
                and self.share_step > 0):
            raise ValueError("sizing limits must stay long-only, unlevered and at most 1/4 Kelly")


@dataclass(frozen=True)
class Size:
    shares: Decimal
    notional: Decimal
    fraction: float
    binding: str


def kelly(mu_post: float, sigma: float, fraction: float = 0.25) -> float:
    """fraction * mu/sigma^2 for an annualized excess return and volatility; never negative."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return max(0.0, fraction * mu_post / sigma**2)


def size_buy(*, mu_post: float, sigma: float, price: Decimal, equity: Decimal, cash: Decimal,
             invested: Decimal, held: Decimal, gross_edge_bps: float, cost_bps, drawdown: float,
             limits: SizeLimits | None = None) -> Size:
    """Apply the caps in order and name the one that decided the size.

    `cost_bps(notional)` returns total cost in bps of a notional, so per-order minimums
    make small trades fail the cost-share test. Amounts share one currency.
    """
    limits = limits or SizeLimits()
    zero = Decimal(0)

    def none(reason):
        return Size(zero, zero, 0.0, reason)

    if price <= 0 or equity <= 0:
        return none("no equity")
    if drawdown >= limits.max_drawdown:
        return none("drawdown stop (manual reset required)")
    amount = Decimal(str(kelly(mu_post, sigma, limits.kelly_fraction))) * equity
    binding = "quarter Kelly"
    if amount <= 0:
        return none("no positive drift")
    caps = [("position cap", Decimal(str(limits.max_position)) * equity - held),
            ("total equity cap", Decimal(str(limits.max_equity)) * equity - invested),
            ("available cash", cash)]
    for name, cap in caps:
        if cap < amount:
            amount, binding = max(zero, cap), name
    if sigma > limits.max_volatility:
        return none("volatility limit")
    steps = (amount / price / limits.share_step).to_integral_value(ROUND_DOWN)
    shares = steps * limits.share_step
    if shares <= 0:
        return none(f"{binding}: less than one tradable unit")
    notional = shares * price
    if gross_edge_bps <= 0 or cost_bps(notional) > limits.max_cost_share * gross_edge_bps:
        return none("minimum trade size: costs exceed the allowed share of gross edge")
    return Size(shares, notional, float(notional / equity), binding)


def drawdown_state(values, limit: float = 0.15) -> dict:
    """Peak-to-current drawdown of an account value history and whether the stop latched."""
    peak, worst, current, latched = -math.inf, 0.0, 0.0, False
    for value in values:
        peak = max(peak, float(value))
        current = 1 - float(value) / peak
        worst = max(worst, current)
        latched = latched or current >= limit
    return {"current": current, "worst": worst, "stopped": latched}
