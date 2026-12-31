import math
from dataclasses import dataclass

from apex_mm.environments.market_making_env import ACTIONS, MarketMakingEnv, Quote


def as_half_spread(gamma: float, k: float, variance_time: float, maker_fee: float = 0.0) -> float:
    """gamma*sigma^2*tau/2 + ln(1 + gamma/k)/gamma + fee, in ticks.

    The filled quote pays the fee, so the fill intensity's optimum shifts out by exactly
    the fee (docs/MATH.md). `variance_time` is sigma^2*tau.
    """
    if gamma <= 0 or k <= 0 or variance_time < 0:
        raise ValueError("gamma and k must be positive and variance nonnegative")
    return 0.5 * gamma * variance_time + math.log1p(gamma / k) / gamma + maker_fee


def fee_in_ticks(fee_bps: float, price: float, tick_size: float) -> float:
    return fee_bps * 1e-4 * price / tick_size


@dataclass(frozen=True)
class Classical:
    """fixed, skew, as (no fee term) and as-fee.

    `action` maps offsets to the nearest PPO grid action (archived behaviour);
    with `free=True` the policy quotes its own whole-tick offsets instead.
    """

    name: str
    gamma: float = 0.08
    kappa: float = 1.0
    sigma_floor: float = 0.35
    horizon_seconds: float = 8.0
    size: int = 1
    free: bool = False
    half: float = 1.0  # base offset of the fixed and skew policies, in ticks

    def offsets(
        self, inventory: int, vol: float, seconds_left: float, maker_fee: float = 0.0
    ) -> tuple[float, float]:
        if self.name == "fixed":
            return self.half, self.half
        if self.name == "skew":
            return self.half + max(0, inventory) / 2, self.half + max(0, -inventory) / 2
        if (
            self.name not in ("as", "as-fee")
            or min(self.gamma, self.kappa, self.sigma_floor, self.horizon_seconds) <= 0
        ):
            raise ValueError("invalid analytical strategy")
        variance = max(self.sigma_floor, vol) ** 2 * min(self.horizon_seconds, seconds_left)
        skew = self.gamma * inventory * variance
        fee = maker_fee if self.name == "as-fee" else 0.0
        half = as_half_spread(self.gamma, self.kappa, variance, fee)
        return half + skew, half - skew

    def action(self, env: MarketMakingEnv) -> int | Quote:
        fee = (env.maker_fee if env.maker_fee_bps is None
               else fee_in_ticks(env.maker_fee_bps, env.mid, 1.0))
        b, a = self.offsets(env.account.inventory, env.vol, env.steps - env.t, fee)
        if self.free:  # at least one tick from mid, like the grid
            return Quote(max(1, math.ceil(b - 1e-9)), max(1, math.ceil(a - 1e-9)), self.size)
        return min(
            (i for i, quote in enumerate(ACTIONS) if quote[2] == self.size),
            key=lambda i: (ACTIONS[i][0] - b) ** 2 + (ACTIONS[i][1] - a) ** 2,
        )
