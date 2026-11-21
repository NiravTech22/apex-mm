import math
from dataclasses import dataclass

from apex_mm.environments.market_making_env import ACTIONS, MarketMakingEnv


@dataclass(frozen=True)
class Classical:
    name: str
    gamma: float = 0.08
    kappa: float = 1.0
    sigma_floor: float = 0.35
    horizon_seconds: float = 8.0
    size: int = 1

    def offsets(self, inventory: int, vol: float, seconds_left: int) -> tuple[float, float]:
        if self.name == "fixed":
            return 1, 1
        if self.name == "skew":
            return 1 + max(0, inventory) / 2, 1 + max(0, -inventory) / 2
        if (
            self.name != "as"
            or min(self.gamma, self.kappa, self.sigma_floor, self.horizon_seconds) <= 0
        ):
            raise ValueError("invalid analytical strategy")
        variance = max(self.sigma_floor, vol) ** 2 * min(self.horizon_seconds, seconds_left)
        skew = self.gamma * inventory * variance
        half = 0.5 * self.gamma * variance + math.log1p(self.gamma / self.kappa) / self.gamma
        return half + skew, half - skew

    def action(self, env: MarketMakingEnv) -> int:
        b, a = self.offsets(env.account.inventory, env.vol, env.steps - env.t)
        return min(
            (i for i, quote in enumerate(ACTIONS) if quote[2] == self.size),
            key=lambda i: (ACTIONS[i][0] - b) ** 2 + (ACTIONS[i][1] - a) ** 2,
        )
