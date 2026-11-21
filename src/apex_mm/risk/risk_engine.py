from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    long: int = 8
    short: int = 8
    max_size: int = 3
    outstanding: int = 6
    drawdown: float = 40
    vol_limit: float = 5
    stale_ms: int = 2500

    def __post_init__(self):
        if min(vars(self).values()) <= 0:
            raise ValueError("risk limits must be positive")

    def permits(
        self,
        side: str,
        size: int,
        inventory: int,
        bids: int,
        asks: int,
        age: int,
        volatility: float,
        halted: bool,
    ) -> bool:
        return (
            side in ("buy", "sell")
            and 0 < size <= self.max_size
            and not halted
            and 0 <= age <= self.stale_ms
            and volatility <= self.vol_limit
            and bids + asks + size <= self.outstanding
            and (
                inventory + bids + size <= self.long
                if side == "buy"
                else inventory - asks - size >= -self.short
            )
        )
