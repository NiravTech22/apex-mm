from dataclasses import dataclass, field
from typing import Literal

Side = Literal["buy", "sell"]
Kind = Literal["limit", "market"]


@dataclass(slots=True)
class Order:
    order_id: int
    timestamp: int
    side: Side
    order_type: Kind
    price_ticks: int | None
    quantity: int
    trader_id: str
    remaining_quantity: int = field(init=False)
    status: str = field(init=False, default="new")

    def __post_init__(self):
        self.remaining_quantity = self.quantity


@dataclass(frozen=True, slots=True)
class Trade:
    timestamp: int
    price: int
    quantity: int
    maker: str
    taker: str
    maker_id: int
    taker_id: int
    side: Side  # aggressor
