"""Per-order cost components in basis points, read from configs/costs.yaml.

The entry half-spread is never a component: edges are measured against the ask (buys)
or bid (sells), which already contain it. The exit half-spread is a component of a buy,
because the expected future price is a midpoint and the position is later sold at a bid.
"""

from dataclasses import dataclass
from decimal import Decimal

from apex_mm.config import settings


@dataclass(frozen=True)
class CostModel:
    name: str
    commission_per_order: float = 0.0
    commission_bps: float = 0.0
    fx_bps: float = 0.0
    slippage_bps: float = 0.0
    sec_per_million: float = 0.0
    taf_per_share: float = 0.0
    taf_cap: float = 0.0
    multiplier: float = 1.0  # 2.0 = the doubled-cost validation rule

    def __post_init__(self):
        if min(self.commission_per_order, self.commission_bps, self.fx_bps, self.slippage_bps,
               self.sec_per_million, self.taf_per_share, self.taf_cap, self.multiplier) < 0:
            raise ValueError("costs must be nonnegative")

    def order(self, side: str, price: float, shares: float) -> dict[str, float]:
        """Components of one order, in bps of its notional."""
        if side not in ("buy", "sell") or price <= 0 or shares <= 0:
            raise ValueError("orders need a side, a positive price and a positive size")
        notional = price * shares
        out = {"commission": self.commission_bps + 1e4 * self.commission_per_order / notional,
               "fx": self.fx_bps, "slippage": self.slippage_bps,
               "sec_fee": 0.0, "finra_taf": 0.0}
        if side == "sell":
            out["sec_fee"] = self.sec_per_million / 100  # $ per million = 1/100 bp
            taf = self.taf_per_share * shares
            out["finra_taf"] = 1e4 * (min(taf, self.taf_cap) if self.taf_cap else taf) / notional
        return {k: v * self.multiplier for k, v in out.items()}

    def round_trip(self, price: float, shares: float, half_spread_bps: float) -> dict[str, float]:
        """Costs of buying now and selling later; the entry half-spread is excluded."""
        entry = {f"entry_{k}": v for k, v in self.order("buy", price, shares).items()}
        leave = {f"exit_{k}": v for k, v in self.order("sell", price, shares).items()}
        return entry | leave | {"exit_half_spread": half_spread_bps * self.multiplier}


def cost_model(schedule: str, slippage: str = "mid_cap", multiplier: float = 1.0) -> CostModel:
    config = settings("costs")
    if schedule not in config["schedules"]:
        raise ValueError(f"unknown cost schedule {schedule!r}")
    entry, us = config["schedules"][schedule], config["us_regulatory"]
    if entry["kind"] != "equity":
        raise ValueError(f"{schedule} is not an equity schedule")
    regulated = bool(entry["us_regulatory"])
    return CostModel(
        schedule, float(entry["commission_per_order"]), float(entry["commission_bps"]),
        float(entry["fx_bps_per_side"]), float(config["slippage_bps"][slippage]),
        float(us["sec_section31_per_million"]) if regulated else 0.0,
        float(us["finra_taf_per_share"]) if regulated else 0.0,
        float(us["finra_taf_cap"]) if regulated else 0.0, multiplier)


def total(components: dict[str, float]) -> float:
    return float(sum(components.values()))


def shares_for(notional: Decimal, price: Decimal) -> float:
    return float(notional / price)
