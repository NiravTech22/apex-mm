"""What a purchase really costs at each venue.

Kalshi taker fee per contract: 0.07 * M * P * (1 - P), where M is the series multiplier.
It is linear in quantity at a given price, so it can sit inside a linear program exactly;
only the final cash rounding is non-linear, and `cash` applies that exactly afterwards.
Canadian residents cannot trade on Kalshi directly; dealers charge a flat fee instead.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

TAKER = Decimal("0.07")
QUADRATIC = {"quadratic", "quadratic_with_maker_fees", "quadratic_with_combo_maker_fees"}


class UnknownFee(ValueError):
    pass


@dataclass(frozen=True)
class FeeModel:
    venue: str
    coefficient: Decimal = Decimal(0)
    flat: Decimal = Decimal(0)
    precision: Decimal = Decimal("0.01")

    def per_contract(self, price: Decimal) -> Decimal:
        return self.coefficient * price * (1 - price) + self.flat

    def cash(self, fills: Iterable[tuple[Decimal, Decimal]]) -> Decimal:
        """Cash debited for one order's (price, quantity) fills, rounded up to the cent grid.

        Kalshi rounds each fill and rebates accumulated overpayment within the order, which
        nets to one round-up per order. It can still differ by one unit on tiny fills.
        """
        fills = list(fills)
        total = sum((q * (p + self.per_contract(p)) for p, q in fills), Decimal(0))
        return total.quantize(self.precision, rounding=ROUND_CEILING)


def fee_model(venue: str, settings: dict, fee_type: str | None, multiplier) -> FeeModel:
    precision = Decimal(str(settings.get("precision", "0.01")))
    if "flat_per_contract" in settings:
        return FeeModel(venue, flat=Decimal(str(settings["flat_per_contract"])),
                        precision=precision)
    if fee_type not in QUADRATIC or multiplier is None:
        raise UnknownFee(f"no published formula for fee type {fee_type!r}")
    return FeeModel(venue, TAKER * Decimal(str(multiplier)), precision=precision)
