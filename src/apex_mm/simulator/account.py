"""Integer cash ledger for the simulated market maker.

Cash and fees are integers in the smallest unit, one hundredth of a tick
(`UNITS_PER_TICK`). Prices are integer ticks and the book's midprice is a whole
or half tick, so `Equity = Cash + Inventory x Mid` is exact in units.

Fee rounding rule: the fee for one fill is quantity x rate converted to units
and rounded half up to a whole unit, once per fill. The configured rates (0.04,
0.12 and their doubles) are whole units per share, so no rounding occurs in the
study configurations. Average cost basis and realized P&L are exact fractions.
The float properties (`cash`, `fees`, `basis`, `gross_realized`, `equity`) keep
the original interface; each is a single conversion of an exact value.

A fee can also be a rate in basis points of notional (`fill(..., fee_bps=...)`):
quantity x price x bps / 10,000 ticks, rounded half up once per fill.
"""

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

UNITS_PER_TICK = 100


def fee_units(quantity: int, unit_fee: float) -> int:
    exact = Decimal(abs(quantity)) * Decimal(str(unit_fee)) * UNITS_PER_TICK
    return int(exact.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def fee_units_bps(quantity: int, price: int, fee_bps: float) -> int:
    exact = Decimal(abs(quantity) * price) * Decimal(str(fee_bps)) * UNITS_PER_TICK / 10000
    return int(exact.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def to_units(ticks) -> Fraction:
    return Fraction(ticks) * UNITS_PER_TICK


@dataclass
class Account:
    inventory: int = 0
    cash_units: int = 0
    fee_units: int = 0
    basis_exact: Fraction = field(default_factory=Fraction)
    realized_exact: Fraction = field(default_factory=Fraction)  # gross, in ticks
    fills: int = 0

    def fill(self, signed: int, price: int, unit_fee: float = 0, *, fee_bps: float | None = None):
        if not isinstance(price, int) or not isinstance(signed, int) or signed == 0:
            raise ValueError("fills need a nonzero integer quantity and an integer tick price")
        old = self.inventory
        new = old + signed
        if old * signed >= 0:
            self.basis_exact = (abs(old) * self.basis_exact + abs(signed) * price) / abs(new)
        else:
            closed = min(abs(old), abs(signed))
            self.realized_exact += closed * (price - self.basis_exact) * (1 if old > 0 else -1)
            if old * new < 0:
                self.basis_exact = Fraction(price)
        if not new:
            self.basis_exact = Fraction(0)
        self.inventory = new
        fee = (fee_units(signed, unit_fee) if fee_bps is None
               else fee_units_bps(signed, price, fee_bps))
        self.fee_units += fee
        self.cash_units -= signed * price * UNITS_PER_TICK + fee
        self.fills += 1

    def equity_units(self, mid) -> Fraction:
        """Exact equity in units; an integer whenever mid is a whole or half tick."""
        return self.cash_units + self.inventory * to_units(mid)

    def equity(self, mid) -> float:
        return float(self.equity_units(mid) / UNITS_PER_TICK)

    @property
    def cash(self) -> float:
        return self.cash_units / UNITS_PER_TICK

    @cash.setter
    def cash(self, ticks) -> None:  # test and stress hook; must be representable in units
        units = to_units(Fraction(str(ticks)) if isinstance(ticks, float) else ticks)
        if units.denominator != 1:
            raise ValueError("cash must be a whole number of units")
        self.cash_units = int(units)

    @property
    def fees(self) -> float:
        return self.fee_units / UNITS_PER_TICK

    @property
    def basis(self) -> float:
        return float(self.basis_exact)

    @property
    def gross_realized(self) -> float:
        return float(self.realized_exact)
