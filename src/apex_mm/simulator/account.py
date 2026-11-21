from dataclasses import dataclass


@dataclass
class Account:
    inventory: int = 0
    cash: float = 0
    basis: float = 0
    gross_realized: float = 0
    fees: float = 0

    def fill(self, signed: int, price: int, unit_fee: float):
        old = self.inventory
        new = old + signed
        if old * signed >= 0:
            self.basis = (abs(old) * self.basis + abs(signed) * price) / abs(new)
        else:
            self.gross_realized += (
                min(abs(old), abs(signed)) * (price - self.basis) * (1 if old > 0 else -1)
            )
            if old * new < 0:
                self.basis = price
        if not new:
            self.basis = 0
        self.inventory = new
        fee = abs(signed) * unit_fee
        self.fees += fee
        self.cash -= signed * price + fee

    def equity(self, mid: float) -> float:
        return self.cash + self.inventory * mid
