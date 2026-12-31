"""Find the basket with the largest guaranteed profit, as a mixed-integer program.

    maximise    t - h * cost
    subject to  payoff(state) - cost >= t   for every settlement state
                cost <= capital,  0 <= contracts at a price level <= displayed size

`t` is the worst-case profit and `h` the return the same cash would earn elsewhere until
settlement. By the fundamental theorem of asset pricing, a positive `t` exists exactly when
no probability distribution over the states is consistent with the quoted prices. YES+NO,
"dutch book" and strike-ladder arbitrage are all special cases, so none is hard-coded.

The solver works in floating point; its answer is only a proposal. Profit is recomputed
in exact decimals, with cash rounding, for every state before anything is reported.
"""

import hashlib
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from apex_mm.kalshi.fees import FeeModel
from apex_mm.kalshi.states import StateSpace
from apex_mm.kalshi.types import Book


@dataclass(frozen=True)
class Leg:
    ticker: str
    side: str
    fills: tuple[tuple[Decimal, Decimal], ...]  # (price, contracts), cheapest first
    cash: Decimal

    @property
    def quantity(self) -> Decimal:
        return sum((q for _, q in self.fills), Decimal(0))

    @property
    def limit(self) -> Decimal:
        return self.fills[-1][0]


@dataclass(frozen=True)
class Arbitrage:
    legs: tuple[Leg, ...]
    cost: Decimal
    worst_profit: Decimal
    best_profit: Decimal
    worst_state: str

    @property
    def key(self) -> str:
        text = "|".join(sorted(f"{x.ticker}:{x.side}" for x in self.legs))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def leg_payoff(space: StateSpace, state: int, ticker: str, side: str) -> int:
    yes = space.payoff[state][space.markets.index(ticker)]
    return yes if side == "yes" else 1 - yes


def profits(space: StateSpace, legs) -> list[Decimal]:
    """Exact profit in each state, after fees and rounding."""
    cost = sum((x.cash for x in legs), Decimal(0))
    return [sum((x.quantity * leg_payoff(space, s, x.ticker, x.side) for x in legs), Decimal(0))
            - cost for s in range(len(space.payoff))]


def _program(space: StateSpace, columns, unit, size, hurdle: float, capital: float,
             integral: bool, time_limit: float):
    pays = np.array([[leg_payoff(space, s, m, side) for m, side, _ in columns]
                     for s in range(len(space.payoff))], dtype=float)
    rows = np.vstack([np.column_stack([pays - unit, -np.ones(len(pays))]), np.append(unit, 0.0)])
    lower = np.append(np.zeros(len(pays)), -np.inf)
    upper = np.append(np.full(len(pays), np.inf), capital)
    return milp(np.append(hurdle * unit, -1.0),
                constraints=LinearConstraint(rows, lower, upper),
                bounds=Bounds(np.zeros(len(columns) + 1), np.append(size, np.inf)),
                integrality=np.append(np.full(len(columns), int(integral)), 0),
                options={"time_limit": time_limit})


def _columns(space: StateSpace, books: dict[str, Book], fee: FeeModel):
    columns = [(m, side, level) for m in space.markets if m in books
               for side in ("yes", "no") for level in getattr(books[m], side)]
    return columns, np.array([float(x.price + fee.per_contract(x.price)) for _, _, x in columns])


def screen(space: StateSpace, books: dict[str, Book], fee: FeeModel) -> bool:
    """Could any arbitrage exist at these prices? Ignores displayed size and rounding."""
    columns, unit = _columns(space, books, fee)
    if not columns:
        return False
    answer = _program(space, columns, unit, np.ones(len(columns)), 0.0, np.inf, False, 5.0)
    return answer.x is not None and -answer.fun > 1e-7


def solve(space: StateSpace, books: dict[str, Book], fee: FeeModel, *, capital: Decimal,
          hurdle: float = 0.0, min_profit: Decimal = Decimal("0.01"),
          time_limit: float = 5.0) -> Arbitrage | None:
    if not screen(space, books, fee):  # rules out nearly every event cheaply
        return None
    columns, unit = _columns(space, books, fee)
    size = np.array([int(x.size) for _, _, x in columns], dtype=float)
    chosen = _program(space, columns, unit, size, hurdle, float(capital), True, time_limit)
    if chosen.x is None:
        return None
    fills: dict[tuple[str, str], list] = {}
    for (market, side, level), quantity in zip(columns, chosen.x[:-1], strict=True):
        if round(quantity) > 0:
            fills.setdefault((market, side), []).append((level.price, Decimal(round(quantity))))
    legs = tuple(Leg(m, side, tuple(x), fee.cash(x)) for (m, side), x in fills.items())
    if not legs:
        return None
    outcome = profits(space, legs)
    worst = min(outcome)
    cost = sum((x.cash for x in legs), Decimal(0))
    if worst < min_profit or cost > capital or worst <= Decimal(str(hurdle)) * cost:
        return None
    return Arbitrage(legs, cost, worst, max(outcome), space.labels[outcome.index(worst)])
