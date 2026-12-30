"""Enumerate every way an event can settle, and what each contract pays in each case.

A `StateSpace` is the whole basis for calling something an arbitrage, so construction is
conservative: when settlement logic cannot be proven from structured API fields, extra
states are kept (which can only hide an arbitrage, never invent one) or the group is split.
"""

import itertools
import re
from dataclasses import dataclass
from decimal import Decimal

from apex_mm.kalshi.types import Event, Market

NUMERIC = {"greater", "greater_or_equal", "less", "less_or_equal", "between"}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
MAX_RELATION_MARKETS = 12


@dataclass(frozen=True)
class StateSpace:
    name: str
    basis: str
    markets: tuple[str, ...]
    labels: tuple[str, ...]
    payoff: tuple[tuple[int, ...], ...]  # payoff[state][market] = what YES pays

    @classmethod
    def build(cls, name, basis, markets, rows) -> "StateSpace":
        unique = {}
        for label, row in rows:
            unique.setdefault(tuple(int(x) for x in row), label)
        return cls(name, basis, tuple(markets), tuple(unique.values()), tuple(unique))


def pays(market: Market, value: Decimal) -> bool:
    kind, low, high = market.strike_type, market.floor, market.cap
    if kind == "greater":
        return value > low
    if kind == "greater_or_equal":
        return value >= low
    if kind == "less":
        return value < high
    if kind == "less_or_equal":
        return value <= high
    return low <= value <= high


def has_strikes(market: Market) -> bool:
    if market.strike_type == "between":
        return market.floor is not None and market.cap is not None and market.floor <= market.cap
    if market.strike_type in ("greater", "greater_or_equal"):
        return market.floor is not None
    return market.strike_type in NUMERIC and market.cap is not None


def rule_skeleton(market: Market) -> str:
    """Settlement rules with only this market's own strikes blanked out.

    Two contracts share an underlying only if nothing else in their rules differs, so a
    different player, date or data source keeps them apart.
    """
    strikes = {x for x in (market.floor, market.cap) if x is not None}

    def blank(match):
        text = match.group(0).rstrip(",")
        return "#" if Decimal(text.replace(",", "")) in strikes else match.group(0)

    return " ".join(NUMBER.sub(blank, market.rules).split())


def sample_values(markets, grid: Decimal | None) -> list[Decimal]:
    """One settlement value from every region the strikes cut the number line into."""
    cuts = sorted({x for m in markets for x in (m.floor, m.cap) if x is not None})
    if grid:
        return sorted({(c // grid + k) * grid for c in cuts for k in (-1, 0, 1, 2)})
    middles = [(a + b) / 2 for a, b in itertools.pairwise(cuts)]
    return sorted({cuts[0] - 1, *cuts, *middles, cuts[-1] + 1})


def numeric_space(name, markets, grid) -> StateSpace:
    rows = [(f"settles at {v:f}", [pays(m, v) for m in markets])
            for v in sample_values(markets, grid)]
    basis = "numeric strikes" + (f" on a {grid} settlement grid" if grid else "")
    return StateSpace.build(name, basis, [m.ticker for m in markets], rows)


def exclusive_space(name, markets) -> StateSpace:
    rows = [(f"{m.label} wins", [i == j for j in range(len(markets))])
            for i, m in enumerate(markets)]
    # "At most one" is all the exchange promises, so nobody winning stays possible.
    rows.append(("none of these wins", [False] * len(markets)))
    return StateSpace.build(name, "mutually exclusive event", [m.ticker for m in markets], rows)


def event_spaces(event: Event, grids: dict | None = None) -> list[StateSpace]:
    markets = [m for m in event.markets if m.usable]
    if not markets:
        return []
    raw_grid = (grids or {}).get(event.series)
    grid = Decimal(str(raw_grid)) if raw_grid else None
    if event.collateral == "MECNET":
        if all(has_strikes(m) for m in markets):
            space = numeric_space(event.ticker, markets, grid)
            if all(sum(row) <= 1 for row in space.payoff):
                return [space]
            # Strikes contradict the exchange's own "at most one" flag: trust the flag.
        return [exclusive_space(event.ticker, markets)]
    groups: dict[tuple, list[Market]] = {}
    for market in markets:
        if has_strikes(market) and market.rules:
            key = (rule_skeleton(market) if market.strike_type != "between" else market.ticker,
                   market.strike_type, market.subject, market.close_time)
        else:
            key = (market.ticker,)
        groups.setdefault(key, []).append(market)
    spaces = []
    for number, group in enumerate(groups.values()):
        name = event.ticker if len(groups) == 1 else f"{event.ticker}#{number}"
        if has_strikes(group[0]):
            spaces.append(numeric_space(name, group, grid))
        else:
            spaces.append(StateSpace.build(name, "single contract", [group[0].ticker],
                                           [("YES", [True]), ("NO", [False])]))
    return spaces


def relation_space(name: str, tickers: list[str], rules: list[dict]) -> StateSpace:
    """States allowed by relationships a person verified from the contract rules."""
    if not 2 <= len(tickers) <= MAX_RELATION_MARKETS or len(set(tickers)) != len(tickers):
        raise ValueError(f"relation {name}: needs 2 to {MAX_RELATION_MARKETS} distinct markets")
    if not rules:
        raise ValueError(f"relation {name}: no rules given")
    rows = []
    for bits in itertools.product((False, True), repeat=len(tickers)):
        truth = dict(zip(tickers, bits, strict=True))
        if all(_holds(name, rule, truth) for rule in rules):
            rows.append((", ".join(t for t in tickers if truth[t]) or "all NO", bits))
    if not rows:
        raise ValueError(f"relation {name}: rules are contradictory")
    return StateSpace.build(name, "hand-verified relation", tickers, rows)


def _holds(name, rule: dict, truth: dict) -> bool:
    if len(rule) != 1:
        raise ValueError(f"relation {name}: each rule needs exactly one keyword")
    (kind, members), = rule.items()
    unknown = [m for m in members if m not in truth]
    if unknown:
        raise ValueError(f"relation {name}: {unknown} not listed under markets")
    values = [truth[m] for m in members]
    if kind == "implies" and len(values) == 2:
        return not values[0] or values[1]
    if kind == "equivalent":
        return len(set(values)) == 1
    if kind == "exclusive":
        return sum(values) <= 1
    if kind == "exhaustive":
        return any(values)
    raise ValueError(f"relation {name}: unknown rule {kind!r}")
