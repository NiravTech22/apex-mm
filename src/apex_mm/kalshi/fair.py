"""Mispricing: compare a fair probability with what a contract costs after fees.

Unlike arbitrage this can lose money. Three fair-value sources are supported:
- `coherent`: the closest set of prices that a single probability distribution could
  produce. It shows which quote disagrees with its siblings, not what is true.
- `digital`: a driftless lognormal model for price-level contracts.
- forecasts: your own probabilities, each with a standard error and a timestamp.
"""

import csv
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from math import exp, log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm

from apex_mm.kalshi.fees import FeeModel
from apex_mm.kalshi.states import StateSpace, has_strikes
from apex_mm.kalshi.types import Book, Market


@dataclass(frozen=True)
class Forecast:
    ticker: str
    probability: float
    stderr: float
    as_of: datetime
    source: str


def coherent(space: StateSpace, books: dict[str, Book], max_spread=Decimal("0.10")) -> dict:
    """Spread-weighted projection of mid prices onto the arbitrage-free set."""
    quoted = []
    for index, ticker in enumerate(space.markets):
        book = books.get(ticker)
        if book and book.yes and book.no and 0 <= book.yes_ask - book.yes_bid <= max_spread:
            quoted.append((index, ticker, float((book.yes_ask + book.yes_bid) / 2),
                           float(book.yes_ask - book.yes_bid) / 2))
    if len(quoted) < 2:
        return {}
    payoff = np.array(space.payoff, dtype=float)[:, [q[0] for q in quoted]].T
    mid = np.array([q[2] for q in quoted])
    weight = 1 / np.maximum([q[3] for q in quoted], 0.005)
    penalty = 1e4 * weight.max()  # enforces that state probabilities sum to one
    state, _ = nnls(np.vstack([payoff * weight[:, None], np.full(payoff.shape[1], penalty)]),
                    np.append(mid * weight, penalty))
    fitted = payoff @ (state / state.sum())
    return {q[1]: {"mid": round(q[2], 4), "coherent": round(float(f), 4),
                   "gap": round(float(f) - q[2], 4),
                   "gap_in_half_spreads": round((float(f) - q[2]) / max(q[3], 0.005), 2)}
            for q, f in zip(quoted, fitted, strict=True)}


def digital(market: Market, spot: float, vol: float, years: float) -> float:
    """P(YES) when log price is normal with annual volatility `vol` and zero drift."""
    if not has_strikes(market) or min(spot, vol, years) <= 0:
        raise ValueError(f"{market.ticker}: needs numeric strikes and positive spot, vol, time")

    def below(level):
        if level is None or level <= 0:
            return 0.0
        return float(norm.cdf((log(float(level) / spot) + vol**2 * years / 2)
                              / (vol * sqrt(years))))

    if market.strike_type.startswith("greater"):
        return 1 - below(market.floor)
    if market.strike_type.startswith("less"):
        return below(market.cap)
    return below(market.cap) - below(market.floor)


def digital_stderr(market: Market, spot: float, vol: float, years: float, vol_error: float):
    """Model uncertainty from not knowing volatility: half the spread of the two answers."""
    low, high = (digital(market, spot, vol * exp(s * vol_error), years) for s in (-1, 1))
    return abs(high - low) / 2


def read_forecasts(path: Path, now: datetime, max_age_hours: float) -> list[Forecast]:
    rows = []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream), 2):
            try:
                stamp = datetime.fromisoformat(row["as_of"])
                item = Forecast(row["ticker"].strip(), float(row["probability"]),
                                float(row["stderr"]), stamp, row["source"].strip())
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if stamp.tzinfo is None:
                raise ValueError(f"{path} line {number}: as_of needs a UTC offset")
            if not 0 <= item.probability <= 1 or not 0 < item.stderr < 1:
                raise ValueError(f"{path} line {number}: probability in [0,1], stderr in (0,1)")
            age = (now - stamp.astimezone(UTC)).total_seconds() / 3600
            if 0 <= age <= max_age_hours:
                rows.append(item)
    return rows


def signal(forecast: Forecast, book: Book, fee: FeeModel, *, bankroll: Decimal, z: float,
           kelly: float, max_fraction: float, min_edge: Decimal) -> dict | None:
    """Best side to buy if the edge survives fees and a z-standard-error haircut.

    Sizing is fractional Kelly on the *haircut* probability: f* = (p - c) / (1 - c).
    """
    best = None
    for side in ("yes", "no"):
        fair = forecast.probability if side == "yes" else 1 - forecast.probability
        safe = Decimal(str(round(max(0.0, fair - z * forecast.stderr), 6)))
        good = [x for x in getattr(book, side)
                if safe - x.price - fee.per_contract(x.price) >= min_edge]
        if not good:
            continue
        top = good[0].price + fee.per_contract(good[0].price)
        fraction = min(kelly * float((safe - top) / (1 - top)), max_fraction)
        budget = Decimal(str(fraction)) * bankroll
        fills = []
        for level in good:
            each = level.price + fee.per_contract(level.price)
            quantity = min(int(level.size), int(budget / each))
            if quantity < 1:
                break
            fills.append((level.price, Decimal(quantity)))
            budget -= quantity * each
        if not fills:
            continue
        count = sum(q for _, q in fills)
        cash = fee.cash(fills)
        safe_ev = safe * count - cash
        if safe_ev <= 0 or (best and safe_ev <= Decimal(best["haircut_ev"])):
            continue
        best = {"ticker": forecast.ticker, "side": side, "contracts": str(count),
                "limit": str(fills[-1][0]), "cost": str(cash), "fair": round(fair, 4),
                "haircut_fair": str(safe), "break_even": str(round(cash / count, 4)),
                "expected_profit": str(round(Decimal(str(fair)) * count - cash, 2)),
                "haircut_ev": str(round(safe_ev, 4)), "max_loss": str(cash),
                "source": forecast.source}
    return best
