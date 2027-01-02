"""Point-in-time positions and base-currency daily returns for a holdings snapshot.

Returns use adjusted closes (splits and dividends) converted to the base
currency with the FX series on the same day: (1 + r_local)(1 + r_fx) - 1.
`USDCAD` is CAD per USD; a CAD holding in a USD base uses its reciprocal.

Missing data is explicit, never filled: a day without a price (or without FX)
has no return, and the next available day's return spans the gap. Rows with
any missing asset are then dropped before estimation and counted. Daily moves
beyond `suspect_move` in local currency are listed as suspected unadjusted
corporate actions so they are visible rather than silently used.
Only observations on or before the as-of date are read.
"""

import bisect
from datetime import date, timedelta

import numpy as np
import pandas as pd

from apex_mm.data.providers.bars import BarProvider

FX_SYMBOL = "USDCAD"
STALE_DAYS = 7


def fx_series(bars: BarProvider, local: str, base: str) -> pd.Series | None:
    """Base-currency units per one local unit, by date; None when no conversion is needed."""
    if local == base:
        return None
    if {local, base} != {"USD", "CAD"}:
        raise ValueError(f"unsupported currency pair {local}->{base}")
    frame = bars.bars(FX_SYMBOL)
    if frame is None:
        raise ValueError(f"FX series {FX_SYMBOL} is missing; parity is never assumed")
    series = frame["close"].astype(float)
    return series if (local, base) == ("USD", "CAD") else 1.0 / series


def _latest(series: pd.Series, day: date, what: str) -> tuple[date, float]:
    dates = list(series.index)
    index = bisect.bisect_right(dates, day) - 1
    if index < 0:
        raise ValueError(f"no {what} on or before {day}")
    if (day - dates[index]) > timedelta(days=STALE_DAYS):
        raise ValueError(f"stale {what}: latest {dates[index]} for {day}")
    return dates[index], float(series.iloc[index])


def positions(holdings: list[dict], bars: BarProvider, as_of: date, base: str) -> list[dict]:
    """Holdings aggregated by symbol and valued with raw closes and FX on or before as_of."""
    grouped: dict[tuple[str, str], float] = {}
    for row in holdings:
        key = (row["symbol"].upper(), row["currency"].upper())
        grouped[key] = grouped.get(key, 0.0) + float(row["quantity"])
    out = []
    for (symbol, currency), quantity in sorted(grouped.items()):
        frame = bars.bars(symbol)
        if frame is None:
            raise ValueError(f"no bars for holding {symbol}")
        price_day, price = _latest(frame["close"], as_of, f"price for {symbol}")
        fx = fx_series(bars, currency, base)
        rate = 1.0 if fx is None else _latest(fx, as_of, f"FX {currency}->{base}")[1]
        out.append({"symbol": symbol, "currency": currency, "quantity": quantity,
                    "price": price, "price_date": price_day.isoformat(), "fx": rate,
                    "value": quantity * price * rate})
    total = sum(p["value"] for p in out)
    if total <= 0:
        raise ValueError("portfolio has no positive value")
    for p in out:
        p["weight"] = p["value"] / total
    return out


def calendar(bars: BarProvider, symbol: str, as_of: date, window: int) -> list[date]:
    frame = bars.bars(symbol)
    if frame is None:
        raise ValueError(f"no bars for calendar symbol {symbol}")
    days = [d for d in frame.index if d <= as_of]
    if len(days) < window + 1:
        raise ValueError(f"calendar has {len(days)} days on or before {as_of}; need {window + 1}")
    return days[-(window + 1):]


def base_returns(bars: BarProvider, currencies: dict[str, str], base: str,
                 days: list[date], suspect_move: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Daily base-currency returns on `days[1:]`, NaN where a price or FX is missing."""
    report, columns = {}, {}
    for symbol, currency in currencies.items():
        frame = bars.bars(symbol)
        if frame is None:
            raise ValueError(f"no bars for {symbol}")
        local = frame["adj_close"].astype(float)
        local = local[(local.index >= days[0]) & (local.index <= days[-1])]
        fx = fx_series(bars, currency, base)
        value = local if fx is None else local * fx.reindex(local.index)
        missing_fx = int(value.isna().sum() - local.isna().sum())
        value = value.dropna()
        returns = value.pct_change().iloc[1:]
        local_moves = local.reindex(value.index).pct_change().iloc[1:]
        suspects = [d.isoformat() for d, r in local_moves.items() if abs(r) > suspect_move]
        aligned = returns.reindex(days[1:])
        columns[symbol] = aligned
        report[symbol] = {"currency": currency, "observations": int(aligned.notna().sum()),
                          "missing_days": int(aligned.isna().sum()), "missing_fx_days": missing_fx,
                          "coverage": float(aligned.notna().mean()),
                          "suspect_corporate_actions": suspects}
    return pd.DataFrame(columns, index=pd.Index(days[1:], name="date")), report


def complete_rows(returns: pd.DataFrame, min_coverage: float) -> tuple[pd.DataFrame, dict]:
    low = {c: float(returns[c].notna().mean()) for c in returns
           if returns[c].notna().mean() < min_coverage}
    if low:
        raise ValueError(f"coverage below {min_coverage}: {low}")
    clean = returns.dropna()
    if len(clean) < 2:
        raise ValueError("fewer than two complete return rows")
    return clean, {"rows": len(returns), "complete_rows": len(clean),
                   "dropped_rows": int(len(returns) - len(clean))}


def benchmark_returns(bars: BarProvider, symbol: str, base: str, days: list[date],
                      currency: str = "USD") -> pd.Series:
    frame, _ = base_returns(bars, {symbol: currency}, base, days)
    return frame[symbol]


def as_array(frame: pd.DataFrame) -> np.ndarray:
    return frame.to_numpy(dtype=float)
