"""Turn holdings and written rules into a short list of trades to place by hand.

What decides a trade:
- Sells happen only when a rule is broken (one stock or one sector too large), and only by
  enough to fix it. Tax-sheltered accounts are trimmed first.
- Buys use the cash freed (plus any new money), inside the same account, split between the
  allowed funds to minimise  0.5 * risk_aversion * variance + fees - validated drift.
- A single stock can be bought only if a signal for it passed real-data testing.

Volatility and correlation can be estimated usefully; expected returns mostly cannot, so the
plan rests on the former and ignores unproven forecasts.
"""

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision.decide import close_time
from apex_mm.portfolio.risk import ledoit_wolf

RULES = {"max_stock": 0.10, "max_sector": 0.30, "max_fund": 0.50, "max_turnover": 0.25,
         "min_trade": 50.0, "risk_aversion": 4.0, "fx_fee": 0.015, "usd_account": False}
SHELTERED = {"TFSA", "RRSP", "FHSA", "RESP", "LIRA"}
MIN_DAYS = 252


@dataclass(frozen=True)
class Asset:
    symbol: str
    kind: str  # stock or fund
    sector: str
    currency: str
    price: float  # in its own currency
    proxy: str  # ticker whose history stands in for its risk


def rules_from(config: dict) -> dict:
    given = config.get("rules") or {}
    if set(given) - set(RULES):
        raise ValueError(f"unknown rules: {sorted(set(given) - set(RULES))}")
    rules = {**RULES, **given}
    for name in ("max_stock", "max_sector", "max_fund", "max_turnover"):
        if not 0 < rules[name] <= 1:
            raise ValueError(f"{name} must be above 0 and at most 1")
    if rules["min_trade"] < 0 or rules["risk_aversion"] <= 0 or not 0 <= rules["fx_fee"] < 1:
        raise ValueError("min_trade, risk_aversion or fx_fee is out of range")
    return rules


def read_holdings(path: Path) -> list[dict]:
    """CSV: symbol,shares,price,currency,account,kind,sector,proxy (the last three optional)."""
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for number, raw in enumerate(csv.DictReader(stream), 2):
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()
                   if not isinstance(v, list)}
            try:
                item = {"symbol": row["symbol"].upper(), "shares": float(row["shares"]),
                        "price": float(row["price"]), "currency": row["currency"].upper(),
                        "account": row["account"].upper(), "kind": row.get("kind") or "stock",
                        "sector": row.get("sector") or "", "proxy": row.get("proxy", "").upper()}
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if (not item["symbol"] or not item["account"] or item["currency"] not in ("CAD", "USD")
                    or item["kind"] not in ("stock", "fund", "cash")
                    or not (0 < item["shares"] < math.inf and 0 < item["price"] < math.inf)):
                raise ValueError(f"{path} line {number}: check symbol, shares, price, "
                                 "currency (CAD or USD), account and kind (stock, fund or cash)")
            if item["kind"] == "stock" and not item["sector"]:
                raise ValueError(f"{path} line {number}: {item['symbol']} needs a sector")
            rows.append(item)
    if not rows:
        raise ValueError(f"{path}: no holdings")
    return rows


def history(tickers, bars_dir: Path, as_of: datetime) -> pd.DataFrame:
    """Aligned daily returns known before `as_of`, up to three years."""
    store, columns, missing = CSVBarStore(bars_dir), {}, []
    for ticker in sorted(set(tickers)):
        frame = store.bars(ticker)
        known = None if frame is None else frame[[close_time(d) < as_of for d in frame.index]]
        if known is None or known.empty or (as_of.date() - known.index[-1]).days > 7:
            missing.append(ticker)
        else:
            columns[ticker] = known["adj_close"].astype(float)
    if missing:
        raise ValueError(f"no recent price history for {', '.join(missing)}; download it, or give "
                         "a similar US-listed ticker in the proxy column")
    returns = pd.DataFrame(columns).dropna().pct_change().dropna().tail(756)
    if len(returns) < MIN_DAYS:
        raise ValueError(f"only {len(returns)} shared trading days of history; need {MIN_DAYS}")
    return returns


def required_sells(values: dict, assets: dict, total: float, rules: dict) -> tuple[dict, dict]:
    """Dollars to sell per symbol, with the reason. Biggest problems first if turnover binds."""
    sells, reasons, left = {}, {}, dict(values)
    for symbol, value in values.items():
        extra = value - rules["max_stock"] * total
        if assets[symbol].kind == "stock" and extra > 0:
            sells[symbol], left[symbol] = extra, value - extra
            reasons[symbol] = (f"{value / total:.0%} of your portfolio; the rule is "
                               f"{rules['max_stock']:.0%} per stock")
    sectors: dict[str, list[str]] = {}
    for symbol in values:
        if assets[symbol].kind == "stock":
            sectors.setdefault(assets[symbol].sector, []).append(symbol)
    for sector, members in sectors.items():
        held = sum(left[m] for m in members)
        extra = held - rules["max_sector"] * total
        if extra <= 0:
            continue
        for member in members:
            part = extra * left[member] / held
            sells[member] = sells.get(member, 0) + part
            note = f"{sector} is over the {rules['max_sector']:.0%} sector rule"
            reasons[member] = f"{reasons[member]}; {note}" if member in reasons else note
    room, kept = rules["max_turnover"] * total, {}
    for symbol in sorted(sells, key=lambda s: (-sells[s], s)):
        amount = min(sells[symbol], room)
        if amount > 0:
            kept[symbol] = amount
            room -= amount
    return kept, reasons


def split_buys(money: float, values: np.ndarray, cov: np.ndarray, buyable: np.ndarray,
               limit: np.ndarray, fee: np.ndarray, drift: np.ndarray, total: float,
               aversion: float) -> np.ndarray:
    """Dollars of each asset to buy. Convex, so the solution does not depend on the start."""
    index = np.flatnonzero(buyable & (limit > 1e-9))
    room = float(limit[index].sum()) if len(index) else 0.0
    spend = min(money, room)
    if spend <= 0:
        return np.zeros(len(values))
    base, matrix = values / total, cov

    def objective(x):
        weights = base.copy()
        weights[index] += x
        slope = aversion * matrix @ weights
        cost = (fee - drift)[index]
        return float(0.5 * aversion * weights @ matrix @ weights + cost @ x), slope[index] + cost

    caps = limit[index] / total
    answer = minimize(objective, caps * spend / room, jac=True, method="SLSQP",
                      bounds=[(0, c) for c in caps],
                      constraints={"type": "eq", "fun": lambda x: x.sum() - spend / total,
                                   "jac": lambda x: np.ones(len(x))},
                      options={"maxiter": 500, "ftol": 1e-12})
    if not answer.success:
        raise ValueError(f"could not split the purchases: {answer.message}")
    out = np.zeros(len(values))
    out[index] = np.clip(answer.x, 0, None) * total
    return out


def bad_month(returns: np.ndarray, weights: np.ndarray, draws: int = 20_000, seed: int = 11):
    """1-in-20 loss over 21 trading days, resampling real 7-day stretches of history."""
    daily, rng = returns @ weights, np.random.default_rng(seed)
    starts = rng.integers(0, len(daily) - 6, (draws, 3))
    days = daily[(starts[:, :, None] + np.arange(7)).reshape(draws, 21)]
    return float(np.quantile(np.prod(1 + days, axis=1) - 1, 0.05))


def make_plan(holdings: list[dict], candidates: list[dict], rules: dict, bars_dir: Path,
              as_of: datetime, *, usdcad: float, new_money: float = 0.0,
              new_money_account: str = "", drift_of=lambda symbol: 0.0) -> dict:
    if usdcad <= 0 or new_money < 0 or (new_money and not new_money_account):
        raise ValueError("needs a positive USD/CAD rate, and an account for any new money")
    rate = {"CAD": 1.0, "USD": usdcad}
    assets, values, where = {}, {}, {}
    for row in holdings:
        symbol = row["symbol"]
        asset = Asset(symbol, row["kind"], row["sector"], row["currency"], row["price"],
                      row["proxy"] or symbol)
        if assets.setdefault(symbol, asset) != asset:
            raise ValueError(f"{symbol} is described differently on two lines")
        worth = row["shares"] * row["price"] * rate[row["currency"]]
        values[symbol] = values.get(symbol, 0) + worth
        where.setdefault(symbol, {})
        where[symbol][row["account"]] = where[symbol].get(row["account"], 0) + worth
    store = CSVBarStore(bars_dir)
    for c in candidates:
        symbol = c["symbol"].upper()
        if symbol in assets:
            continue
        price = c.get("price")
        if price is None and c["currency"] == "USD" and store.bars(symbol) is not None:
            price = float(store.bars(symbol)["close"].iloc[-1])
        assets[symbol] = Asset(symbol, c.get("kind", "fund"), c.get("sector", ""), c["currency"],
                               float(price) if price else 0.0, (c.get("proxy") or symbol).upper())
        values[symbol] = 0.0
    total = sum(values.values()) + new_money
    sells, reasons = required_sells(values, assets, total, rules)

    names = list(assets)
    risky = [n for n in names if assets[n].kind != "cash"]
    table = history([assets[n].proxy for n in risky], bars_dir, as_of)
    daily = np.column_stack([table[assets[n].proxy].to_numpy() if n in risky
                             else np.zeros(len(table)) for n in names])
    cov = np.zeros((len(names), len(names)))
    spots = [names.index(n) for n in risky]
    cov[np.ix_(spots, spots)] = ledoit_wolf(daily[:, spots])[0] * 252

    def fee(symbol):
        away = assets[symbol].currency == "USD" and not rules["usd_account"]
        return rules["fx_fee"] if away else 0.0

    orders, cash = [], {new_money_account.upper(): new_money} if new_money else {}
    after = dict(values)
    for symbol, amount in sells.items():
        accounts = sorted(where[symbol], key=lambda a: (a not in SHELTERED, -where[symbol][a]))
        for account in accounts:
            part = min(amount, where[symbol][account])
            unit = assets[symbol].price * rate[assets[symbol].currency]
            held = where[symbol][account] / unit
            shares = min(math.ceil(part / unit - 1e-9), held)
            if part <= 0 or shares * unit < rules["min_trade"]:
                continue
            worth = shares * unit
            amount -= part
            after[symbol] -= worth
            cash[account] = cash.get(account, 0) + worth * (1 - fee(symbol))
            orders.append({"action": "SELL", "symbol": symbol, "account": account,
                           "shares": round(shares, 4), "about_cad": round(worth, 2),
                           "fee_cad": round(worth * fee(symbol), 2), "why": reasons[symbol],
                           "tax": None if account in SHELTERED
                           else "taxable: a gain or loss may need reporting"})
    drift = np.array([drift_of(n) if assets[n].kind != "cash" else 0.0 for n in names])
    allowed = {c["symbol"].upper() for c in candidates}
    buyable = np.array([n in allowed and n not in sells
                        and (assets[n].kind == "fund" or d > 0)
                        for n, d in zip(names, drift, strict=True)])
    sector_now: dict[str, float] = {}
    for n in names:
        if assets[n].kind == "stock":
            sector_now[assets[n].sector] = sector_now.get(assets[n].sector, 0) + after[n]
    limit = np.array([
        max(0.0, rules["max_fund"] * total - after[n]) if assets[n].kind == "fund"
        else max(0.0, min(rules["max_stock"] * total - after[n],
                          rules["max_sector"] * total - sector_now.get(assets[n].sector, 0)))
        for n in names])
    before = np.array([values[n] for n in names])
    want = split_buys(sum(cash.values()), np.array([after[n] for n in names]), cov, buyable, limit,
                      np.array([fee(n) for n in names]), drift, total, rules["risk_aversion"])
    unspent = 0.0
    for account, money in cash.items():
        share = want / want.sum() if want.sum() else want
        ranked = [i for i in np.argsort(-share, kind="stable") if share[i] > 0]
        # Drop slivers too small to be worth a trade and give their money to the rest.
        while ranked and money * share[ranked[-1]] / share[ranked].sum() < rules["min_trade"]:
            ranked.pop()
        money = min(money, want.sum() * money / sum(cash.values()))
        for i in ranked:
            symbol, amount = names[i], money * share[i] / share[ranked].sum()
            net = amount * (1 - fee(symbol))
            unit = assets[symbol].price * rate[assets[symbol].currency]
            orders.append({"action": "BUY", "symbol": symbol, "account": account,
                           "shares": math.floor(net / unit) if unit else None,
                           "about_cad": round(amount, 2), "fee_cad": round(amount - net, 2),
                           "why": "spreads risk across a broad fund"
                           if assets[symbol].kind == "fund" else "signal passed real-data testing",
                           "tax": None})
            after[symbol] += net
        if not ranked:
            unspent += money
    final = np.array([after[n] for n in names])

    def picture(amounts):
        weights = amounts / total
        stocks = {n: w for n, w in zip(names, weights, strict=True) if assets[n].kind == "stock"}
        top = max(stocks, key=stocks.get) if stocks else None
        groups: dict[str, float] = {}
        for n, w in stocks.items():
            groups[assets[n].sector] = groups.get(assets[n].sector, 0) + w
        big = max(groups, key=groups.get) if groups else None
        return {"yearly_volatility": round(float(np.sqrt(weights @ cov @ weights)), 4),
                "bad_month": round(bad_month(daily, weights), 4),
                "largest_stock": [top, round(float(stocks[top]), 4)] if top else None,
                "largest_sector": [big, round(float(groups[big]), 4)] if big else None}

    fees = sum(o["fee_cad"] for o in orders)
    now, later = picture(before), picture(final)
    still = [n for n in names if assets[n].kind == "stock"
             and after[n] > rules["max_stock"] * total * 1.01]
    still += [s for s, v in
              ((s, sum(after[n] for n in names if assets[n].kind == "stock"
                       and assets[n].sector == s)) for s in sector_now)
              if v > rules["max_sector"] * total * 1.01]
    return {"total_cad": round(total, 2), "orders": orders, "fees_cad": round(fees, 2),
            "left_as_cash_cad": round(unspent, 2), "before": now, "after": later,
            "still_over_limits": still, "used_predictions": bool(np.any(drift != 0)),
            "history_days": len(table)}


def message(plan: dict) -> str:
    if not plan["orders"]:
        lines = ["No trades needed: nothing breaks your rules."]
    else:
        lines = ["Trades to consider, sells first:"]
        for o in plan["orders"]:
            count = f"{o['shares']:g} " if o["shares"] is not None else ""
            lines.append(f"{o['action']} {count}{o['symbol']} in {o['account']}, about "
                         f"${o['about_cad']:,.2f} CAD. Why: {o['why']}."
                         + (f" ({o['tax']})" if o["tax"] else ""))
        lines.append(f"Estimated conversion fees: ${plan['fees_cad']:,.2f} CAD")
    a, b = plan["before"], plan["after"]
    lines.append(f"Yearly volatility: {a['yearly_volatility']:.1%} now, "
                 f"{b['yearly_volatility']:.1%} after")
    lines.append(f"1-in-20 bad month: {a['bad_month']:.1%} now, {b['bad_month']:.1%} after")
    if a["largest_stock"]:
        lines.append(f"Largest stock: {a['largest_stock'][0]} {a['largest_stock'][1]:.0%} now, "
                     f"{b['largest_stock'][0]} {b['largest_stock'][1]:.0%} after")
    if plan["still_over_limits"]:
        lines.append(f"Still over a limit: {', '.join(plan['still_over_limits'])}. Your turnover "
                     "or minimum trade rule stopped a full fix this time.")
    lines.append("Used a tested price prediction." if plan["used_predictions"] else
                 "No price predictions were used, because none has passed testing.")
    return "\n".join([*lines, ("Output of your own rules, not professional advice. "
                      "No order is placed.")])
