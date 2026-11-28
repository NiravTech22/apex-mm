"""SYNTHETIC transaction-level insider worlds with planted, feature-dependent effects.

Not market data. Prices follow the M6 synthetic construction (market + sector +
idiosyncratic open-to-open log returns, each mean -sigma^2/2, beta one, the
benchmark is the market). On top of that, each issuer has a roster of insiders
with a latent `skill` in {0, 1} and a `routine` type, and the world contains:

* lone purchases: each insider buys at random times (routine insiders in the
  same calendar month every year). A non-routine insider's lone purchase adds
  a log drift `lone_skill_effect * skill` over `effect_days` opens after the
  first open following SEC acceptance; routine purchases carry nothing;
* cluster events: 3-6 insiders of one issuer buy within 15 trading days; the
  event is the acceptance of the completing (last) member. Its planted log
  drift over `effect_days` is

      effect + skill_effect * mean(member skill x not routine) + distance_effect * depth

  where depth = 1 - close / max(close over the prior 252 days), computed only
  from closes strictly before the acceptance day.

Hence insider track record (past lone-purchase outcomes) is informative only
when `lone_skill_effect` and `skill_effect` are non-zero, and price context only
when `distance_effect` is. With every effect zero the expected abnormal return
of any window is zero. Drifts are added in chronological order and only to
opens after an event's entry, so features dated before an event never see its
own effect.
"""

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from decimal import Decimal

import numpy as np

from apex_mm.data.reference import SecurityMaster
from apex_mm.signals.form4_parser import EASTERN
from apex_mm.signals.synthetic_world import BENCHMARK, FrameBars, _frame, _weekdays

OTHER_ROLES = ("director", "director", "director", "officer", "ten_percent_owner", "president")


@dataclass
class InsiderWorld:
    bars: FrameBars
    master: SecurityMaster
    events: list[dict]
    purchases: list[dict]
    insiders: dict[str, dict]
    activity: dict[str, list[str]]
    calendar: list[date]
    benchmark: str = BENCHMARK
    params: dict = field(default_factory=dict)
    planted: dict[str, float] = field(default_factory=dict)  # event_id -> planted log drift


def _stamp(day: date, minutes: int) -> str:
    local = datetime.combine(day, time(minutes // 60, minutes % 60), EASTERN)
    return local.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_insider_world(seed: int, *, tickers: int = 240, days: int = 2520, events: int = 800,
                       start: date = date(2012, 1, 2), effect: float = 0.0,
                       skill_effect: float = 0.0, distance_effect: float = 0.0,
                       lone_skill_effect: float = 0.0, effect_days: int = 21, sectors: int = 8,
                       sigma_market: float = 0.01, sigma_sector: float = 0.006,
                       sigma_idio: float = 0.02, cooldown: int = 140, min_insiders: int = 4,
                       max_insiders: int = 9, skilled_share: float = 0.3,
                       routine_share: float = 0.25, lone_rate: float = 6.0,
                       mid_share: float = 0.6) -> InsiderWorld:
    rng = np.random.default_rng(seed)
    calendar = _weekdays(start, days)
    n_steps = days - 1

    def shocks(sigma, shape):
        return rng.normal(-sigma**2 / 2, sigma, size=shape)

    market = shocks(sigma_market, n_steps)
    sector_moves = shocks(sigma_sector, (sectors, n_steps))
    names = [f"SYN{i:03d}" for i in range(tickers)]
    sector_of = rng.integers(0, sectors, size=tickers)
    steps = market[None, :] + sector_moves[sector_of] + shocks(sigma_idio, (tickers, n_steps))
    mid = rng.random(tickers) < mid_share
    log_cap = np.where(mid, rng.uniform(math.log(2.2e9), math.log(9e9), tickers),
                       np.where(rng.random(tickers) < 0.5,
                                rng.uniform(math.log(4e8), math.log(1.8e9), tickers),
                                rng.uniform(math.log(1.2e10), math.log(4e10), tickers)))
    base_price = np.exp(rng.uniform(math.log(10), math.log(120), tickers))

    # Rosters: the first two insiders are the CEO and CFO.
    insiders: dict[str, dict] = {}
    roster: dict[int, list[str]] = {}
    for j in range(tickers):
        count = int(rng.integers(min_insiders, max_insiders + 1))
        for k in range(count):
            owner = f"SYNI{j:03d}{k:02d}"
            role = "ceo" if k == 0 else "cfo" if k == 1 else str(rng.choice(OTHER_ROLES))
            insiders[owner] = {"ticker": names[j], "role": role,
                               "skill": float(rng.random() < skilled_share),
                               "routine": bool(rng.random() < routine_share),
                               "month": int(rng.integers(1, 13)),
                               "holdings": float(np.exp(rng.normal(math.log(2e5), 0.8)))}
            roster.setdefault(j, []).append(owner)

    # Cluster event days, spaced per ticker; lone purchases avoid +-40 days around them so
    # cluster membership is exactly what was generated.
    taken: dict[int, list[int]] = {}
    chosen: list[tuple[int, int]] = []
    attempts = 0
    while len(chosen) < events and attempts < events * 50:
        attempts += 1
        j = int(rng.integers(0, tickers))
        day = int(rng.integers(270, days - 140))
        if any(abs(day - other) < cooldown for other in taken.get(j, [])):
            continue
        taken.setdefault(j, []).append(day)
        chosen.append((j, day))

    actions: list[tuple[int, int, str, str, object]] = []  # (day, order, kind, owner, extra)
    for number, (j, day) in enumerate(chosen):
        owners = roster[j]
        size = int(min(len(owners), rng.integers(3, 7)))
        members = sorted(rng.choice(owners, size=size, replace=False).tolist())
        offsets = sorted(rng.integers(1, 16, size=size - 1).tolist(), reverse=True) + [0]
        for owner, offset in zip(members, offsets, strict=True):
            actions.append((day - offset, 0, "member", owner, number))
    for owner, info in insiders.items():
        j = int(owner[4:7])
        if info["routine"]:
            days_ = [i for i, d in enumerate(calendar) if d.month == info["month"] and d.day <= 7
                     and d.weekday() == 2 and rng.random() < 0.8]
        else:
            days_ = sorted(rng.integers(0, days - 1, size=rng.poisson(lone_rate)).tolist())
        for day in days_:
            if not any(abs(day - other) <= 40 for other in taken.get(j, [])):
                actions.append((int(day), 1, "lone", owner, None))
    actions.sort(key=lambda a: (a[0], a[1], a[3]))
    expected = {number: 0 for number in range(len(chosen))}
    for action in actions:
        if action[2] == "member":
            expected[action[4]] += 1
    index_of = {name: j for j, name in enumerate(names)}

    purchases, members_of, planted = [], {}, {}
    event_rows = {}
    sequence = 0
    for day, _, kind, owner, number in actions:
        info = insiders[owner]
        j = index_of[info["ticker"]]
        log_open = float(np.sum(steps[j, :day]))
        price = round(float(base_price[j] * math.exp(log_open)), 4)
        fraction = float(np.clip(np.exp(rng.normal(math.log(0.12), 0.7)), 0.01, 3.0))
        shares = max(100.0, round(info["holdings"] * fraction, 0))
        minutes = int(rng.integers(6 * 60, 21 * 60))
        accepted = _stamp(calendar[day], minutes)
        lag = int(rng.integers(0, 3))
        purchase = {"id": f"syn-{seed}-p{sequence:06d}", "issuer_cik": f"{9800000000 + j:010d}",
                    "ticker": info["ticker"], "owner_id": owner, "roles": [info["role"]],
                    "accepted_at": accepted, "trade_date": calendar[max(0, day - lag)].isoformat(),
                    "shares": shares, "price": price, "value": round(shares * price, 2),
                    "prior_holdings": info["holdings"], "code": "P",
                    "status": "routine" if info["routine"] else "opportunistic",
                    "synthetic": True}
        sequence += 1
        info["holdings"] += shares
        purchases.append(purchase)
        entry = day if minutes < 9 * 60 + 30 else day + 1
        if kind == "lone":
            if lone_skill_effect and not info["routine"] and entry < n_steps:
                steps[j, entry:min(entry + effect_days, n_steps)] += (
                    lone_skill_effect * info["skill"] / effect_days)
            continue
        members_of.setdefault(number, []).append(purchase)
        if len(members_of[number]) < expected[number]:
            continue
        # Completing member: the event. Depth uses closes strictly before the acceptance day
        # (synthetic close of day t is the open of day t + 1).
        closes = base_price[j] * np.exp(np.concatenate([[0.0], np.cumsum(steps[j, :day])]))
        window = closes[max(1, day - 251):day + 1] if day > 0 else closes[:1]
        depth = float(1 - window[-1] / window.max())
        group = members_of[number]
        skill = float(np.mean([insiders[p["owner_id"]]["skill"]
                               * (not insiders[p["owner_id"]]["routine"]) for p in group]))
        drift = effect + skill_effect * skill + distance_effect * depth
        if drift and entry < n_steps:
            steps[j, entry:min(entry + effect_days, n_steps)] += drift / effect_days
        event_id = f"synthetic-insider-{seed}-{number:05d}"
        planted[event_id] = drift
        opportunistic = [p for p in group if p["status"] == "opportunistic"]
        event_rows[number] = {
            "event_id": event_id, "ticker": info["ticker"], "issuer_cik": purchase["issuer_cik"],
            "accepted_at": accepted, "trade_date": max(p["trade_date"] for p in group),
            "insiders": len(group),
            "total_value": str(sum((Decimal(str(p["value"])) for p in group), Decimal(0))),
            "ceo_cfo": any(insiders[p["owner_id"]]["role"] in ("ceo", "cfo") for p in group),
            "opportunistic_only": len(opportunistic) >= 3
            and sum(p["value"] for p in opportunistic) >= 250000,
            "score": None, "members": [p["id"] for p in group], "synthetic": True,
        }

    frames = {BENCHMARK: _frame(BENCHMARK, calendar, np.concatenate([[0], np.cumsum(market)]),
                                100.0, 1e7)}
    master = SecurityMaster()
    for j, name in enumerate(names):
        log_open = np.concatenate([[0], np.cumsum(steps[j])])
        frames[name] = _frame(name, calendar, log_open, float(base_price[j]), 1e6)
        master.static[name] = {"sector": f"S{int(sector_of[j])}", "exchange": "SYNX"}
        master.add_shares(name, calendar[0], float(math.exp(log_cap[j]) / base_price[j]))
    activity: dict[str, list[str]] = {}
    for p in purchases:
        activity.setdefault(p["ticker"], []).append(p["accepted_at"])
    rows = sorted(event_rows.values(), key=lambda e: (e["accepted_at"], e["event_id"]))
    params = {"seed": seed, "tickers": tickers, "days": days, "events": events,
              "start": start.isoformat(), "effect": effect, "skill_effect": skill_effect,
              "distance_effect": distance_effect, "lone_skill_effect": lone_skill_effect,
              "effect_days": effect_days, "sectors": sectors, "sigma_market": sigma_market,
              "sigma_sector": sigma_sector, "sigma_idio": sigma_idio, "cooldown": cooldown,
              "min_insiders": min_insiders, "max_insiders": max_insiders,
              "skilled_share": skilled_share, "routine_share": routine_share,
              "lone_rate": lone_rate, "mid_share": mid_share}
    return InsiderWorld(FrameBars(frames), master, rows, purchases, insiders, activity, calendar,
                        BENCHMARK, params, planted)
