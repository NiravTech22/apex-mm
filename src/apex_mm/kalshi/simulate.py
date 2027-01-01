"""Monte Carlo for the questions that have no simple formula.

- `together`: what happens to all your bets at once, when outcomes are related;
- `touch`: whether a price reaches a level at any time before the deadline;
- `average_above`: whether a period average ends above a level, given the days so far.

Every answer carries its simulation error. That error says nothing about whether the
inputs are right: more draws only make a wrong model more precise.
"""

import math
from decimal import Decimal

import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm

from apex_mm.kalshi.arbitrage import leg_payoff
from apex_mm.kalshi.states import StateSpace

RISK = {"draws": 50_000, "seed": 11, "confidence": 0.99, "max_loss": 0.10,
        "same_series": 0.8, "other_series": 0.3}


def risk_settings(config: dict) -> dict:
    given = config.get("risk") or {}
    unknown = set(given) - set(RISK)
    if unknown:
        raise ValueError(f"unknown risk settings: {sorted(unknown)}")
    risk = {**RISK, **given}
    if not 0 <= risk["other_series"] <= risk["same_series"] <= 1:
        raise ValueError("risk needs 0 <= other_series <= same_series <= 1")
    if not 0 < risk["max_loss"] <= 1 or not 0.5 <= risk["confidence"] < 1:
        raise ValueError("risk needs max_loss in (0, 1] and confidence in [0.5, 1)")
    if not 1000 <= risk["draws"] <= 1_000_000:
        raise ValueError("risk.draws must be between 1,000 and 1,000,000")
    return risk


def state_probabilities(space: StateSpace, chances: dict[str, float]) -> np.ndarray:
    """State probabilities that best reproduce the given chance of YES for each contract."""
    known = [i for i, t in enumerate(space.markets) if t in chances]
    payoff = np.array(space.payoff, dtype=float)[:, known].T
    target = [chances[space.markets[i]] for i in known]
    weights, _ = nnls(np.vstack([payoff, np.full(payoff.shape[1], 1e3)]), [*target, 1e3])
    return weights / weights.sum()


def state_profits(space: StateSpace, signals: list[dict]) -> np.ndarray:
    """Dollars won or lost by these bets in each settlement state."""
    out = np.zeros(len(space.payoff))
    for s in signals:
        paid = [leg_payoff(space, i, s["ticker"], s["side"]) for i in range(len(out))]
        out += float(s["contracts"]) * np.array(paid) - float(s["cost"])
    return out


def draw(groups: list[dict], risk: dict, which: str) -> np.ndarray:
    """Total profit in each simulated future.

    Outcomes of one event come from its settlement states, so they fit together exactly.
    Events are linked by shared normal factors. States are ordered by our own profit, which
    makes related bets win and lose together: the cautious reading of "related".
    """
    rng, n = np.random.default_rng(risk["seed"]), int(risk["draws"])
    same, other = risk["same_series"], risk["other_series"]
    everyone = rng.standard_normal(n)
    shared = {name: rng.standard_normal(n) for name in sorted({g["series"] for g in groups})}
    total = np.zeros(n)
    for group in groups:
        latent = (math.sqrt(other) * everyone + math.sqrt(same - other) * shared[group["series"]]
                  + math.sqrt(1 - same) * rng.standard_normal(n))
        order = np.argsort(group["profit"], kind="stable")
        edges = np.cumsum(group[which][order])
        pick = np.searchsorted(edges, norm.cdf(latent) * edges[-1], side="left")
        total += group["profit"][order][np.minimum(pick, len(order) - 1)]
    return total


def describe(total: np.ndarray, confidence: float) -> dict:
    cut = float(np.quantile(total, 1 - confidence))
    return {"average": round(float(total.mean()), 2),
            "average_error": round(1.96 * float(total.std()) / math.sqrt(len(total)), 2),
            "chance_of_losing_money": round(float((total < 0).mean()), 4),
            "bad_case": round(cut, 2),
            "average_beyond_bad_case": round(float(total[total <= cut].mean()), 2)}


def together(groups: list[dict], bankroll: float, risk: dict) -> dict:
    """Simulate all bets jointly and shrink them until a bad case costs at most the limit.

    The limit is checked as if the *market's* prices were right and our forecasts wrong,
    because that is the case in which overbetting hurts.
    """
    ours, market = (draw(groups, risk, k) for k in ("forecast", "market"))
    loss = -float(np.quantile(market, 1 - risk["confidence"]))
    limit = risk["max_loss"] * bankroll
    return {"confidence": risk["confidence"], "loss_limit": round(limit, 2),
            "if_forecasts_are_right": describe(ours, risk["confidence"]),
            "if_market_is_right": describe(market, risk["confidence"]),
            "most_you_could_lose": round(-sum(float(g["profit"].min()) for g in groups), 2),
            "scale": round(min(1.0, limit / loss), 4) if loss > 0 else 1.0}


def group_for(space: StateSpace, series: str, signals: list[dict],
              mids: dict[str, float]) -> dict:
    """One event's entry for `together`. Contracts without a mid use the price we would pay."""
    def yes(side, price):
        return price if side == "yes" else 1 - price

    market = mids | {s["ticker"]: yes(s["side"], float(s["limit"])) for s in signals
                     if s["ticker"] not in mids}
    ours = market | {s["ticker"]: yes(s["side"], s["fair"]) for s in signals}
    return {"series": series, "profit": state_profits(space, signals),
            "forecast": state_probabilities(space, ours),
            "market": state_probabilities(space, market)}


def resize(signals: list[dict], scale: float) -> None:
    for s in signals:
        s["contracts_after_risk_limit"] = str(int(Decimal(s["contracts"]) * Decimal(str(scale))))


def _answer(hits: np.ndarray, **extra) -> dict:
    chance, n = float(hits.mean()), len(hits)
    return {"probability": round(chance, 4),
            "simulation_error": round(1.96 * math.sqrt(max(chance * (1 - chance), 1 / n) / n), 4),
            "draws": n, **extra}


def touch(spot: float, barrier: float, vol: float, days: float, *, tail: float | None = 4.0,
          watch: str = "always", draws: int = 50_000, seed: int = 11) -> dict:
    """Chance that price reaches `barrier` within `days`, against ending beyond it.

    Daily log returns have annual volatility `vol` and no expected gain. `tail` is the
    Student-t degrees of freedom (None for a bell curve). With watch="always", a Brownian
    bridge adds the chance of touching between daily closes; "close" counts closes only.
    """
    if min(spot, barrier, vol, days) <= 0 or spot == barrier:
        raise ValueError("needs positive spot, barrier, vol and days, and barrier unlike spot")
    if tail is not None and tail <= 2:
        raise ValueError("tail must be above 2")
    if watch not in ("always", "close"):
        raise ValueError("watch must be always or close")
    steps = max(1, math.ceil(days))
    size = vol * math.sqrt(days / steps / 365)
    sign = 1 if barrier > spot else -1
    goal = sign * math.log(barrier / spot)
    rng = np.random.default_rng(seed)
    place, missed = np.zeros(draws), np.ones(draws)
    for _ in range(steps):
        shock = (rng.standard_normal(draws) if tail is None
                 else rng.standard_t(tail, draws) * math.sqrt((tail - 2) / tail))
        after = place + sign * (-size**2 / 2) + size * shock
        crossed = after >= goal
        if watch == "always":
            gap = np.maximum(goal - place, 0) * np.maximum(goal - after, 0)
            missed *= np.where(crossed, 0.0, 1 - np.exp(-2 * gap / size**2))
        else:
            missed *= ~crossed
        place = after
    hits = 1 - missed
    error = 1.96 * max(float(hits.std()), 1 / math.sqrt(draws)) / math.sqrt(draws)
    return {"probability": round(float(hits.mean()), 4), "simulation_error": round(error, 4),
            "draws": draws, "ends_beyond": round(float((place >= goal).mean()), 4)}


def average_above(observed: list[float], days_left: int, mean: float, spread: float,
                  level: float, *, persistence: float = 0.7, mean_error: float = 0.0,
                  decimals: int | None = None, draws: int = 50_000, seed: int = 11) -> dict:
    """Chance that the average of observed and remaining days ends above `level`.

    Remaining days vary around `mean` with standard deviation `spread`. `persistence` is how
    much of today's departure from normal carries to tomorrow. `mean_error` is the standard
    error of `mean` itself, shared by every remaining day, so it does not average away.
    """
    if days_left < 0 or not observed and not days_left:
        raise ValueError("needs observed days, remaining days, or both")
    if spread < 0 or mean_error < 0 or not 0 <= persistence < 1:
        raise ValueError("spread and mean_error must be >= 0 and persistence in [0, 1)")
    rng = np.random.default_rng(seed)
    centre = mean + mean_error * rng.standard_normal(draws)
    departure = (observed[-1] - centre if observed else spread * rng.standard_normal(draws))
    total = np.full(draws, float(sum(observed)))
    fresh = spread * math.sqrt(1 - persistence**2)
    for _ in range(days_left):
        departure = persistence * departure + fresh * rng.standard_normal(draws)
        total += centre + departure
    average = total / (len(observed) + days_left)
    if decimals is not None:
        # Reports round halves up; numpy would round them to even.
        average = np.floor(average * 10**decimals + 0.5 + 1e-9) / 10**decimals
    low, high = np.quantile(average, [0.1, 0.9])
    return _answer(average > level + 1e-9, expected_average=round(float(average.mean()), 3),
                   range_80=[round(float(low), 3), round(float(high), 3)])
