"""`apex-mm decide`: gather point-in-time inputs, evaluate, size, record and write a ticket.

Everything here can contain account values, so the default registry and tickets live
under `private/`, which is never committed.
"""

import hashlib
import json
import math
import uuid
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from apex_mm.core import registry
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision import drift as drift_model
from apex_mm.decision import sizing
from apex_mm.decision.costs import cost_model, total
from apex_mm.decision.engine import YEAR, Market, Policy, evaluate
from apex_mm.decision.evidence import signal_evidence
from apex_mm.decision.ticket import NOTE, render
from apex_mm.signals.form4_parser import EASTERN

DEFAULT_DB = Path("private/decisions.sqlite")
TRIAL_NOTIONAL = 1000.0  # used to express per-order fees in bps when no account is given


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def utc_time(text: str) -> datetime:
    moment = datetime.fromisoformat(str(text))
    if moment.tzinfo is None:
        raise ValueError(f"timestamp needs a UTC offset: {text}")
    return moment.astimezone(UTC)


def close_time(day: date) -> datetime:
    return datetime.combine(day, time(16, 0), EASTERN).astimezone(UTC)


def volatility(bars_dir: Path, symbol: str, as_of: datetime, window: int, minimum: int) -> dict:
    """Annualized close-to-close volatility from bars that had closed before `as_of`."""
    frame = CSVBarStore(bars_dir).bars(symbol)
    if frame is None:
        return {"sigma": None, "reason": f"no daily bars for {symbol} in {Path(bars_dir).as_posix()}"}
    known = frame[[close_time(d) < as_of for d in frame.index]]
    returns = np.diff(np.log(known["adj_close"].to_numpy(float)))[-window:]
    if len(returns) < minimum:
        return {"sigma": None, "reason": f"only {len(returns)} daily returns known at the as-of time"}
    last = known.index[-1]
    if (as_of.astimezone(EASTERN).date() - last).days > 7:
        return {"sigma": None, "reason": f"latest known daily bar is stale ({last})"}
    sigma = float(returns.std(ddof=1) * math.sqrt(YEAR))
    if not sigma > 0:
        return {"sigma": None, "reason": "price history has no variation"}
    return {"sigma": sigma, "returns": len(returns), "last_bar": last.isoformat()}


def quote_problem(quote: dict | None, as_of: datetime, max_age: float) -> str | None:
    if quote is None:
        return "no quote supplied"
    age = (as_of - utc_time(quote["quoted_at"])).total_seconds()
    if age <= 0:
        return "quote rejected: it is not from before the decision time"
    if age > max_age:
        return f"quote rejected as stale: {age:.0f} s old, limit {max_age:g} s"
    bid, ask = float(quote["bid"]), float(quote["ask"])
    if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask):
        return "quote rejected: bid and ask are invalid"
    return None


def _round_to_tick(price: float, tick: float, action: str) -> float:
    steps = price / tick
    whole = math.floor(steps + 1e-9) if action == "LIMIT_BUY" else math.ceil(steps - 1e-9)
    return round(whole * tick, 10)


def _expiry(as_of: datetime, days: int) -> str:
    day = as_of.astimezone(EASTERN).date()
    while days:
        day += timedelta(days=1)
        days -= day.weekday() < 5
    return close_time(day).isoformat()


def compute(inputs: dict) -> dict:
    """The ticket as a pure function of recorded inputs (this is what `reproduce` re-runs)."""
    config, quote, vol = inputs["config"], inputs["quote"], inputs["volatility"]
    as_of = utc_time(inputs["as_of"])
    evidence, account = inputs["evidence"], inputs["account"]
    problem = quote_problem(quote, as_of, float(config["max_quote_age_seconds"]))
    if problem is None and vol["sigma"] is None:
        problem = f"volatility unknown: {vol['reason']}"
    age = (as_of - utc_time(quote["quoted_at"])).total_seconds() if quote else None
    currency = quote.get("currency", "USD") if quote else "USD"
    ticket = {
        "action": "WAIT", "symbol": inputs["symbol"], "as_of": inputs["as_of"],
        "reason": problem or "", "synthetic": bool(inputs.get("synthetic")),
        "price": {"bid": float(quote["bid"]) if quote else None,
                  "ask": float(quote["ask"]) if quote else None, "limit": None,
                  "quoted_at": quote["quoted_at"] if quote else None,
                  "quote_age_seconds": age, "expiry": None},
        "size": {"shares": "0", "notional": "0", "currency": currency, "binding": "no trade"},
        "expected": {"option": None, "edge_bps": None, "edge_dollars": None, "se_bps": None,
                     "p_positive": None, "drift_bps": None, "price_sd_bps": None,
                     "horizon_days": config["horizon_days"]},
        "options": [], "costs": {}, "costs_total_bps": None,
        "fill": {"probability": None, "value_given_fill": None},
        "evidence": [{k: e[k] for k in ("signal", "status", "holdout_run_id", "n")}
                     for e in evidence],
        "would_change": "a fresh quote and enough price history" if problem else "",
        "note": NOTE}
    if problem:
        return ticket
    market = Market(float(quote["bid"]), float(quote["ask"]), vol["sigma"])
    signals = [drift_model.Signal(e["signal"], e["mu_hat"], e["se"], e["status"],
                                  e["holdout_run_id"], e["n"])
               for e in evidence if e.get("active", True)]
    tau = max([e["tau"] for e in evidence if e["status"] == "validated"], default=0.0)
    mean, var = drift_model.combine(signals, tau)
    model = cost_model(config["schedule"], config["slippage"])
    tick = float(config["tick_size"])
    policy = Policy(config["horizon_days"], config["min_edge_bps"], config["z"],
                    config["limit"]["expiry_days"], config["limit"]["through_ticks"] * tick,
                    config["limit"]["max_sd"], config["limit"]["candidates"],
                    config["limit"]["value_if_unfilled_bps"])
    held = Decimal(str(account["held_shares"])) if account else Decimal(0)
    trial = TRIAL_NOTIONAL
    fx = Decimal(str(account["fx_to_base"])) if account else Decimal(1)
    if account:
        cap = Decimal(str(config["sizing"]["max_position"])) * Decimal(str(account["equity"])) / fx
        trial = max(1.0, float(cap))
    result = evaluate(market, mean, var, model, policy, trial / market.mid, float(held))
    chosen = result["chosen"]
    shown = chosen or max(result["options"], key=lambda o: o.edge_bps)
    action, reason, binding = result["action"], "", "no trade"
    shares = notional = Decimal(0)
    if chosen and action in ("SELL_NOW", "LIMIT_SELL"):
        shares, binding = held, "shares held"
        notional = held * Decimal(str(chosen.price))
    elif chosen:
        if account is None:
            binding = "account not supplied (size not computed)"
        else:
            price = Decimal(str(round(chosen.price, 6)))
            stop = sizing.drawdown_state([*account["history"], account["equity"]],
                                         config["sizing"]["max_drawdown"])
            limits = sizing.SizeLimits(**{k: v for k, v in config["sizing"].items()
                                          if k != "share_step"},
                                       share_step=Decimal(str(config["sizing"]["share_step"])))
            size = sizing.size_buy(
                mu_post=mean * YEAR / config["horizon_days"], sigma=market.sigma,
                price=price * fx, equity=Decimal(str(account["equity"])),
                cash=Decimal(str(account["cash"])), invested=Decimal(str(account["invested"])),
                held=held * price * fx,
                gross_edge_bps=1e4 * (result["expected_price"] / market.ask - 1),
                cost_bps=lambda n: total(model.round_trip(market.mid, float(n / fx) / market.mid,
                                                          market.half_spread_bps)),
                drawdown=1.0 if stop["stopped"] else stop["current"], limits=limits)
            shares, notional, binding = size.shares, size.notional / fx, size.binding
            if shares == 0:
                action, reason = "WAIT", f"edge found but size is zero: {binding}"
    live = [e["signal"] for e in evidence if e["status"] == "validated" and e.get("active", True)]
    if action == "WAIT" and not reason:
        reason = ("no validated signal, so expected drift is zero and every trade loses its costs"
                  if not live else f"no option clears {policy.min_edge_bps:g} bps + "
                                   f"{policy.z:g} standard errors after costs")
    elif not reason:
        reason = f"edge clears costs and the uncertainty margin ({', '.join(live)})"
    limit_price = (_round_to_tick(shown.price, tick, shown.action)
                   if shown.action.startswith("LIMIT") else None)
    flip = result["flip"]
    if action == "WAIT" and chosen:
        change = f"the limit that set the size to zero: {binding}"
    elif action == "WAIT":
        change = (f"a validated signal with drift above {flip['needed_drift_bps']:.0f} bps over "
                  f"{policy.horizon_days:g} days")
        change += (f"; or an ask at or below {flip['ask_if_fair_value_unchanged']:.2f} while fair "
                   "value stays unchanged (a falling price normally means fair value fell too)")
    else:
        change = f"edge at or below {shown.required(policy):.0f} bps, or a stale quote"
    ticket.update(action=action, reason=reason, would_change=change, costs=shown.costs,
                  costs_total_bps=total(shown.costs))
    ticket["price"].update(limit=limit_price if action != "WAIT" else None,
                           expiry=_expiry(as_of, int(policy.expiry_days))
                           if action.startswith("LIMIT") else None)
    ticket["size"].update(shares=str(shares.normalize() if shares else 0),
                          notional=str(notional.quantize(Decimal("0.01"))), binding=binding)
    ticket["expected"].update(
        option=shown.action, edge_bps=shown.edge_bps, se_bps=shown.se_bps,
        edge_dollars=float(notional) * shown.edge_bps / 1e4, p_positive=shown.probability_positive,
        drift_bps=1e4 * mean, price_sd_bps=result["price_sd_bps"])
    ticket["fill"].update(probability=shown.fill_probability,
                          value_given_fill=shown.value_given_fill)
    ticket["options"] = [{"action": o.action, "price": o.price, "edge_bps": o.edge_bps,
                          "se_bps": o.se_bps, "p_positive": o.probability_positive,
                          "p_fill": o.fill_probability} for o in result["options"]]
    ticket["flip"] = flip
    return ticket


def load_account(path: Path | None, symbol: str) -> dict | None:
    """private/account.yaml: equity, cash, invested, fx_to_base, history, positions."""
    if path is None:
        return None
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = {"equity", "cash"} - set(raw)
    if missing:
        raise ValueError(f"account file is missing {sorted(missing)}")
    equity, cash = Decimal(str(raw["equity"])), Decimal(str(raw["cash"]))
    held = Decimal(str((raw.get("positions") or {}).get(symbol, 0)))
    if equity <= 0 or cash < 0 or cash > equity or held < 0:
        raise ValueError("account must be long-only and unlevered: 0 <= cash <= equity")
    return {"equity": str(equity), "cash": str(cash), "invested": str(equity - cash),
            "fx_to_base": str(raw.get("fx_to_base", 1)), "held_shares": str(held),
            "history": [str(x) for x in raw.get("history", [])]}


def gather(symbol: str, as_of: datetime, config: dict, quote: dict | None, bars_dir: Path,
           account_path: Path | None, evidence_db: Path | None, synthetic: bool = False) -> dict:
    symbol = symbol.upper()
    names = config["signals"]
    evidence = [signal_evidence(evidence_db, name) for name in names]
    if any(e["status"] == "validated" for e in evidence):
        from apex_mm.decision.signals import mark_active

        evidence = mark_active(evidence, symbol, as_of, bars_dir, evidence_db)
    window = config["volatility"]
    return {"symbol": symbol, "as_of": as_of.isoformat(), "config": config, "quote": quote,
            "volatility": volatility(bars_dir, symbol, as_of, window["window_days"],
                                     window["min_days"]),
            "account": load_account(account_path, symbol), "evidence": evidence,
            "synthetic": synthetic}


def decide(db: Path, inputs: dict, output_dir: Path | None = None) -> dict:
    db = Path(db)
    run_id = uuid.uuid4().hex
    folder = Path(output_dir) if output_dir else db.parent / "tickets"
    stem = f"{inputs['symbol']}-{run_id[:12]}"
    paths = [folder / f"{stem}.json", folder / f"{stem}.txt"]
    digest = hashlib.sha256(_canonical(inputs).encode()).hexdigest()
    registry.start_run(db, "decision.ticket", {"inputs": inputs},
                       {"inputs": {"sha256": digest}}, paths, run_id)
    try:
        ticket = compute(inputs)
        folder.mkdir(parents=True, exist_ok=True)
        document = {"run_id": run_id, **ticket}
        paths[0].write_text(json.dumps(document, indent=2), encoding="utf-8")
        text = ("SYNTHETIC INPUTS - NOT A REAL QUOTE\n" if ticket["synthetic"] else "") + render(
            ticket)
        paths[1].write_text(text, encoding="utf-8")
        registry.finish_run(db, run_id, {
            "ticket_sha256": hashlib.sha256(_canonical(ticket).encode()).hexdigest(),
            "action": ticket["action"], "symbol": ticket["symbol"]})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "ticket": ticket, "text": text,
            "artifacts": [p.as_posix() for p in paths]}


@registry.reproducer("decision.ticket")
def _reproduce_ticket(db: Path, run: dict) -> dict:
    ticket = compute(run["config"]["inputs"])
    if hashlib.sha256(_canonical(ticket).encode()).hexdigest() != run["metrics"]["ticket_sha256"]:
        raise ValueError("reproduced ticket differs from the saved run")
    return {"metrics": run["metrics"]}


def record_goal(db: Path, arguments: dict) -> dict:
    from apex_mm.decision.goal import simulate_goal

    run_id = registry.start_run(db, "decision.goal", arguments, {})
    try:
        result = simulate_goal(**arguments)
        registry.finish_run(db, run_id, result)
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, **result}


@registry.reproducer("decision.goal")
def _reproduce_goal(db: Path, run: dict) -> dict:
    from apex_mm.decision.goal import simulate_goal

    if _canonical(simulate_goal(**run["config"])) != _canonical(run["metrics"]):
        raise ValueError("reproduced goal odds differ from the saved run")
    return {"metrics": {"probability_reach_target": run["metrics"]["probability_reach_target"]}}
