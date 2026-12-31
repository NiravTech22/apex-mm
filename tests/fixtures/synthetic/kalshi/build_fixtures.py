"""Write three made-up captures. Run from the repository root."""

import json
from pathlib import Path

HERE = Path(__file__).parent
OPEN, CLOSE = "2026-10-01T00:00:00Z", "2026-12-31T00:00:00Z"


def market(ticker, label, bid, ask, size, rules, **extra):
    return {"ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "status": "active",
            "market_type": "binary", "yes_sub_title": label, "rules_primary": rules,
            "open_time": OPEN, "close_time": CLOSE, "expected_expiration_time": CLOSE,
            "settlement_bounds_type": "default", "result": "", "can_close_early": False,
            "yes_bid_dollars": bid, "yes_ask_dollars": ask, "yes_bid_size_fp": size,
            "yes_ask_size_fp": size, **extra}


def above(ticker, level, bid, ask, size="100.00", who="the Synthetic Index", **extra):
    return market(ticker, f"Above {level}", bid, ask, size,
                  f"If {who} closes above {level}, this resolves to Yes.",
                  strike_type="greater", floor_strike=level, **extra)


def build(ladder_bid, ladder_size):
    def event(ticker, title, collateral, markets):
        return {"event_ticker": ticker, "series_ticker": ticker.split("-")[0], "title": title,
                "collateral_return_type": collateral, "markets": markets}

    return [
        # Arbitrage everywhere: "above 110" is bid higher than "above 100" is offered.
        event("SYNLADDER-26", "Synthetic index level", "DIRECNET", [
            above("SYNLADDER-26-T100", 100, "0.3800", "0.4000"),
            above("SYNLADDER-26-T110", 110, ladder_bid, "0.4900", ladder_size)]),
        # Arbitrage at Kalshi fees only: YES bids add to 1.06, too thin for 2c per contract.
        event("SYNDUTCH-26", "Synthetic three-way outcome", "MECNET", [
            market(f"SYNDUTCH-26-{x}", x, bid, ask, "50.00", f"If {x} wins.",
                   strike_type="custom")
            for x, bid, ask in (("A", "0.5000", "0.5200"), ("B", "0.3600", "0.3800"),
                                ("C", "0.2000", "0.2200"))]),
        # Trap: YES asks add to 0.90, but a settlement of 71.5 pays none of them.
        event("SYNGAP-26", "Synthetic buckets with a gap", "MECNET", [
            market("SYNGAP-26-LOW", "Below 70", "0.2800", "0.3000", "80.00", "Below 70.",
                   strike_type="less", cap_strike=70),
            market("SYNGAP-26-MID", "70 to 71", "0.2800", "0.3000", "80.00", "70 to 71.",
                   strike_type="between", floor_strike=70, cap_strike=71),
            market("SYNGAP-26-HIGH", "72 or more", "0.2800", "0.3000", "80.00", "72 or more.",
                   strike_type="greater_or_equal", floor_strike=72)]),
        # Trap: looks like a broken ladder, but each contract is about a different player.
        event("SYNPLAYER-26", "Synthetic player totals", "", [
            above("SYNPLAYER-26-X", 5, "0.2000", "0.2200", who="Player X"),
            above("SYNPLAYER-26-Y", 10, "0.6000", "0.6200", who="Player Y")]),
        # Trap: a real 2c pricing violation that fees more than consume.
        event("SYNTHIN-26", "Synthetic thin violation", "DIRECNET", [
            above("SYNTHIN-26-T1", 1, "0.4800", "0.5000"),
            above("SYNTHIN-26-T2", 2, "0.5200", "0.5400")]),
    ]


def capture(taken_at, ladder_bid, ladder_size):
    events = build(ladder_bid, ladder_size)
    books = {}
    for m in (m for e in events for m in e["markets"]):
        no_bid = f"{1 - float(m['yes_ask_dollars']):.4f}"
        books[m["ticker"]] = {"at": taken_at, "orderbook_fp": {
            "yes_dollars": [[m["yes_bid_dollars"], m["yes_bid_size_fp"]]],
            "no_dollars": [[no_bid, m["yes_ask_size_fp"]]]}}
    series = {e["series_ticker"]: {"ticker": e["series_ticker"], "category": "Financials",
                                   "fee_type": "quadratic", "fee_multiplier": 1}
              for e in events}
    return {"version": 1, "taken_at": taken_at, "series": series, "events": events,
            "books": books, "relation_markets": []}


if __name__ == "__main__":
    folder = HERE / "captures"
    folder.mkdir(exist_ok=True)
    # The mispriced bid shrinks in the second capture and disappears in the third.
    for number, args in enumerate([("2026-11-01T15:00:00+00:00", "0.4700", "60.00"),
                                   ("2026-11-01T15:00:10+00:00", "0.4700", "40.00"),
                                   ("2026-11-01T15:00:20+00:00", "0.3700", "40.00")], 1):
        (folder / f"{number}.json").write_text(
            json.dumps(capture(*args), indent=1, sort_keys=True) + "\n", encoding="utf-8")
