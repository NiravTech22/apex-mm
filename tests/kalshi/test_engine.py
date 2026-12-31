"""Known answers and properties for fees, settlement states and the arbitrage solver."""

import itertools
import json
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from apex_mm.core.registry import reproduce
from apex_mm.kalshi import scan
from apex_mm.kalshi.arbitrage import profits, screen, solve
from apex_mm.kalshi.fair import Forecast, coherent, digital, signal
from apex_mm.kalshi.fees import FeeModel, UnknownFee, fee_model
from apex_mm.kalshi.replay import replay
from apex_mm.kalshi.states import StateSpace, event_spaces, relation_space
from apex_mm.kalshi.types import Book, Event, Level, Market

ROOT = Path(__file__).parents[2]
CAPTURES = ROOT / "tests/fixtures/synthetic/kalshi/captures"
KALSHI = FeeModel("kalshi", D("0.07"))
FREE = FeeModel("free", precision=D("0.000001"))


@pytest.fixture
def config():
    return scan.load_settings(ROOT / "configs/kalshi.yaml")


@pytest.fixture
def captures():
    return [scan.read_capture(CAPTURES / f"{n}.json") for n in (1, 2, 3)]


def event(capture, ticker):
    return Event.from_api(next(e for e in capture["events"] if e["event_ticker"] == ticker))


def book(yes=None, no=None, size=100):
    def side(price):
        return () if price is None else (Level(D(str(price)), D(size)),)

    return Book(side(yes), side(no))


def test_fees_match_published_examples():
    # Kalshi's rounding guide: 1 contract at $0.055 has model fee $0.00363825, debits $0.06.
    assert KALSHI.per_contract(D("0.055")) == D("0.00363825")
    assert KALSHI.cash([(D("0.055"), D(1))]) == D("0.06")
    # 100 contracts at 50 cents cost $50 plus a $1.75 fee.
    assert KALSHI.cash([(D("0.5"), D(100))]) == D("51.75")
    canada = fee_model("canada", {"flat_per_contract": "0.02"}, None, None)
    assert canada.cash([(D("0.5"), D(100))]) == D("52.00")
    with pytest.raises(UnknownFee):
        fee_model("kalshi", {}, "flat", 1)


def test_asks_come_from_the_opposite_bids():
    parsed = Book.from_api({"orderbook_fp": {"yes_dollars": [["0.3000", "5.00"], ["0.4000", "7.00"]],
                                             "no_dollars": [["0.5500", "9.00"]]}})
    assert [(x.price, x.size) for x in parsed.no] == [(D("0.6"), 7), (D("0.7"), 5)]
    assert parsed.yes_bid == D("0.4")
    assert parsed.yes_ask == D("0.45")


def test_bucket_gap_is_kept_until_a_settlement_grid_is_verified(captures):
    gap = event(captures[0], "SYNGAP-26")
    books = {m.ticker: m.top for m in gap.markets}
    (loose,), (tight,) = event_spaces(gap), event_spaces(gap, {"SYNGAP": 1})
    assert (0, 0, 0) in loose.payoff
    assert solve(loose, books, KALSHI, capital=D(500)) is None
    assert all(sum(row) == 1 for row in tight.payoff)
    found = solve(tight, books, KALSHI, capital=D(500))
    assert {x.side for x in found.legs} == {"yes"}


def test_different_subjects_or_dates_never_share_a_ladder(captures):
    assert len(event_spaces(event(captures[0], "SYNPLAYER-26"))) == 2
    raw = next(e for e in captures[0]["events"] if e["event_ticker"] == "SYNLADDER-26")
    assert len(event_spaces(Event.from_api(raw))) == 1
    later = json.loads(json.dumps(raw))
    later["markets"][1]["close_time"] = "2027-01-31T00:00:00Z"
    assert len(event_spaces(Event.from_api(later))) == 2


def test_exchange_flag_beats_contradictory_strikes(captures):
    raw = json.loads(json.dumps(next(e for e in captures[0]["events"]
                                     if e["event_ticker"] == "SYNLADDER-26")))
    raw["collateral_return_type"] = "MECNET"
    (space,) = event_spaces(Event.from_api(raw))
    assert space.basis == "mutually exclusive event"


@pytest.mark.parametrize("change", [{"market_type": "scalar"}, {"status": "closed"},
                                    {"settlement_bounds_type": "floor"}])
def test_contracts_with_other_payoffs_are_ignored(captures, change):
    raw = json.loads(json.dumps(captures[0]["events"][0]))
    raw["markets"] = [{**m, **change} for m in raw["markets"]]
    assert event_spaces(Event.from_api(raw)) == []


def test_relations_define_their_own_states():
    space = relation_space("r", ["A", "B"], [{"implies": ["A", "B"]}])
    assert set(space.payoff) == {(0, 0), (0, 1), (1, 1)}
    found = solve(space, {"A": book(no=0.4), "B": book(yes=0.5)}, KALSHI, capital=D(500))
    assert {(x.ticker, x.side) for x in found.legs} == {("A", "no"), ("B", "yes")}
    for bad in ([{"implies": ["A"]}], [{"implies": ["A", "Z"]}], [{"nonsense": ["A", "B"]}], []):
        with pytest.raises(ValueError, match="relation r"):
            relation_space("r", ["A", "B"], bad)


def test_capital_and_displayed_size_limit_the_basket():
    space = StateSpace.build("x", "", ["A"], [("yes", [1]), ("no", [0])])
    books = {"A": Book((Level(D("0.4"), D(10)), Level(D("0.45"), D(10))), (Level(D("0.5"), D(15)),))}
    full = solve(space, books, FREE, capital=D(500))
    assert full.worst_profit == D("1.25")  # 10 pairs at 0.90, then 5 at 0.95
    assert solve(space, books, FREE, capital=D(5)).worst_profit == D("0.5")
    # The dearer pairs earn 5.3%, so a 6% hurdle keeps only the cheap ones.
    assert solve(space, books, FREE, capital=D(500), hurdle=0.06).worst_profit == D(1)


payoffs = st.integers(1, 4).flatmap(lambda n: st.lists(
    st.tuples(*[st.integers(0, 1)] * n), min_size=1, max_size=5, unique=True))


@given(payoffs, st.data())
def test_prices_from_a_real_distribution_never_show_arbitrage(rows, data):
    weights = data.draw(st.lists(st.integers(1, 20), min_size=len(rows), max_size=len(rows)))
    names = [f"M{i}" for i in range(len(rows[0]))]
    space = StateSpace.build("x", "", names, [(str(r), r) for r in rows])
    books = {}
    for i, name in enumerate(names):
        fair = D(sum(w * r[i] for w, r in zip(weights, rows, strict=True))) / sum(weights)
        up = lambda p: min(D("0.9999"), max(D("0.0001"), p.quantize(D("0.0001")) + D("0.0001")))
        edge = data.draw(st.integers(0, 5)) * D("0.01")
        books[name] = book(min(D("0.9999"), up(fair) + edge) if fair < D("0.9998") else None,
                           min(D("0.9999"), up(1 - fair) + edge) if fair > D("0.0002") else None)
    assert solve(space, books, FREE, capital=D(500)) is None


@given(payoffs, st.data())
def test_solver_matches_brute_force(rows, data):
    names = [f"M{i}" for i in range(min(2, len(rows[0])))]
    rows = [r[:2] for r in rows]
    space = StateSpace.build("x", "", names, [(str(r), r) for r in rows])
    cents = st.integers(5, 95).map(lambda c: D(c) / 100)
    books = {n: Book((Level(data.draw(cents), D(2)),), (Level(data.draw(cents), D(2)),))
             for n in names}
    best = D(0)
    for quantity in itertools.product(range(3), repeat=2 * len(names)):
        cost, paid = D(0), [D(0)] * len(space.payoff)
        for k, n in enumerate(names):
            yes, no = quantity[2 * k], quantity[2 * k + 1]
            cost += yes * books[n].yes[0].price + no * books[n].no[0].price
            paid = [x + (yes if r[k] else no) for x, r in zip(paid, space.payoff, strict=True)]
        best = max(best, min(paid) - cost)
    found = solve(space, books, FREE, capital=D(500))
    assert (found.worst_profit if found else D(0)) == best
    if found:
        assert screen(space, books, FREE)
        assert min(profits(space, found.legs)) == found.worst_profit


def test_known_answers_on_synthetic_markets(config, captures):
    found = {(x["venue"], x["group"]): x for x in scan.detect(captures[0], config)}
    assert set(found) == {("kalshi", "SYNLADDER-26"), ("canada", "SYNLADDER-26"),
                          ("kalshi", "SYNDUTCH-26")}
    # Canada: 60 pairs pay $1 each, cost 0.40 + 0.53 + 0.04 in fees.
    assert found["canada", "SYNLADDER-26"]["guaranteed_profit"] == "1.80"


def test_canadian_listing_rules(config, captures):
    raw = json.loads(json.dumps(captures[0]))
    for item in raw["events"]:
        for m in item["markets"]:
            m["open_time"] = "2026-12-20T00:00:00Z"
    assert {x["venue"] for x in scan.detect(raw, config)} == {"kalshi"}
    raw = json.loads(json.dumps(captures[0]))
    raw["series"] = {k: {**v, "category": "Sports"} for k, v in raw["series"].items()}
    assert {x["venue"] for x in scan.detect(raw, config)} == {"kalshi"}


def test_books_from_different_moments_are_rejected(config, captures):
    raw = json.loads(json.dumps(captures[0]))
    raw["books"]["SYNLADDER-26-T110"]["at"] = "2026-11-01T15:01:00+00:00"
    assert {x["group"] for x in scan.detect(raw, config)} == {"SYNDUTCH-26"}


def test_scan_confirms_records_and_reproduces(tmp_path, config, captures):
    db = tmp_path / "apex.sqlite"
    assert scan.run_scan(db, config, captures=captures[:1])["confirmed"] == []
    run = scan.run_scan(db, config, captures=[captures[0], captures[2]])
    assert {x["group"] for x in run["confirmed"]} == {"SYNDUTCH-26"}
    assert {x["group"] for x in run["unconfirmed"]} == {"SYNLADDER-26"}
    assert reproduce(db, run["run_id"])["identical"]
    for path in (tmp_path / "kalshi/snapshots").glob("*.json"):
        path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        reproduce(db, run["run_id"])


def test_replay_charges_for_missing_legs(config, captures):
    report = replay(captures, config, latency=15)
    ladder = next(t for t in report["trades"]
                  if (t["venue"], t["group"]) == ("canada", "SYNLADDER-26"))
    # Only the 60 YES contracts at 0.40 + 0.02 filled, so all $25.20 is at risk.
    assert not ladder["all_legs_filled"]
    assert ladder["worst_case"] == "-25.20"
    results = {"SYNLADDER-26-T100": "yes", "SYNLADDER-26-T110": "yes"}
    report = replay(captures, config, latency=15, results=results)
    ladder = next(t for t in report["trades"]
                  if (t["venue"], t["group"]) == ("canada", "SYNLADDER-26"))
    assert ladder["realised"] == "34.80"
    assert replay(captures, config, latency=600)["no_later_capture"] == 3


def test_coherent_prices_are_possible_and_leave_good_prices_alone(captures):
    ladder = event(captures[0], "SYNLADDER-26")
    fit = coherent(event_spaces(ladder)[0], {m.ticker: m.top for m in ladder.markets})
    low, high = fit["SYNLADDER-26-T100"], fit["SYNLADDER-26-T110"]
    assert low["coherent"] >= high["coherent"]
    assert low["gap"] > 0 > high["gap"]
    gap = event(captures[0], "SYNGAP-26")
    fit = coherent(event_spaces(gap)[0], {m.ticker: m.top for m in gap.markets})
    assert max(abs(x["gap"]) for x in fit.values()) < 1e-3


def test_digital_model_matches_simulation(captures):
    base = event(captures[0], "SYNLADDER-26").markets[1]
    draws = 100 * np.exp(-0.02 + 0.2 * np.random.default_rng(1).standard_normal(400_000))
    assert digital(base, 100, 0.2, 1.0) == pytest.approx((draws > 110).mean(), abs=0.004)


def test_signal_requires_edge_after_fees_and_doubt():
    now = datetime(2026, 11, 1, tzinfo=UTC)
    options = {"bankroll": D(1000), "z": 1.64, "kelly": 0.25, "max_fraction": 0.05, "min_edge": D("0.01")}
    quote = book(yes=0.40, no=0.62, size=1000)
    sure = signal(Forecast("A", 0.55, 0.02, now, "me"), quote, KALSHI, **options)
    assert sure["side"] == "yes"
    assert D(sure["cost"]) <= 50
    assert signal(Forecast("A", 0.55, 0.10, now, "me"), quote, KALSHI, **options) is None
    assert signal(Forecast("A", 0.41, 0.001, now, "me"), quote, KALSHI, **options) is None
    other = signal(Forecast("A", 0.20, 0.02, now, "me"), quote, KALSHI, **options)
    assert other["side"] == "no"


def test_alerts_respect_cooldown_and_retry_failures(tmp_path, config, captures):
    from datetime import timedelta

    from apex_mm.alerts.channels import ChannelError

    class Channel:
        sent, broken = 0, True

        def send(self, subject, text):
            if self.broken:
                raise ChannelError("down")
            assert "No order is placed" in text
            self.sent += 1

    items, channel, now = scan.detect(captures[0], config)[:1], Channel(), datetime.now(UTC)
    db = tmp_path / "a.sqlite"
    assert "failed" in scan.send_alerts(db, items, {"x": channel}, 6, now)[0]["status"]
    channel.broken = False
    for hours, expected in ((0, 1), (1, 1), (7, 2)):
        scan.send_alerts(db, items, {"x": channel}, 6, now + timedelta(hours=hours))
        assert channel.sent == expected


def test_market_quotes_become_a_top_of_book():
    raw = json.loads((CAPTURES / "1.json").read_text(encoding="utf-8"))["events"][0]["markets"][0]
    top = Market.from_api(raw).top
    assert (top.yes_bid, top.yes_ask) == (D("0.38"), D("0.40"))
    empty = Market.from_api({**raw, "yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000"}).top
    assert empty == Book()
