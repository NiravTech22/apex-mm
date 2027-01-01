"""Portfolio plans: rules hold, accounts stay separate, money adds up, predictions are gated."""

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apex_mm.core.config import load_config
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.portfolio import plan as planner

NOW = datetime(2026, 12, 31, 12, tzinfo=UTC)
CONFIG = load_config(Path(__file__).parents[1] / "configs/plan.yaml")
RULES, FUNDS = planner.rules_from(CONFIG), CONFIG["candidates"]


@pytest.fixture(scope="module")
def bars(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bars")
    rng = np.random.default_rng(5)
    days = pd.bdate_range(end=date(2026, 12, 30), periods=800).date
    market = rng.standard_normal(800)
    shape = {"EWC": .010, "VTI": .010, "IEFA": .009, "IEMG": .012, "CHIP": .03, "SOFT": .02,
             "BANK": .015, "FOOD": .01}
    for name, vol in shape.items():
        moves = vol * (0.7 * market + 0.71 * rng.standard_normal(800))
        close = 100 * np.exp(np.cumsum(moves))
        CSVBarStore(folder).write(name, pd.DataFrame({
            "date": days, "symbol": name, "volume": 1e6,
            **dict.fromkeys(("open", "close", "adj_open", "adj_close"), close)}))
    return folder


def row(symbol, value, account="TFSA", sector="Tech", currency="USD", kind="stock", proxy=""):
    return {"symbol": symbol, "shares": value / 10, "price": 10.0, "currency": currency,
            "account": account, "kind": kind, "sector": sector, "proxy": proxy}


def plan(rows, bars, rules=None, **options):
    return planner.make_plan(rows, options.pop("funds", FUNDS), {**RULES, **(rules or {})}, bars,
                             NOW, usdcad=options.pop("usdcad", 1.0), **options)


def fund(value, account="TFSA"):
    return row("VUN", value, account, "", "CAD", "fund", "VTI")


def test_oversized_stock_is_trimmed_to_the_rule_and_spread_out(bars):
    result = plan([row("CHIP", 3000), fund(7000)], bars)
    sell = result["orders"][0]
    assert (sell["action"], sell["symbol"], sell["shares"]) == ("SELL", "CHIP", 200)
    assert sell["fee_cad"] == 30.0  # 1.5% of $2,000
    buys = [o for o in result["orders"] if o["action"] == "BUY"]
    assert sum(o["about_cad"] for o in buys) == pytest.approx(1970, abs=0.05)
    assert {o["symbol"] for o in buys} <= {"XIC", "XEF", "XEC"}  # VUN is over its own limit
    assert result["after"]["yearly_volatility"] < result["before"]["yearly_volatility"]
    assert result["after"]["bad_month"] > result["before"]["bad_month"]
    assert "No order is placed" in planner.message(result)


def test_nothing_to_do_means_no_trades(bars):
    result = plan([row("CHIP", 900), row("FOOD", 900, sector="Staples"),
                   fund(4100), row("XIC", 4100, kind="fund", sector="", currency="CAD",
                                   proxy="EWC")], bars)
    assert result["orders"] == []
    assert "No trades needed" in planner.message(result)


def test_sector_rule_trims_members_in_proportion(bars):
    rows = [row("CHIP", 1000), row("SOFT", 1000), row("BANK", 1000, sector="Tech"),
            row("FOOD", 1000, sector="Tech"), fund(6000)]
    sells = {o["symbol"]: o["about_cad"] for o in plan(rows, bars)["orders"]
             if o["action"] == "SELL"}
    assert sells == dict.fromkeys(("CHIP", "SOFT", "BANK", "FOOD"), 250.0)


def test_sheltered_account_is_sold_first_and_cash_stays_in_its_account(bars):
    rows = [row("CHIP", 1500, "TFSA"), row("CHIP", 1500, "PERSONAL"), fund(7000)]
    orders = plan(rows, bars, {"fx_fee": 0.0})["orders"]
    sold = {o["account"]: o["about_cad"] for o in orders if o["action"] == "SELL"}
    assert sold == {"TFSA": 1500.0, "PERSONAL": 500.0}
    for account, money in sold.items():
        assert sum(o["about_cad"] for o in orders if o["action"] == "BUY"
                   and o["account"] == account) == pytest.approx(money, abs=0.05)
    assert [bool(o["tax"]) for o in orders if o["action"] == "SELL"] == [False, True]


def test_turnover_rule_leaves_the_rest_and_says_so(bars):
    result = plan([row("CHIP", 9000), fund(1000)], bars, {"max_turnover": 0.2})
    assert result["orders"][0]["about_cad"] == 2000
    assert result["still_over_limits"] == ["CHIP", "Tech"]


def test_single_stocks_need_a_tested_signal(bars):
    funds = [*FUNDS, {"symbol": "FOOD", "kind": "stock", "sector": "Staples", "currency": "USD"}]
    rows = [row("CHIP", 3000), fund(7000)]
    without = plan(rows, bars, funds=funds)
    assert "FOOD" not in {o["symbol"] for o in without["orders"]}
    assert without["used_predictions"] is False
    tested = plan(rows, bars, funds=funds, drift_of=lambda s: 0.5 if s == "FOOD" else 0.0)
    bought = next(o for o in tested["orders"] if o["symbol"] == "FOOD")
    assert bought["about_cad"] <= 1000 * 1.02
    assert tested["used_predictions"] is True


def test_split_matches_a_grid_search():
    cov = np.array([[.04, .01, .0], [.01, .09, .02], [.0, .02, .0625]])
    values, total = np.array([0.0, 0.0, 5000.0]), 10_000
    limit, fee = np.array([5000.0, 5000.0, 0.0]), np.array([.015, 0, 0])
    found = planner.split_buys(5000, values, cov, np.array([True, True, False]), limit, fee,
                               np.zeros(3), total, 4.0)

    def score(a):
        w = np.array([a, 0.5 - a, 0.5])
        return 2 * w @ cov @ w + fee[0] * a

    grid = np.linspace(0, 0.5, 5001)
    assert found[0] / total == pytest.approx(grid[np.argmin([score(a) for a in grid])], abs=2e-4)
    assert found.sum() == pytest.approx(5000)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None,
          max_examples=40)
@given(st.lists(st.integers(100, 9000), min_size=4, max_size=4), st.integers(0, 3000))
def test_money_adds_up_and_rules_hold(bars, amounts, extra):
    names = ("CHIP", "SOFT", "BANK", "FOOD")
    rows = [row(n, a, sector=n) for n, a in zip(names, amounts, strict=True)]
    result = plan(rows, bars, {"max_turnover": 1.0, "min_trade": 0.0}, new_money=extra,
                  new_money_account="TFSA")
    sold = sum(o["about_cad"] - o["fee_cad"] for o in result["orders"] if o["action"] == "SELL")
    bought = sum(o["about_cad"] for o in result["orders"] if o["action"] == "BUY")
    assert bought + result["left_as_cash_cad"] == pytest.approx(sold + extra, abs=0.1)
    assert result["still_over_limits"] == []


def test_bad_inputs_are_explained(bars, tmp_path):
    with pytest.raises(ValueError, match="proxy column"):
        plan([row("NOPE", 3000), fund(7000)], bars)
    path = tmp_path / "h.csv"
    path.write_text("symbol,shares,price,currency,account\nCHIP,5,10,USD,TFSA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs a sector"):
        planner.read_holdings(path)
    with pytest.raises(ValueError, match="unknown rules"):
        planner.rules_from({"rules": {"max_stonk": 1}})
