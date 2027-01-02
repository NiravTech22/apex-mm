"""Monte Carlo checked against exact answers wherever one exists."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, multivariate_normal, norm
from typer.testing import CliRunner

from apex_mm.cli import app
from apex_mm.kalshi import simulate as mc
from apex_mm.kalshi.states import StateSpace

ROOT = Path(__file__).parents[2]
COIN = StateSpace.build("E", "", ["A"], [("yes", [1]), ("no", [0])])


def bets(count, same, other, chance=0.5, series="S", draws=200_000):
    one = {"ticker": "A", "side": "yes", "contracts": "10", "cost": "5", "limit": "0.5",
           "fair": chance}
    groups = [mc.group_for(COIN, series if isinstance(series, str) else series[i], [one],
                           {"A": 0.5}) for i in range(count)]
    return groups, mc.risk_settings({"risk": {"same_series": same, "other_series": other,
                                              "draws": draws}})


def test_independent_bets_follow_the_binomial():
    groups, risk = bets(10, 0.0, 0.0, 0.6)
    total = mc.draw(groups, risk, "forecast")
    for wins in range(11):
        assert np.mean(total == 10 * wins - 50) == pytest.approx(binom.pmf(wins, 10, 0.6),
                                                                 abs=0.005)


def test_fully_related_bets_all_win_or_all_lose():
    groups, risk = bets(10, 1.0, 1.0)
    assert set(np.unique(mc.draw(groups, risk, "market"))) == {-50.0, 50.0}


@pytest.mark.parametrize(("series", "strength"), [(("S", "S"), 0.8), (("S", "T"), 0.3)])
def test_pair_correlation_matches_the_exact_normal_probability(series, strength):
    groups, risk = bets(2, 0.8, 0.3, series=series)
    both = multivariate_normal([0, 0], [[1, strength], [strength, 1]]).cdf([0, 0])
    assert np.mean(mc.draw(groups, risk, "market") == -10) == pytest.approx(both, abs=0.005)


def test_opposite_bets_in_related_events_are_not_treated_as_a_hedge():
    groups, risk = bets(1, 1.0, 1.0)
    no = {"ticker": "A", "side": "no", "contracts": "10", "cost": "5", "limit": "0.5", "fair": 0.5}
    groups.append(mc.group_for(COIN, "S", [no], {"A": 0.5}))
    assert mc.draw(groups, risk, "market").min() == -10


def test_bets_inside_one_event_settle_consistently():
    space = StateSpace.build("L", "", ["LO", "HI"], [("a", [0, 0]), ("b", [1, 0]), ("c", [1, 1])])
    legs = [{"ticker": "LO", "side": "yes", "contracts": "1", "cost": "0.4", "limit": "0.4",
             "fair": 0.6},
            {"ticker": "HI", "side": "no", "contracts": "1", "cost": "0.5", "limit": "0.5",
             "fair": 0.7}]
    group = mc.group_for(space, "S", legs, {"LO": 0.5, "HI": 0.4})
    assert group["forecast"] == pytest.approx([0.4, 0.3, 0.3], abs=1e-6)
    assert mc.draw([group], mc.RISK, "forecast").min() == pytest.approx(0.1)


def test_risk_limit_shrinks_related_bets_more():
    apart = mc.together(*_args(bets(40, 0.0, 0.0)))
    linked = mc.together(*_args(bets(40, 0.9, 0.9)))
    assert linked["scale"] < apart["scale"] < 1
    assert linked["scale"] == pytest.approx(
        linked["loss_limit"] / -linked["if_market_is_right"]["bad_case"], abs=1e-3)


def _args(pair):
    return pair[0], 500, pair[1]


def test_scaled_sizes_round_down():
    signals = [{"contracts": "10"}]
    mc.resize(signals, 0.59)
    assert signals[0]["contracts_after_risk_limit"] == "5"


@pytest.mark.parametrize("barrier", [120, 85])
def test_touch_matches_the_exact_barrier_formula(barrier):
    vol, years = 0.5, 30 / 365
    sign = 1 if barrier > 100 else -1
    b, drift, sd = sign * math.log(barrier / 100), -sign * vol**2 / 2, vol * math.sqrt(years)
    exact = (norm.cdf((drift * years - b) / sd)
             + math.exp(2 * drift * b / vol**2) * norm.cdf((-b - drift * years) / sd))
    found = mc.touch(100, barrier, vol, 30, tail=None, draws=200_000)
    assert found["probability"] == pytest.approx(exact, abs=2 * found["simulation_error"])
    assert found["probability"] > 1.7 * found["ends_beyond"]
    closes = mc.touch(100, barrier, vol, 30, tail=None, watch="close", draws=200_000)
    assert found["ends_beyond"] <= closes["probability"] < found["probability"]


def test_average_matches_exact_persistent_noise():
    seen, left, phi, sd, level = [31.0, 36.0], 10, 0.7, 6.0, 34.0
    carry = sum(phi**k for k in range(1, left + 1))
    centre = (sum(seen) + left * 33 + carry * (36 - 33)) / 12
    cov = [[sd**2 * (phi**abs(i - j) - phi**(i + j)) for j in range(1, left + 1)]
           for i in range(1, left + 1)]
    exact = norm.sf((level - centre) / (math.sqrt(np.sum(cov)) / 12))
    found = mc.average_above(seen, left, 33, sd, level, persistence=phi, draws=200_000)
    assert found["probability"] == pytest.approx(exact, abs=2 * found["simulation_error"])


def test_shared_mean_error_does_not_average_away():
    tight = mc.average_above([], 30, 33, 6, 36, persistence=0.0)["probability"]
    loose = mc.average_above([], 30, 33, 6, 36, persistence=0.0, mean_error=3)["probability"]
    assert loose > tight + 0.1


def test_finished_period_and_rounding():
    assert mc.average_above([1.25], 0, 0, 0, 1.2, decimals=1)["probability"] == 1
    assert mc.average_above([1.24], 0, 0, 0, 1.2, decimals=1)["probability"] == 0


@pytest.mark.parametrize("bad", [{"same_series": 0.1}, {"max_loss": 0}, {"typo": 1}, {"draws": 5}])
def test_bad_risk_settings_are_refused(bad):
    with pytest.raises(ValueError, match="risk"):
        mc.risk_settings({"risk": bad})


def test_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    views = tmp_path / "f.csv"
    views.write_text("ticker,probability,stderr,as_of,source\n"
                     + "".join(f"{t},0.60,0.03,2026-11-01T14:00:00+00:00,me\n" for t in
                               ("SYNGAP-26-LOW", "SYNPLAYER-26-X", "SYNLADDER-26-T100")),
                     encoding="utf-8")
    run = CliRunner().invoke(app, ["kalshi", "mispricing", "--forecasts", str(views), "--capture",
                                   "tests/fixtures/synthetic/kalshi/captures/1.json"])
    assert run.exit_code == 0, run.output
    shown = json.loads(run.output)
    joint = shown["all_bets_together"]
    assert joint["if_forecasts_are_right"]["average"] > 0 > joint["if_market_is_right"]["average"]
    assert all(int(s["contracts_after_risk_limit"]) <= int(s["contracts"])
               for s in shown["signals"])
    run = CliRunner().invoke(app, ["kalshi", "touch", "--spot", "100", "--barrier", "120",
                                   "--vol", "0.5", "--days", "30"])
    assert 0 < json.loads(run.output)["probability"] < 1
    run = CliRunner().invoke(app, ["kalshi", "average", "--level", "34", "--days-left", "20",
                                   "--mean", "33", "--spread", "6", "--observed", "31,36"])
    assert 0 < json.loads(run.output)["probability"] < 1
