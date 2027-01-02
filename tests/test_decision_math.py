"""D2: independently computed known answers (spec section 5) and property tests."""

import math
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apex_mm.decision import drift, kalman, sizing, touch
from apex_mm.simulator import hawkes

H = 20 / 252


def test_kalman_gain_and_convergence():
    assert kalman.steady_state_gain(1, 4) == pytest.approx(0.390388, abs=1e-6)
    y = np.cumsum(np.random.default_rng(0).normal(size=200))
    out = kalman.kalman(y, np.ones(200), 1.0, 4.0)
    assert out.var[-1] / 4.0 == pytest.approx(0.390388, abs=1e-6)  # posterior variance = K*R


def test_kalman_matches_the_joint_gaussian_with_irregular_steps():
    rng = np.random.default_rng(3)
    dt = rng.uniform(0.1, 3, 12)
    y = rng.normal(size=12)
    out = kalman.kalman(y, dt, 0.7, 0.4, mu=0.2)
    t = np.cumsum(dt) - dt[0]
    # Diffuse start: y - y[0] given x0 has mean mu*t and covariance below.
    s = 0.49 * np.minimum.outer(t[1:], t[1:]) + 0.4 * np.eye(11) + 0.4
    e = y[1:] - y[0] - 0.2 * t[1:]
    expected = -0.5 * (11 * math.log(2 * math.pi) + np.linalg.slogdet(s)[1]
                       + e @ np.linalg.solve(s, e))
    assert out.log_likelihood == pytest.approx(expected, abs=1e-9)
    cross = 0.49 * t[1:] + 0.4  # cov(x_last - y0, y_i - y0)
    assert out.mean[-1] == pytest.approx(y[0] + 0.2 * t[-1] + cross @ np.linalg.solve(s, e))


def test_kalman_recovers_parameters_and_whitens():
    rng = np.random.default_rng(5)
    dt = rng.uniform(0.5, 1.5, 3000)
    x = np.cumsum(rng.normal(size=3000) * 0.02 * np.sqrt(dt))
    result = kalman.fit(x + rng.normal(size=3000) * 0.03, dt)
    assert result["sigma"] == pytest.approx(0.02, rel=0.12)
    assert result["R"] == pytest.approx(0.0009, rel=0.12)
    assert result["ljung_box"]["p_value"] > 0.01


def test_microprice_leans_to_the_thin_side():
    assert kalman.microprice(99, 101, 1, 1) == 100
    assert kalman.microprice(99, 101, 3, 1) == 100.5


@pytest.mark.parametrize("mu, expected", [(0.0, 0.81918), (0.20, 0.78192)])
def test_touch_probability_known_answers(mu, expected):
    assert touch.touch_probability(100, 98, mu, 0.30, H) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("sharpe, vol, expected",
                         [(0, 0.4, 0.0643), (1, 0.4, 0.1651), (1, 0.8, 0.5004)])
def test_goal_probabilities_and_monte_carlo(sharpe, vol, expected):
    exact = touch.reach_probability(1000, 1500, sharpe * vol, vol, 4 / 12)
    assert exact == pytest.approx(expected, abs=5e-5)
    estimate, se = touch.bridge_reach_monte_carlo(1000, 1500, sharpe * vol, vol, 4 / 12, 84,
                                                  60000, 1)
    assert abs(estimate - exact) < 3 * se


@given(st.floats(80, 99.9), st.floats(0.05, 1.5), st.floats(0.001, 2))
def test_zero_drift_fill_is_worth_exactly_its_price(limit, sigma, horizon):
    assert touch.value_after_touch(100, limit, 0.0, sigma, horizon) == limit
    # The closed form agrees with the exact answer as the drift vanishes.
    near = touch.value_after_touch(100, limit, 1e-7, sigma, horizon)
    if touch.touch_probability(100, limit, 0.0, sigma, horizon) > 1e-6:
        assert near == pytest.approx(limit, rel=1e-5)


@given(st.floats(70, 99.9), st.floats(-1, 1), st.floats(0.05, 1.5), st.floats(0.001, 2))
def test_touch_probability_is_monotone_and_symmetric(limit, mu, sigma, horizon):
    p = touch.touch_probability(100, limit, mu, sigma, horizon)
    assert 0 <= p <= 1
    assert p <= touch.touch_probability(100, limit, mu, sigma, horizon * 1.5) + 1e-9
    assert p >= touch.touch_probability(100, limit * 0.97, mu, sigma, horizon) - 1e-9
    # Reflecting log price maps a buy barrier to a sell barrier with the opposite log drift.
    mirrored = touch.touch_probability(100, 100 * 100 / limit, sigma**2 - mu, sigma, horizon,
                                       "sell")
    assert p == pytest.approx(mirrored, abs=1e-9)


def test_value_after_touch_matches_simulation():
    rng = np.random.default_rng(8)
    n, steps, sigma, mu = 40000, 400, 0.3, 0.5
    dt = H / steps
    z = rng.standard_normal((n, steps)) * sigma * math.sqrt(dt) + (mu - sigma**2 / 2) * dt
    path = np.cumsum(z, axis=1)
    # Shift the barrier for discrete monitoring (Broadie-Glasserman-Kou).
    barrier = math.log(0.98) + 0.5826 * sigma * math.sqrt(dt)
    final = 100 * np.exp(path[path.min(axis=1) <= barrier, -1])
    se = final.std() / math.sqrt(len(final))
    assert abs(final.mean() - touch.value_after_touch(100, 98, mu, sigma, H)) < 4 * se


@given(st.floats(-0.5, 0.5), st.floats(0.001, 1), st.floats(0, 1))
def test_shrinkage_contracts(mu_hat, se, tau):
    mean, var = drift.shrink(mu_hat, se, tau)
    assert abs(mean) <= abs(mu_hat) and 0 <= var <= min(se**2, tau**2) + 1e-15


def test_shrinkage_values_tau_fit_and_validation_gate():
    assert drift.shrink(0.02, 0.01, 0.01) == pytest.approx((0.01, 0.00005))
    rng = np.random.default_rng(2)
    se = np.full(4000, 0.02)
    truth = rng.normal(0, 0.03, 4000)
    assert drift.fit_tau(truth + rng.normal(0, 0.02, 4000), se) == pytest.approx(0.03, rel=0.06)
    assert drift.fit_tau(np.array([0.001, -0.002, 0.0015]), np.full(3, 0.05)) == 0
    strong = drift.Signal("x", 0.5, 0.01)
    assert drift.combine([strong], 1.0) == (0.0, 0.0)
    with pytest.raises(ValueError, match="holdout"):
        drift.Signal("x", 0.5, 0.01, status="validated")
    good = drift.Signal("x", 0.05, 0.01, "validated", "run")
    assert drift.combine([good, strong], 0.01)[0] == pytest.approx(0.025)


def buy(**changes):
    base = {"mu_post": 0.08, "sigma": 0.4, "price": Decimal(50), "equity": Decimal(10000),
            "cash": Decimal(10000), "invested": Decimal(0), "held": Decimal(0),
            "gross_edge_bps": 400.0, "cost_bps": lambda n: 20.0, "drawdown": 0.0}
    return sizing.size_buy(**{**base, **changes})


def test_sizing_names_the_binding_limit():
    assert sizing.kelly(0.08, 0.4) == pytest.approx(0.125)
    assert (buy().binding, buy().shares) == ("position cap", Decimal(20))
    assert buy(mu_post=0.032).binding == "quarter Kelly"
    assert buy(cash=Decimal(300)).binding == "available cash"
    assert buy(invested=Decimal(9700)).binding == "total equity cap"
    for change, reason in [({"mu_post": 0.0}, "no positive drift"),
                           ({"drawdown": 0.15}, "drawdown stop"),
                           ({"sigma": 0.7}, "volatility limit"),
                           ({"cost_bps": lambda n: 150.0}, "minimum trade size"),
                           ({"price": Decimal(5000)}, "less than one")]:
        size = buy(**change)
        assert size.shares == 0 and reason in size.binding
    with pytest.raises(ValueError):
        sizing.SizeLimits(kelly_fraction=0.5)
    with pytest.raises(ValueError):
        sizing.SizeLimits(max_equity=1.5)


@given(st.floats(0, 5), st.floats(0.05, 0.6), st.integers(0, 9000), st.integers(0, 9000))
def test_size_never_exceeds_any_cap(mu, sigma, cash, held):
    size = buy(mu_post=mu, sigma=sigma, cash=Decimal(cash), held=Decimal(held),
               invested=Decimal(held))
    assert 0 <= size.notional <= min(Decimal(cash), max(Decimal(0), Decimal(1000) - held))


def test_drawdown_stop_latches():
    state = sizing.drawdown_state([100, 120, 100, 119])
    assert state["stopped"] and state["current"] == pytest.approx(1 / 120)
    assert not sizing.drawdown_state([100, 90, 101])["stopped"]


def test_hawkes_simulation_fit_and_goodness():
    truth = hawkes.Hawkes(0.5, 1.2, 2.0)
    times = hawkes.simulate(truth, 6000, np.random.default_rng(4))
    assert len(times) / 6000 == pytest.approx(truth.mean_rate, rel=0.08)
    model = hawkes.fit(times, 6000)
    assert model.alpha / model.beta == pytest.approx(0.6, abs=0.06)
    assert hawkes.ks_exponential(hawkes.rescaled(truth, times))["p_value"] > 0.01
    choice = hawkes.choose_flow(times, 6000)
    assert choice["chosen"] == "hawkes" and choice["ks_poisson_test"]["p_value"] < 1e-6
    with pytest.raises(ValueError):
        hawkes.Hawkes(1, 2, 2)


def test_hawkes_likelihood_matches_direct_sum_and_reduces_to_poisson():
    times = np.array([0.5, 1.0, 1.1, 3.0, 4.2])
    p = hawkes.Hawkes(0.4, 0.5, 1.5)
    rates = [0.4 + sum(0.5 * math.exp(-1.5 * (t - s)) for s in times if s < t) for t in times]
    area = 0.4 * 5 + sum(0.5 / 1.5 * (1 - math.exp(-1.5 * (5 - s))) for s in times)
    full = hawkes.log_likelihood(p, times, 5)
    assert full == pytest.approx(sum(map(math.log, rates)) - area)
    split = hawkes.log_likelihood(p, times[times < 2], 2) + hawkes.log_likelihood(p, times, 5, 2)
    assert split == pytest.approx(full)
    flat = hawkes.Hawkes(0.7, 0.0, 1.0)
    assert hawkes.log_likelihood(flat, times, 5) == pytest.approx(
        hawkes.poisson_log_likelihood(0.7, 5, 5))


@settings(max_examples=20)
@given(st.integers(0, 1000))
def test_poisson_flow_is_not_mistaken_for_clustering(seed):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, 1000, 600))
    gain = hawkes.choose_flow(times, 1000)["test_log_likelihood_gain_per_event"]
    assert gain < 0.03
