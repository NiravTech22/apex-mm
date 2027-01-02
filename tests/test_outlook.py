"""Price outlook: calibration, no look-ahead, scoring by hand, and no unearned direction."""

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex_mm.core.config import load_config
from apex_mm.data.providers.bars import CSVBarStore
from apex_mm.decision import outlook as model

CONFIG = load_config(Path(__file__).parents[1] / "configs/decision.yaml")


def prices(seed, days, drift=0.0):
    """Fat-tailed returns whose volatility swings between calm and wild spells."""
    rng = np.random.default_rng(seed)
    vol = 0.012 * np.exp(0.6 * np.sin(np.arange(days) / 90 + rng.uniform(0, 6)))
    return 50 * np.exp(np.cumsum(drift + vol * rng.standard_t(5, days) / np.sqrt(5 / 3)))


def write(folder, symbol, closes, end=date(2026, 12, 30)):
    days = pd.bdate_range(end=end, periods=len(closes)).date
    frame = pd.DataFrame({"date": days, "symbol": symbol, "volume": 1e6,
                          **dict.fromkeys(("open", "close", "adj_open", "adj_close"), closes)})
    CSVBarStore(folder).write(symbol, frame)
    return days


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_ranges_hold_out_of_sample(horizon):
    inside80, inside50 = [], []
    for seed in range(60):
        closes = prices(seed, 1300)
        for cut in range(1000, 1300 - horizon, 40):
            q, _ = model.forecast(closes[:cut], horizon)
            moved = np.log(closes[cut - 1 + horizon] / closes[cut - 1])
            inside80.append(q[0] <= moved <= q[4])
            inside50.append(q[1] <= moved <= q[3])
    assert np.mean(inside80) == pytest.approx(0.80, abs=0.05)
    assert np.mean(inside50) == pytest.approx(0.50, abs=0.06)


def test_past_growth_is_not_sold_as_a_prediction():
    q, _ = model.forecast(prices(1, 1000, drift=0.002), 21)
    assert q[2] == pytest.approx(0, abs=1e-12)


def test_future_prices_change_nothing(tmp_path):
    closes = prices(2, 600)
    days = write(tmp_path / "a", "MID", closes)
    changed = closes.copy()
    changed[500:] *= 3
    write(tmp_path / "b", "MID", changed)
    noon = datetime(days[499].year, days[499].month, days[499].day, 23, tzinfo=UTC)
    one, two = (model.outlook(["MID"], tmp_path / x, noon, CONFIG, tmp_path / "none.sqlite")
                for x in "ab")
    assert one == two
    assert one["forecasts"][0]["last_date"] == days[499].isoformat()


def test_unvalidated_signals_give_no_direction(tmp_path):
    write(tmp_path, "MID", prices(3, 600))
    write(tmp_path, "OLD", prices(3, 600), end=date(2026, 11, 30))
    write(tmp_path, "NEW", prices(3, 100))
    result = model.outlook(["MID", "OLD", "NEW", "GONE"], tmp_path,
                           datetime(2026, 12, 31, 12, tzinfo=UTC), CONFIG, tmp_path / "none.sqlite")
    assert {r["symbol"] for r in result["forecasts"]} == {"MID"}
    assert all(r["drift"] == 0 for r in result["forecasts"])
    assert set(result["skipped"]) == {"OLD", "NEW", "GONE"}
    text = model.message(result)
    assert "no direction" in text
    assert "No order is placed" in text


def test_scoring_matches_hand_counts_and_forecasts_cannot_be_rewritten(tmp_path):
    days = write(tmp_path, "MID", np.array([100.0] * 10 + [110.0]))
    row = {"symbol": "MID", "last_date": days[9].isoformat(), "horizon": 1, "close": 100.0,
           "volatility": 0.01, "drift": 0.02, "q10": 0.95, "q25": 0.98, "q50": 1.0, "q75": 1.02,
           "q90": 1.12}
    db = tmp_path / "o.sqlite"
    pending = {**row, "last_date": days[10].isoformat()}
    assert model.save(db, {"as_of": "x", "forecasts": [row, pending]}) == 2
    assert model.save(db, {"as_of": "y", "forecasts": [{**row, "q90": 1.0}]}) == 0
    report = model.score(db, tmp_path)
    assert (report["saved"], report["finished"]) == (2, 1)
    assert report["horizons"]["1"] == {"forecasts": 1, "days": 1, "inside_80": 1.0,
                                       "inside_50": 0.0, "direction_calls": 1,
                                       "direction_right": 1.0}


def test_watchlist_formats(tmp_path):
    plain = tmp_path / "w.txt"
    plain.write_text("# mine\nabc\nBRK.B  # note\nABC\n", encoding="utf-8")
    assert model.read_watchlist(plain) == ["ABC", "BRK.B"]
    fund = tmp_path / "f.csv"
    fund.write_text('Fund,"x"\n\nTicker,Name,Sector,Asset Class\n"AAA","A Co","Tech","Equity"\n'
                    '"USD","Cash","Cash","Cash"\n', encoding="utf-8")
    assert model.read_watchlist(fund) == ["AAA"]
    fund.write_text("<html>blocked</html>", encoding="utf-8")
    with pytest.raises(ValueError, match="not a ticker list"):
        model.read_watchlist(fund)


def test_volatility_reacts_to_a_shock():
    closes = prices(4, 600)
    calm = model.forecast(closes, 1)[1]
    shocked = model.forecast(np.append(closes, closes[-1] * 0.8), 1)[1]
    assert shocked > 2 * calm
