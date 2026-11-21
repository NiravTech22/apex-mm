import pandas as pd
import pytest

from apex_mm.analytics.performance import paired
from apex_mm.baselines.policies import Classical
from apex_mm.training.evaluate import episode


def test_skews():
    for name in ("skew", "as"):
        model = Classical(name)
        b, a = model.offsets(3, 2, 8)
        assert b > a
        assert model.offsets(-3, 2, 8) == (a, b)
    assert Classical("as").offsets(0, 3, 8)[0] > Classical("as").offsets(0, 1, 8)[0]


def test_matched_tape():
    rows = [episode(Classical(s), 333) for s in ("fixed", "skew", "as")]
    for r, e in rows:
        assert e.frames == rows[0][1].frames
        assert r["gross"] - r["fees"] == pytest.approx(r["pnl"])
        assert r["fills"] and r["max_inventory"] <= 8


def test_pairing_uses_seed():
    x = pd.Series({1: 3, 2: 7})
    y = pd.Series({2: 5, 1: 1})
    assert paired(x, y)["lo"] == 2
