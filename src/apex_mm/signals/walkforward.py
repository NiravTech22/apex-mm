"""Purged, embargoed validation folds over time-stamped events (pre-holdout only).

Each sample has a decision time `t_i` (SEC acceptance) and a label end `e_i`
(the exit open of its forward return), so its label spans [t_i, e_i].

* `walk_forward`: the pre-holdout period after an initial `min_train_share` of
  samples is cut into `folds` contiguous test blocks in time. A fold trains on
  samples with t_i < test start whose labels also end before the test start
  (purge), so no training label overlaps the test period.
* `purged_kfold`: contiguous blocks; training uses every sample outside the
  test block whose label interval does not overlap the block's time span
  [first t, last e] (purge) and whose t is not within `embargo_days` after
  the block's last label end (embargo against serial correlation).

Folds never contain holdout samples: callers pass only pre-holdout events
whose labels were purged at the holdout start by the M6 backtest.
"""

from datetime import datetime, timedelta

import numpy as np

DEFAULT_FOLDS = {"scheme": "walk_forward", "folds": 5, "min_train_share": 0.4,
                 "embargo_days": 10}


def _seconds(moments) -> np.ndarray:
    """Timezone-aware datetimes as POSIX seconds (exact ordering, no numpy tz warnings)."""
    return np.array([m.timestamp() for m in moments], float)


def folds(times: list[datetime], label_ends: list[datetime], config: dict | None = None
          ) -> list[tuple[np.ndarray, np.ndarray]]:
    config = {**DEFAULT_FOLDS, **(config or {})}
    n = len(times)
    if n != len(label_ends):
        raise ValueError("times and label_ends differ in length")
    if any(e < t for t, e in zip(times, label_ends, strict=True)):
        raise ValueError("a label ends before its decision time")
    t, e = _seconds(times), _seconds(label_ends)
    order = np.argsort(t, kind="stable")
    k = int(config["folds"])
    embargo = timedelta(days=float(config["embargo_days"])).total_seconds()
    out = []
    if config["scheme"] == "walk_forward":
        first = round(n * float(config["min_train_share"]))
        blocks = np.array_split(order[first:], k)
        for block in blocks:
            if len(block) == 0:
                continue
            start = t[block].min()
            train = np.where((t < start) & (e < start))[0]
            out.append((train, np.sort(block)))
    elif config["scheme"] == "purged_kfold":
        for block in np.array_split(order, k):
            if len(block) == 0:
                continue
            lo, hi = t[block].min(), e[block].max()
            outside = np.setdiff1d(np.arange(n), block)
            overlap = (t[outside] <= hi) & (e[outside] >= lo)
            embargoed = (t[outside] > hi) & (t[outside] <= hi + embargo)
            out.append((outside[~overlap & ~embargoed], np.sort(block)))
    else:
        raise ValueError(f"unknown fold scheme {config['scheme']!r}")
    return out


def assert_purged(times, label_ends, train: np.ndarray, test: np.ndarray,
                  embargo_days: float = 0.0) -> None:
    """Raise if any training label overlaps the test span or sits inside the embargo."""
    t, e = _seconds(times), _seconds(label_ends)
    if len(test) == 0:
        return
    lo, hi = t[test].min(), e[test].max()
    overlap = (t[train] <= hi) & (e[train] >= lo)
    if overlap.any():
        raise AssertionError(f"{int(overlap.sum())} training labels overlap the test span")
    embargo = timedelta(days=float(embargo_days)).total_seconds()
    inside = (t[train] > hi) & (t[train] <= hi + embargo)
    if inside.any():
        raise AssertionError(f"{int(inside.sum())} training samples inside the embargo")
