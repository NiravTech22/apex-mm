"""Signal layer L2: learned, calibrated probability that an event beats the benchmark.

Target: 1 if the event's benchmark-adjusted return net of the round-trip cost
at `horizon` is positive. Models: scikit-learn `HistGradientBoostingClassifier`
(missing values handled natively) and an L2-regularized logistic regression
(median imputation + missing indicators + standardization) as the baseline.

Protocol (all on pre-holdout labelled events; labels were purged at the
holdout start by the M6 backtest):

1. Purged walk-forward folds (`signals.walkforward`) give out-of-fold (OOF)
   predictions for every test block from models fitted on the fold's
   training events only.
2. A small, fixed hyperparameter grid is scored by OOF Brier score; every
   configuration tried is listed in the output. The best of each family is
   kept, and the family with the lower OOF Brier is the L2 model.
3. The calibration method (none, Platt sigmoid or isotonic) is chosen by
   forward-chained validation over the OOF test blocks (fit on earlier
   blocks, score the next) and then fitted on all OOF predictions; the final
   model is refitted on all training events. Reported: OOF Brier and
   log loss (raw, and calibrated in-sample for the calibrator),
   a 10-bin reliability table, feature permutation importances on the OOF
   folds, and ablations (track record, 52-week distance, size vs holdings)
   refitted with the same protocol.

Scores are calibrated probabilities; selection uses the median of the
training events' calibrated scores, like L0/L1.
"""

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from apex_mm.signals.features import FEATURES

GROUPS = {"track_record": ["track_mean", "track_max", "track_win", "track_trades"],
          "distance_from_high": ["dist_high", "dist_low"],
          "size_vs_holdings": ["size_vs_holdings"]}
DEFAULT_L2 = {
    "seed": 20261127,
    "gbt_grid": [{"max_depth": 2, "learning_rate": 0.05, "max_iter": 150, "l2_regularization": 1.0},
                 {"max_depth": 3, "learning_rate": 0.05, "max_iter": 150, "l2_regularization": 1.0},
                 {"max_depth": 2, "learning_rate": 0.05, "max_iter": 300, "l2_regularization": 1.0},
                 {"max_depth": 3, "learning_rate": 0.03, "max_iter": 300, "l2_regularization": 3.0}],
    "logistic_grid": [{"C": 0.1}, {"C": 1.0}],
    "min_samples_leaf": 30,
    "bins": 10,
    "permutation_repeats": 5,
}


def merged(config: dict | None) -> dict:
    return {**DEFAULT_L2, **(config or {})}


def matrix(features: dict[str, dict], ids: list[str], columns=FEATURES) -> np.ndarray:
    return np.array([[np.nan if features[i].get(c) is None else float(features[i][c])
                      for c in columns] for i in ids], float)


def make_model(family: str, params: dict, config: dict):
    if family == "gbt":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_depth=int(params["max_depth"]), learning_rate=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]), l2_regularization=float(params["l2_regularization"]),
            min_samples_leaf=int(config["min_samples_leaf"]), early_stopping=False,
            random_state=int(config["seed"]))
    if family == "logistic":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                           keep_empty_features=True),
                             StandardScaler(),
                             LogisticRegression(C=float(params["C"]), max_iter=2000))
    raise ValueError(f"unknown model family {family!r}")


def _fit(model, x: np.ndarray, y: np.ndarray):
    if len(set(y.tolist())) < 2:
        return None  # a fold with one class cannot be fitted; it predicts the base rate
    return model.fit(x, y)


def predict(model, x: np.ndarray, base_rate: float) -> np.ndarray:
    if model is None:
        return np.full(len(x), base_rate)
    return model.predict_proba(x)[:, 1]


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def reliability(p: np.ndarray, y: np.ndarray, bins: int) -> dict:
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    ece = 0.0
    for lo, hi in pairwise(edges):
        inside = (p >= lo) & ((p < hi) | (hi == 1.0))
        if not inside.any():
            continue
        rows.append({"lo": float(lo), "hi": float(hi), "n": int(inside.sum()),
                     "mean_predicted": float(p[inside].mean()),
                     "observed_rate": float(y[inside].mean())})
        ece += inside.mean() * abs(p[inside].mean() - y[inside].mean())
    return {"bins": rows, "ece": float(ece)}


def oof(family: str, params: dict, x: np.ndarray, y: np.ndarray, splits, config: dict
        ) -> tuple[np.ndarray, np.ndarray]:
    """OOF probabilities and the mask of samples that were in some test block."""
    out = np.full(len(y), np.nan)
    for train, test in splits:
        if len(train) == 0:
            out[test] = 0.5
            continue
        model = _fit(make_model(family, params, config), x[train], y[train])
        out[test] = predict(model, x[test], float(y[train].mean()))
    return out, np.isfinite(out)


class Calibrator:
    """Maps raw probabilities to calibrated ones: identity, Platt sigmoid or isotonic."""

    def __init__(self, method: str):
        if method not in CALIBRATIONS:
            raise ValueError(f"unknown calibration {method!r}")
        self.method = method
        self.model = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self.model.fit(p, y)
        elif self.method == "sigmoid" and len(set(y.tolist())) == 2:
            from sklearn.linear_model import LogisticRegression

            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.asarray(p, float)
        if self.method == "isotonic":
            return self.model.predict(p)
        return self.model.predict_proba(_logit(p)[:, None])[:, 1]


CALIBRATIONS = ("none", "sigmoid", "isotonic")


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def make_calibrator(method: str) -> Calibrator:
    return Calibrator(method)


def choose_calibration(p: np.ndarray, y: np.ndarray, splits) -> tuple[str, dict]:
    """Forward-chained choice: fit on OOF predictions of earlier test blocks, score the next.

    Uses only training-period OOF predictions; ties prefer the simpler method.
    """
    blocks = [test for _, test in splits if len(test) and np.isfinite(p[test]).all()]
    scores = {m: [] for m in CALIBRATIONS}
    for k in range(1, len(blocks)):
        fit_index = np.concatenate(blocks[:k])
        for method in CALIBRATIONS:
            calibrator = make_calibrator(method).fit(p[fit_index], y[fit_index])
            scores[method].append(brier(calibrator.predict(p[blocks[k]]), y[blocks[k]]))
    means = {m: float(np.mean(v)) if v else None for m, v in scores.items()}
    if not any(v is not None for v in means.values()):
        return "none", means
    best = min((v, CALIBRATIONS.index(m), m) for m, v in means.items() if v is not None)
    return best[2], means


@dataclass
class L2Model:
    family: str
    params: dict
    columns: list[str]
    model: object
    calibrator: object
    base_rate: float
    threshold: float | None = None

    def raw(self, x: np.ndarray) -> np.ndarray:
        return predict(self.model, x, self.base_rate)

    def probability(self, x: np.ndarray) -> np.ndarray:
        return self.calibrator.predict(self.raw(x))


def train(features: dict[str, dict], ids: list[str], labels: np.ndarray, splits,
          config: dict | None = None, columns=FEATURES, report: bool = True) -> tuple[L2Model,
                                                                                    dict]:
    """Choose, calibrate and refit L2 on the given labelled training events."""
    config = merged(config)
    columns = list(columns)
    x = matrix(features, ids, columns)
    y = np.asarray(labels, float)
    tried = []
    best: dict[str, tuple[float, dict, np.ndarray]] = {}
    for family, grid in (("gbt", config["gbt_grid"]), ("logistic", config["logistic_grid"])):
        for params in grid:
            p, mask = oof(family, params, x, y, splits, config)
            score = brier(p[mask], y[mask]) if mask.any() else math.inf
            tried.append({"family": family, "params": params, "oof_brier": score})
            if family not in best or score < best[family][0]:
                best[family] = (score, params, p)
    family = min(best, key=lambda f: best[f][0])
    score, params, p = best[family]
    mask = np.isfinite(p)
    method, method_scores = choose_calibration(p, y, splits)
    calibrator = make_calibrator(method).fit(p[mask], y[mask])
    final = _fit(make_model(family, params, config), x, y)
    model = L2Model(family, params, columns, final, calibrator, float(y.mean()))
    model.threshold = float(np.quantile(model.probability(x), 0.5))
    result = {"family": family, "params": params, "tried": tried, "n_train": len(y),
              "calibration": method, "calibration_cv_brier": method_scores,
              "n_oof": int(mask.sum()), "base_rate": float(y.mean()),
              "oof_brier_raw": score, "oof_brier_base_rate": brier(
                  np.full(int(mask.sum()), float(y[mask].mean())), y[mask]),
              "oof_log_loss_raw": log_loss(p[mask], y[mask]),
              "oof_brier_calibrated_in_sample": brier(calibrator.predict(p[mask]), y[mask]),
              "reliability_raw": reliability(p[mask], y[mask], config["bins"]),
              "reliability_calibrated": reliability(calibrator.predict(p[mask]), y[mask],
                                                    config["bins"]),
              "logistic_oof_brier": best["logistic"][0], "gbt_oof_brier": best["gbt"][0]}
    if report:
        result["importance"] = permutation_importance(family, params, x, y, splits, columns,
                                                      config)
        result["ablations"] = {}
        for group, names in GROUPS.items():
            keep = [i for i, c in enumerate(columns) if c not in names]
            q, m = oof(family, params, x[:, keep], y, splits, config)
            result["ablations"][group] = {"removed": names, "oof_brier": brier(q[m], y[m]),
                                          "delta_vs_full": brier(q[m], y[m]) - score}
    return model, result


def permutation_importance(family, params, x, y, splits, columns, config) -> list[dict]:
    """Mean OOF Brier increase when one column is permuted within each test block."""
    rng = np.random.default_rng(int(config["seed"]))
    models = []
    for train, test in splits:
        model = _fit(make_model(family, params, config), x[train], y[train]) if len(train) else None
        models.append((model, test, float(y[train].mean()) if len(train) else 0.5))

    def total(xx):
        p = np.concatenate([predict(m, xx[test], base) for m, test, base in models])
        yy = np.concatenate([y[test] for _, test, _ in models])
        return brier(p, yy)
    reference = total(x)
    out = []
    for j, name in enumerate(columns):
        increases = []
        for _ in range(int(config["permutation_repeats"])):
            shuffled = x.copy()
            for _, test, _ in models:
                shuffled[test, j] = rng.permutation(shuffled[test, j])
            increases.append(total(shuffled) - reference)
        out.append({"feature": name, "brier_increase": float(np.mean(increases)),
                    "sd": float(np.std(increases, ddof=1))})
    return sorted(out, key=lambda r: -r["brier_increase"])
