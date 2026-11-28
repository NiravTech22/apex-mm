"""Signal layers L0 and L1: transparent scorers with exact decompositions.

L0 has two variants: `l0_cluster` is the M4 additive cluster score and
`l0_formula` is the documented formula (role weight x transaction weight x size
vs the insider's own average x recency decay). L1 is a weighted sum of
standardized point-in-time features:

    L1 = sum_k w_k * (x_k - mean_k) / sd_k        (missing feature -> 0 term)

The weights are fixed priors set in `configs/layers.yaml` before any holdout
evaluation, not fitted to returns; only the feature means and standard
deviations are estimated, from training events' features (no labels). Each
layer turns scores into a selection with one threshold: the `select_quantile`
quantile of its training scores.
"""

import math
from dataclasses import dataclass, field

import numpy as np

DEFAULT_LAYERS = {
    "select_quantile": 0.5,
    "l1": {"weights": {"l0_formula": 1.0, "track_mean": 1.0, "track_win": 0.5,
                       "size_vs_holdings": 0.5, "dist_high": -1.0, "opportunistic_share": 0.5,
                       "breadth": 0.5, "log_cap": -0.5}},
}


def merged(config: dict | None) -> dict:
    config = config or {}
    out = {**DEFAULT_LAYERS, **config}
    out["l1"] = {**DEFAULT_LAYERS["l1"], **config.get("l1", {})}
    return out


@dataclass
class Scorer:
    name: str
    weights: dict[str, float]
    means: dict[str, float] = field(default_factory=dict)
    sds: dict[str, float] = field(default_factory=dict)
    threshold: float | None = None
    standardize: bool = True

    def decompose(self, features: dict) -> dict[str, float] | None:
        terms = {}
        for name, weight in self.weights.items():
            value = features.get(name)
            if value is None or not math.isfinite(value):
                terms[name] = 0.0
                continue
            if self.standardize:
                sd = self.sds.get(name) or 0.0
                z = (value - self.means.get(name, 0.0)) / sd if sd > 0 else 0.0
            else:
                z = value
            terms[name] = weight * z
        if not self.standardize and all(features.get(n) is None for n in self.weights):
            return None
        return terms

    def score(self, features: dict) -> float | None:
        terms = self.decompose(features)
        return None if terms is None else float(sum(terms.values()))

    def to_dict(self) -> dict:
        return {"name": self.name, "weights": self.weights, "means": self.means,
                "sds": self.sds, "threshold": self.threshold, "standardize": self.standardize}


def spec(name: str, config: dict | None = None) -> Scorer:
    config = merged(config)
    if name in ("l0_cluster", "l0_formula"):
        return Scorer(name, {name: 1.0}, standardize=False)
    if name == "l1":
        return Scorer(name, {k: float(v) for k, v in config["l1"]["weights"].items()})
    raise ValueError(f"unknown layer {name!r}")


def fit(name: str, train: list[dict], config: dict | None = None) -> Scorer:
    """Estimate feature moments and the selection threshold from training features only."""
    config = merged(config)
    scorer = spec(name, config)
    if scorer.standardize:
        for feature in scorer.weights:
            values = np.array([f[feature] for f in train if f.get(feature) is not None
                               and math.isfinite(f[feature])], float)
            scorer.means[feature] = float(values.mean()) if len(values) else 0.0
            scorer.sds[feature] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    scores = [s for f in train if (s := scorer.score(f)) is not None]
    if scores:
        scorer.threshold = float(np.quantile(scores, float(config["select_quantile"])))
    return scorer


def select(scorer: Scorer, features: dict[str, dict], event_ids) -> set[str]:
    if scorer.threshold is None:
        return set()
    chosen = set()
    for event_id in event_ids:
        score = scorer.score(features.get(event_id, {}))
        if score is not None and score >= scorer.threshold:
            chosen.add(event_id)
    return chosen
