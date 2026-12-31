"""W2 allocation building blocks: HRP, denoised covariance and calibrated BL views.

Hierarchical Risk Parity (Lopez de Prado 2016): correlation distance
d_ij = sqrt((1 - rho_ij) / 2), single-linkage tree, quasi-diagonal order, then
recursive bisection splitting weight between the two halves in inverse
proportion to each half's inverse-variance-portfolio variance. For a diagonal
covariance this reduces exactly to inverse-variance weights.

Denoising (constant residual eigenvalue, Lopez de Prado 2020): eigenvalues of
the correlation matrix below the Marchenko-Pastur edge lambda+ = (1 + sqrt(q))^2,
q = N/T, are replaced by their average, the result is rescaled to unit
diagonal and converted back with the sample standard deviations. When every
eigenvalue lies inside the noise band the denoised correlation is the identity.

Calibrated Black-Litterman views: a view is allowed only from an adopted,
calibrated signal layer. Its expected return is the out-of-fold mean abnormal
return of events in the same calibrated-probability bin (annualised, clipped to
+-view_cap) and its confidence is the layer's Brier skill score versus the
training base rate, clipped to [0, max_confidence]: a layer with no skill
produces no tilt.
"""

import math

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def correlation_from(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd), sd


def inverse_variance(cov: np.ndarray) -> np.ndarray:
    w = 1 / np.diag(cov)
    return w / w.sum()


def _cluster_variance(cov: np.ndarray, index: list[int]) -> float:
    sub = cov[np.ix_(index, index)]
    w = inverse_variance(sub)
    return float(w @ sub @ w)


def quasi_diagonal(cov: np.ndarray) -> list[int]:
    corr, _ = correlation_from(cov)
    distance = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(distance, 0)
    if len(cov) == 1:
        return [0]
    tree = linkage(squareform(distance, checks=False), method="single")
    return leaves_list(tree).tolist()


def hrp(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    n = len(cov)
    w = np.ones(n)
    clusters = [quasi_diagonal(cov)]
    while clusters:
        clusters = [c[start:stop] for c in clusters if len(c) > 1
                    for start, stop in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for left, right in zip(clusters[::2], clusters[1::2], strict=True):
            a, b = _cluster_variance(cov, left), _cluster_variance(cov, right)
            alpha = 1 - a / (a + b)
            w[left] *= alpha
            w[right] *= 1 - alpha
    return apply_cap(w / w.sum(), cap)


def apply_cap(w: np.ndarray, cap: float) -> np.ndarray:
    """Clip at `cap` and redistribute the excess pro rata to uncapped names."""
    w = np.asarray(w, float).copy()
    if cap >= 1 or w.max() <= cap + 1e-15:
        return w
    if cap * len(w) < 1 - 1e-12:
        raise ValueError(f"max_weight {cap} is infeasible for {len(w)} assets")
    for _ in range(len(w)):
        over = w > cap
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = w < cap - 1e-15
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def marchenko_pastur_edge(n_assets: int, n_obs: int, variance: float = 1.0) -> float:
    q = n_assets / n_obs
    return variance * (1 + math.sqrt(q)) ** 2


def denoise(cov: np.ndarray, n_obs: int) -> tuple[np.ndarray, dict]:
    corr, sd = correlation_from(cov)
    values, vectors = np.linalg.eigh(corr)
    edge = marchenko_pastur_edge(len(cov), n_obs)
    noise = values < edge
    if noise.any():
        values = values.copy()
        values[noise] = values[noise].mean()
    clean = vectors @ np.diag(values) @ vectors.T
    d = np.sqrt(np.diag(clean))
    clean = clean / np.outer(d, d)
    return clean * np.outer(sd, sd), {"method": "denoised", "edge": edge,
                                      "signal_eigenvalues": int((~noise).sum())}


def weight_instability(base: np.ndarray, perturbed: list[np.ndarray]) -> float:
    """Mean L1 distance between perturbed and base weights (0 = perfectly stable)."""
    return float(np.mean([np.abs(w - base).sum() for w in perturbed])) if perturbed else 0.0


def calibrated_views(probabilities: dict[int, float], bins: list[dict], skill: float,
                     horizon_days: int, view_cap: float, max_confidence: float
                     ) -> tuple[dict[int, float], float]:
    """Asset index -> annualised view and one confidence for all views (see module doc).

    `bins` are reliability bins with `lo`, `hi` and `mean_abnormal` (OOF mean abnormal
    return of events in the bin); `skill` is 1 - Brier(model) / Brier(base rate).
    """
    confidence = float(np.clip(skill, 0.0, max_confidence))
    if confidence <= 0:
        return {}, 0.0
    views = {}
    for asset, p in probabilities.items():
        for b in bins:
            if b["lo"] <= p < b["hi"] or (p == 1.0 and b["hi"] == 1.0):
                annual = (1 + b["mean_abnormal"]) ** (252 / horizon_days) - 1
                views[asset] = float(np.clip(annual, -view_cap, view_cap))
                break
    return views, confidence
