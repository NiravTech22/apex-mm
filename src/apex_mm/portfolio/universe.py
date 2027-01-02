"""SYNTHETIC multi-asset universes with a known covariance, for W2 comparisons. Not market data.

Daily simple returns of N assets in S sectors:

    r_it = mu_i + beta_i m_t + gamma_i s_{sector(i), t} + e_it

with market, sector and idiosyncratic shocks scaled by a two-state regime
(calm, stress) that switches as a Markov chain; in stress, market and sector
volatilities rise and sector correlations strengthen. Shocks are Student-t
(df 5) rescaled to unit variance, so returns are fat-tailed while the
covariance of each regime is known exactly (`true_covariance`). The benchmark
is the equal-weighted universe.
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd


@dataclass
class Universe:
    returns: pd.DataFrame
    benchmark: pd.Series
    regimes: np.ndarray
    params: dict
    loadings: dict

    def true_covariance(self, regime: int) -> np.ndarray:
        p, ld = self.params, self.loadings
        scale = p["stress_scale"] if regime else 1.0
        market = (p["sigma_market"] * scale) ** 2
        sector = (p["sigma_sector"] * scale) ** 2
        beta, gamma, sectors = ld["beta"], ld["gamma"], ld["sector"]
        same = (sectors[:, None] == sectors[None, :]).astype(float)
        idio = np.diag(ld["idio"] ** 2 * (p["stress_idio_scale"] if regime else 1.0))
        return market * np.outer(beta, beta) + sector * np.outer(gamma, gamma) * same + idio


def _t_shocks(rng, df, shape):
    return rng.standard_t(df, size=shape) / np.sqrt(df / (df - 2))


def make_universe(seed: int, *, assets: int = 40, sectors: int = 6, days: int = 3000,
                  start: date | str = date(2012, 1, 2), sigma_market: float = 0.009,
                  sigma_sector: float = 0.006, stress_scale: float = 2.2,
                  stress_idio_scale: float = 1.5, p_enter_stress: float = 0.01,
                  p_exit_stress: float = 0.05, df: int = 5) -> Universe:
    start = date.fromisoformat(start) if isinstance(start, str) else start
    rng = np.random.default_rng(seed)
    sector = rng.integers(0, sectors, size=assets)
    beta = rng.uniform(0.5, 1.5, assets)
    gamma = rng.uniform(0.5, 1.5, assets)
    idio = rng.uniform(0.008, 0.025, assets)
    mu = rng.normal(0.0002, 0.0002, assets)
    regimes = np.zeros(days, int)
    for t in range(1, days):
        flip = p_exit_stress if regimes[t - 1] else p_enter_stress
        regimes[t] = 1 - regimes[t - 1] if rng.random() < flip else regimes[t - 1]
    scale = np.where(regimes == 1, stress_scale, 1.0)
    market = _t_shocks(rng, df, days) * sigma_market * scale
    sector_moves = _t_shocks(rng, df, (sectors, days)) * sigma_sector * scale
    idio_scale = np.where(regimes == 1, stress_idio_scale, 1.0)
    noise = _t_shocks(rng, df, (assets, days)) * idio[:, None] * idio_scale
    returns = (mu[:, None] + beta[:, None] * market + gamma[:, None] * sector_moves[sector]
               + noise).T
    calendar, day = [], start
    while len(calendar) < days:
        if day.weekday() < 5:
            calendar.append(day)
        day += timedelta(days=1)
    index = pd.Index(calendar, name="date")
    frame = pd.DataFrame(returns, index=index, columns=[f"SYNU{i:02d}" for i in range(assets)])
    params = {"seed": seed, "assets": assets, "sectors": sectors, "days": days,
              "start": start.isoformat(), "sigma_market": sigma_market,
              "sigma_sector": sigma_sector, "stress_scale": stress_scale,
              "stress_idio_scale": stress_idio_scale, "p_enter_stress": p_enter_stress,
              "p_exit_stress": p_exit_stress, "df": df}
    return Universe(frame, frame.mean(axis=1).rename("SYNU_EW"), regimes, params,
                    {"beta": beta, "gamma": gamma, "idio": idio, "sector": sector})
