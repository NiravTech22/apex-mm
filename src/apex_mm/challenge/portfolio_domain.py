"""Portfolio domain: allocation rules compared month by month on the frozen holdout.

Both sides run the same walk-forward (same returns, window, rebalance dates,
costs, caps and turnover limit; `apex_mm.portfolio.compare`). Each holdout
month is one paired observation and one bootstrap cluster. The decision metric
is configurable: `neg_variance` (minus the month's annualised realised variance
of daily net returns; higher is better, so lower risk wins) or `net_return`.
Every candidate here is a risk-based allocator, so `neg_variance` is the
default; the other metric and full-period statistics are reported alongside.

Real holdings and prices are not available on this host; the domain runs on
labeled SYNTHETIC universes (`apex_mm.portfolio.universe`) until they are.
"""

from pathlib import Path
from typing import ClassVar

import numpy as np

from apex_mm.challenge.harness import Challenger, Domain, Evidence, domain, sha

RULES = ("equal_weight", "min_variance_lw", "min_variance_sample", "min_variance_ewma",
         "min_variance_denoised", "risk_parity_lw", "hrp", "hrp_denoised")
DESCRIPTIONS = {
    "equal_weight": "1/N, rebalanced",
    "min_variance_lw": "minimum variance, Ledoit-Wolf covariance (v0.3 M7 default)",
    "min_variance_sample": "minimum variance, sample covariance",
    "min_variance_ewma": "minimum variance, EWMA covariance (lambda 0.94)",
    "min_variance_denoised": "minimum variance, Marchenko-Pastur denoised covariance",
    "risk_parity_lw": "equal risk contributions, Ledoit-Wolf covariance",
    "hrp": "hierarchical risk parity, sample covariance",
    "hrp_denoised": "hierarchical risk parity, denoised covariance",
}
SPECS = {name: Challenger(name, DESCRIPTIONS[name], {"rule": name}) for name in RULES}


@domain("portfolio")
class PortfolioDomain(Domain):
    champions: ClassVar[dict[str, Challenger]] = dict(SPECS)
    challengers: ClassVar[dict[str, Challenger]] = {
        **{k: v for k, v in SPECS.items() if k != "min_variance_lw"},
        "identity": Challenger("identity", "trivial: the champion itself (must be rejected)",
                               {"rule": "min_variance_lw"}),
        "black_litterman_calibrated": Challenger(
            "black_litterman_calibrated",
            "BL tilt from an adopted calibrated signal layer (disabled until one is adopted)",
            {"rule": "black_litterman_calibrated"}),
    }

    def source(self, settings: dict, options: dict, db: Path) -> tuple[dict, dict]:
        if options.get("synthetic_world") is None:
            raise ValueError("real-data portfolio challenge blocked: no holdings snapshot with "
                             "daily bars is available (apex-mm portfolio snapshot needs "
                             "APEX_SNAPTRADE_CLIENT_ID/APEX_SNAPTRADE_CONSUMER_KEY or a CSV, and "
                             "prices need APCA_API_KEY_ID/APCA_API_SECRET_KEY); use "
                             "--synthetic-world for a labeled synthetic universe")
        universe = {**settings.get("universe", {}), **(options.get("world_params") or {}),
                    "seed": int(options["synthetic_world"])}
        for key in ("assets", "sectors", "days", "df"):
            if key in universe:
                universe[key] = int(universe[key])
        source = {"kind": "synthetic", "universe": universe}
        return source, {"universe": {"sha256": sha(universe), "params": universe}}

    def evaluate(self, settings: dict, champion: Challenger, challenger: Challenger,
                 source: dict, db: Path) -> Evidence:
        from datetime import date

        from apex_mm.portfolio.compare import compare
        from apex_mm.portfolio.universe import make_universe

        for side in (champion, challenger):
            if side.params["rule"] == "black_litterman_calibrated":
                raise ValueError("black_litterman_calibrated is disabled: no calibrated signal "
                                 "layer has been adopted (W1 decisions are pending real data)")
        params = dict(source["universe"])
        seed = params.pop("seed")
        if "start" in params:
            params["start"] = date.fromisoformat(params["start"])
        universe = make_universe(seed, **params)
        names = sorted({champion.params["rule"], challenger.params["rule"]})
        result = compare(universe.returns, universe.benchmark, settings.get("compare", {}),
                         names)
        holdout = settings["holdout_start"][:7]
        metric = settings.get("metric", "neg_variance")
        frames = {n: result["monthly"][n].loc[result["monthly"][n].index >= holdout]
                  for n in names}
        months = list(frames[names[0]].index)
        a = frames[champion.params["rule"]][metric].tolist()
        b = frames[challenger.params["rule"]][metric].tolist()
        other = "net_return" if metric == "neg_variance" else "neg_variance"
        breakdown = {
            other: {"champion_mean": float(np.mean(frames[champion.params["rule"]][other])),
                    "challenger_mean": float(np.mean(frames[challenger.params["rule"]][other]))},
            "full_period": {n: result["strategies"][n] for n in names},
            "holdout_months": len(months)}
        return Evidence(
            domain="portfolio", champion=champion.name, challenger=challenger.name,
            metric=f"monthly {metric} (annualised), daily net returns",
            unit="event_month", kind="synthetic", clusters=months,
            champion_values=[float(v) for v in a], challenger_values=[float(v) for v in b],
            costs=f"{result['config']['cost_bps']:g} bp of traded fraction; max one-way "
                  f"turnover {result['config']['max_turnover']:g} per rebalance",
            breakdown=breakdown, notes=["SYNTHETIC universe; not holdings or market data"])
