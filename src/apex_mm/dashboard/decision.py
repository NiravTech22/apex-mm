"""Decision-engine page. Shows registry records only; it computes and changes nothing."""

import json
import sqlite3
from pathlib import Path

PRIVATE, EVIDENCE = Path("private/decisions.sqlite"), Path("artifacts/decision/apex.sqlite")
DEFAULT = Path("artifacts/apex.sqlite")  # where the CLI writes unless told otherwise


def newest(db: Path, kind: str, where=lambda metrics: True) -> dict | None:
    """Latest complete run of a kind from a read-only connection, with its saved result."""
    if not Path(db).exists():
        return None
    connection = sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT id, created_at, config, metrics, artifacts FROM runs WHERE kind=? AND "
            "status='complete' ORDER BY created_at DESC", (kind,)).fetchall()
    finally:
        connection.close()
    for run_id, created, config, metrics, artifacts in rows:
        metrics = json.loads(metrics)
        if where(metrics):
            names = [n for n in json.loads(artifacts) if n.endswith(".json")]
            path = (Path(db).parent / names[0]) if names else None
            return {"id": run_id, "created": created, "config": json.loads(config),
                    "metrics": metrics, "result": json.loads(path.read_text(encoding="utf-8"))
                    if path and path.exists() else None}
    return None


def newest_of(databases, kind, **options) -> dict | None:
    found = [r for db in databases if (r := newest(db, kind, **options))]
    return max(found, key=lambda r: r["created"], default=None)


def label(run: dict, synthetic: bool) -> str:
    return f"{'SYNTHETIC. ' if synthetic else ''}Run {run['id'][:8]}, {run['created'][:16]} UTC"


def page(st, private: Path = PRIVATE, evidence: Path = EVIDENCE) -> None:
    both = (private, evidence, DEFAULT)
    st.header("Decision engine")
    st.caption("Research output, not investment advice. No order is ever placed.")

    st.subheader("Signal status")
    for name in ("insider-cluster", "momentum-12-1"):
        run = newest_of(both, "portfolio.signal_backtest",
                        where=lambda m, name=name: m["signal"] == name and not m["synthetic"])
        if run is None:
            st.write(f"**{name}**: unvalidated. No holdout test on real data exists.")
        else:
            st.write(f"**{name}**: {run['metrics']['verdict']}. {label(run, False)}")

    st.subheader("Current ticket")
    ticket = newest(private, "decision.ticket")
    if ticket is None or ticket["result"] is None:
        st.info("No ticket yet. Run `apex-mm decide --symbol ...`.")
    else:
        t = ticket["result"]
        st.caption(label(ticket, t["synthetic"]))
        columns = st.columns(4)
        columns[0].metric("Action", f"{t['action']} {t['symbol']}")
        edge = t["expected"]["edge_bps"]
        columns[1].metric("Best edge after costs",
                          "n/a" if edge is None else f"{edge:,.0f} bps")
        chance = t["expected"]["p_positive"]
        columns[2].metric("P(edge > 0)", "n/a" if chance is None else f"{chance:.0%}")
        columns[3].metric("Size", f"{t['size']['shares']} shares")
        st.write(t["reason"])
        if t["options"]:
            cost = t["costs_total_bps"]
            st.markdown("**Costs against gross edge** (bps, per option)")
            st.dataframe([{"option": o["action"], "price": o["price"],
                           "net edge": round(o["edge_bps"], 1),
                           "standard error": round(o["se_bps"], 1),
                           "P(fill)": round(o["p_fill"], 3)} for o in t["options"]],
                         hide_index=True)
            st.write(f"Gross drift {t['expected']['drift_bps']:,.0f} bps against "
                     f"{cost:,.0f} bps of costs.")

    st.subheader("Goal odds")
    goal = newest(private, "decision.goal")
    if goal is None:
        st.info("No goal simulation yet. Run `apex-mm simulate-goal`.")
    else:
        c, m = goal["config"], goal["metrics"]
        columns = st.columns(3)
        columns[0].metric(f"Reach {c['target']:,.0f} in {c['months']} months",
                          f"{m['probability_reach_target']:.1%}")
        columns[1].metric(f"Lose {c['drawdown']:.0%} from a peak",
                          f"{m['probability_drawdown']:.1%}")
        columns[2].metric("Median final value", f"{m['final_value']['median']:,.0f}")
        st.caption(f"Assumes Sharpe {c['sharpe']:g} and volatility {c['vol']:.0%}. "
                   f"{label(goal, False)}")

    st.subheader("Market making on recorded books")
    study = newest_of(both, "mm.compare")
    if study is None or study["result"] is None:
        st.info("No comparison yet. Run `apex-mm mm compare`.")
    else:
        st.caption(label(study, study["result"]["synthetic"]) + ". Profit in USD, before and "
                   "after fees, on held-out windows.")
        st.dataframe([{"strategy": r["strategy"], "queue": r["queue"],
                       "latency ms": r["latency_ms"], "fills": r["passive_fills"],
                       "gross": round(r["gross"], 4), "fees": round(r["fees"], 4),
                       "net": round(r["net"], 4)} for r in study["result"]["table"]],
                     hide_index=True)

    st.subheader("Prediction calibration")
    paper = newest_of(both, "paper.market")
    if paper is None:
        st.info("No paper session yet. Run `apex-mm paper run`.")
        return
    m = paper["metrics"]
    st.caption(f"{label(paper, False)}. {m['settled']} settled, {m['unobserved']} unobserved.")
    for level, r in m.get("price_interval_60s", {}).items():
        if r["n"]:
            st.write(f"{level}% price interval, 60 s ahead: covered {r['coverage']:.0%} "
                     f"of {r['n']}.")
    if "fill_probability" in m:
        f = m["fill_probability"]
        st.write(f"Fill probability: Brier score {f['brier']:.3f}, against "
                 f"{f['brier_base_rate']:.3f} for always predicting the average.")
        st.dataframe([{"predicted": round(r["predicted"], 2), "observed": round(r["observed"], 2),
                       "count": r["n"]} for r in f["reliability"]], hide_index=True)
