"""Registry-recorded L2 training, scoring, holdout evaluation and the model card.

`train_run` fits L2 on pre-holdout labelled events (never the holdout), saves
the model with joblib under `<registry>/models/<run_id>/`, records its SHA-256,
data snapshot, configuration, code commit and metrics, draws the OOF
reliability plot and returns everything the model card needs. Reproduction
retrains with the same seed and requires identical metrics (tolerance 1e-12,
see docs/DECISIONS.md); the pickle's bytes are not compared.

`evaluate_run` scores the holdout once per model (ledger `l2_holdout`): Brier
score, log loss and reliability of the frozen model's calibrated
probabilities. `score_run` lists calibrated scores for the source's holdout
events without labels.
"""

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from apex_mm.core import registry
from apex_mm.core.db import connect
from apex_mm.signals.layer_study import (
    canonical,
    event_returns,
    features_for,
    fit_l2,
    layer_inputs,
    study_source,
)

LEDGER = """
CREATE TABLE IF NOT EXISTS l2_holdout (
 model_run_id TEXT PRIMARY KEY, evaluation_run_id TEXT NOT NULL, created_at TEXT NOT NULL
);
"""
TOLERANCE = 1e-12
LIMITATIONS = [
    ("Trained and evaluated only on labeled SYNTHETIC insider worlds on this host; no real "
    "Form 4 or price data was available, so nothing here describes real insider trading."),
    ("The calibrator is fitted on out-of-fold predictions of fold models and then "
    "applied to a model refitted on all training events; that model may be slightly sharper "
    "than the fold models it is calibrated against."),
    ("The label is the sign of a 25 bp net benchmark-adjusted return with beta one; it says "
    "nothing about the size of the return or market impact."),
    ("Hyperparameters come from a fixed six-configuration grid scored by OOF Brier; the grid "
    "itself was not searched."),
    ("Feature coverage on real data depends on Form 4 `shares_after` (size vs holdings), "
    "insider history (track record) and bar history (52-week context)."),
]


def _prepare(source: dict, db: Path, horizon: int, delay: int):
    inputs = layer_inputs(source, Path(db))
    rows = [r for r in event_returns(inputs, source["backtest"], horizon, delay, True)]
    features = features_for(inputs, source["layers_config"])
    return inputs, rows, features


def _train(source: dict, db: Path, horizon: int, delay: int):
    _, rows, features = _prepare(source, db, horizon, delay)
    train_rows = [r for r in rows if r["split"] == "pre_holdout"]
    model, report = fit_l2(train_rows, features, source["layers_config"], report=True)
    report.update(horizon=horizon, delay=delay, synthetic=source["kind"] == "synthetic",
                  train_window=[min(r["accepted_at"] for r in train_rows),
                                max(r["accepted_at"] for r in train_rows)],
                  holdout_start=source["backtest"].get("holdout_start"),
                  columns=model.columns, threshold=model.threshold)
    return model, report, rows, features


def metrics_of(report: dict) -> dict:
    keys = ("family", "calibration", "n_train", "n_oof", "base_rate", "oof_brier_raw",
            "oof_brier_base_rate",
            "oof_log_loss_raw", "oof_brier_calibrated_in_sample", "gbt_oof_brier",
            "logistic_oof_brier", "threshold")
    return {k: report[k] for k in keys} | {"ece_raw": report["reliability_raw"]["ece"],
                                           "ece_calibrated":
                                           report["reliability_calibrated"]["ece"]}


def plot_reliability(report: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(4.8, 4.2), dpi=120)
    axis.plot([0, 1], [0, 1], color="#888888", lw=1, ls="--", label="perfect calibration")
    for key, label, color in (("reliability_raw", "raw OOF", "#c0392b"),
                              ("reliability_calibrated",
                               f"{report['calibration']} (in-sample)", "#1f6fb2")):
        bins = [b for b in report[key]["bins"] if b["n"] >= 5]  # table lists every bin
        axis.plot([b["mean_predicted"] for b in bins], [b["observed_rate"] for b in bins],
                  marker="o", color=color, lw=1.5,
                  label=f"{label}, ECE {report[key]['ece']:.3f}")
    axis.set_xlabel("predicted P(net abnormal > 0); bins with >= 5 events")
    axis.set_ylabel("observed frequency")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title, fontsize=9)
    axis.legend(fontsize=7, loc="upper left")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def _source(backtest_config: dict, layers_path: str, options: dict, db: Path):
    source, snapshots = study_source(backtest_config, options, layers_path)
    if source["kind"] == "store":
        from apex_mm.signals.backtest_run import _store_snapshots, preflight

        problems = preflight(db, source["data"])
        if problems:
            raise ValueError("real-data L2 blocked: " + "; ".join(problems))
        snapshots.update(_store_snapshots(db, source["data"]))
    return source, snapshots


def train_run(db: Path, backtest_config: dict, layers_path: str, options: dict,
              horizon: int = 63, delay: int = 0) -> dict:
    import joblib

    db = Path(db)
    source, snapshots = _source(backtest_config, layers_path, options, db)
    run_id = uuid.uuid4().hex
    directory = db.parent / "models" / run_id
    model_path, report_path = directory / "model.joblib", directory / "report.json"
    plot_path = directory / "reliability.png"
    config = {"source": source, "horizon": horizon, "delay": delay,
              "data_sha256": hashlib.sha256(canonical(snapshots).encode()).hexdigest()}
    registry.start_run(db, "signals.l2", config, snapshots, [model_path, report_path, plot_path],
                       run_id)
    try:
        model, report, _, _ = _train(source, db, horizon, delay)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        report_path.write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
        plot_reliability(report, plot_path, f"L2 OOF reliability, h{horizon}"
                         + (" (SYNTHETIC)" if report["synthetic"] else ""))
        metrics = {**metrics_of(report),
                   "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                   "data_sha256": config["data_sha256"], "synthetic": report["synthetic"]}
        registry.finish_run(db, run_id, metrics)
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, "model": registry.portable(db, model_path),
            "report": registry.portable(db, report_path),
            "plot": registry.portable(db, plot_path), "metrics": metrics, "result": report}


@registry.reproducer("signals.l2")
def _reproduce_l2(db: Path, run: dict) -> dict:
    config = run["config"]
    _, report, _, _ = _train(config["source"], Path(db), config["horizon"], config["delay"])
    fresh, saved = metrics_of(report), run["metrics"]
    for key, value in fresh.items():
        old = saved[key]
        same = (abs(value - old) <= TOLERANCE if isinstance(value, float) and
                isinstance(old, float) else value == old)
        if not same:
            raise ValueError(f"reproduced L2 metric {key} differs: {value!r} vs {old!r}")
    return {"metrics": {k: saved[k] for k in ("family", "oof_brier_raw", "model_sha256")},
            "tolerance": TOLERANCE}


def load_model(db: Path, run_id: str):
    import joblib

    run = registry.load_run(db, run_id)
    if run["kind"] != "signals.l2" or run["status"] != "complete":
        raise ValueError(f"run {run_id} is not a complete signals.l2 run")
    path = registry.resolve(db, run["artifacts"][0])
    if hashlib.sha256(path.read_bytes()).hexdigest() != run["metrics"]["model_sha256"]:
        raise ValueError("model artifact hash does not match the registry")
    return run, joblib.load(path)


def _holdout(run: dict, db: Path):
    from apex_mm.signals.l2 import matrix

    config = run["config"]
    _, rows, features = _prepare(config["source"], db, config["horizon"], config["delay"])
    held = [r for r in rows if r["split"] == "holdout"]
    return held, features, matrix


def score_run(db: Path, run_id: str, top: int = 20) -> dict:
    run, model = load_model(db, run_id)
    held, features, matrix = _holdout(run, Path(db))
    ids = sorted({r["event_id"] for r in held})
    probability = model.probability(matrix(features, ids, model.columns))
    ranked = sorted(zip(ids, probability.tolist(), strict=True), key=lambda x: -x[1])
    return {"model": run_id, "events": len(ids), "threshold": model.threshold,
            "selected": int(sum(p >= model.threshold for p in probability)),
            "top": [{"event_id": i, "probability": p} for i, p in ranked[:top]],
            "synthetic": run["metrics"]["synthetic"]}


def evaluate_run(db: Path, run_id: str) -> dict:
    """Holdout calibration of a frozen model; allowed once per model."""
    from apex_mm.signals.l2 import brier, log_loss, reliability

    db = Path(db)
    with connect(db) as connection:
        connection.executescript(LEDGER)
        earlier = connection.execute("SELECT evaluation_run_id FROM l2_holdout WHERE "
                                     "model_run_id=?", (run_id,)).fetchone()
    if earlier:
        raise ValueError(f"holdout already evaluated for model {run_id} in run {earlier[0]}")
    run, model = load_model(db, run_id)
    evaluation_id = uuid.uuid4().hex
    output = db.parent / "runs" / evaluation_id / "l2-holdout.json"
    registry.start_run(db, "signals.l2_holdout", {"model_run_id": run_id}, run["snapshots"],
                       [output], evaluation_id)
    try:
        held, features, matrix = _holdout(run, db)
        ids = [r["event_id"] for r in held]
        y = np.array([r["abnormal_benchmark"] > 0 for r in held], float)
        p = model.probability(matrix(features, ids, model.columns))
        result = {"model_run_id": run_id, "synthetic": run["metrics"]["synthetic"],
                  "train_base_rate": model.base_rate, "buckets": {}}
        for bucket in ("all", "mid_cap", "other_cap"):
            mask = np.array([bucket in r["buckets"] for r in held])
            if not mask.any():
                continue
            result["buckets"][bucket] = {
                "n": int(mask.sum()), "base_rate": float(y[mask].mean()),
                "brier": brier(p[mask], y[mask]),
                "brier_train_base_rate": brier(np.full(int(mask.sum()), model.base_rate),
                                               y[mask]),
                "brier_holdout_base_rate_oracle": brier(
                    np.full(int(mask.sum()), float(y[mask].mean())), y[mask]),
                "brier_raw": brier(model.raw(matrix(features, ids, model.columns))[mask],
                                   y[mask]),
                "log_loss": log_loss(p[mask], y[mask]),
                "reliability": reliability(p[mask], y[mask], 10)}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        with connect(db) as connection:
            connection.execute("INSERT INTO l2_holdout VALUES (?,?,?)",
                               (run_id, evaluation_id, datetime.now(UTC).isoformat()))
        registry.finish_run(db, evaluation_id, {
            "output_sha256": hashlib.sha256(canonical(result).encode()).hexdigest(),
            **{f"{b}_brier": v["brier"] for b, v in result["buckets"].items()}})
    except Exception as exc:
        registry.fail_run(db, evaluation_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": evaluation_id, **result}


def render_card(run_id: str, run: dict, report: dict, holdout: dict | None,
                plot: str | None) -> str:
    """Markdown model card; every number comes from the stored run."""
    m = run["metrics"]
    synthetic = report["synthetic"]
    lines = [
        "# Signal model card: L2 (calibrated insider-cluster classifier)",
        "",
        ("Generated by `apex-mm signals train|evaluate --model-card` from registry run "
        f"`{run_id}` ({run['created_at'][:19]}Z, commit `{run['git_commit'][:12]}`). "
        "Research output only; not investment advice; nothing places orders."),
        "",
    ]
    if synthetic:
        lines += [("> **SYNTHETIC.** This model was trained on a labeled synthetic insider world "
                  "because no real Form 4 or price data was available on this host. It "
                  "validates the training, calibration and evaluation machinery only."), ""]
    lines += [
        "## Model", "",
        (f"- Target: P(benchmark-adjusted return net of 25 bp > 0) at h{report['horizon']} "
        f"trading days, delay {report['delay']}, open to open after SEC acceptance."),
        (f"- Family chosen by OOF Brier: **{m['family']}** with `{json.dumps(report['params'])}`"
        f" (GBT best {m['gbt_oof_brier']:.5f}, logistic best {m['logistic_oof_brier']:.5f})."),
        (f"- Calibration: **{m['calibration']}**, chosen by forward-chained validation on "
         "OOF predictions (mean Brier: " + ", ".join(
             f"{k} {v:.5f}" for k, v in report["calibration_cv_brier"].items() if v is not None)
         + f"); selection threshold (median training score) {m['threshold']:.4f}."),
        (f"- Artifact: `models/{run_id}/model.joblib`, SHA-256 `{m['model_sha256']}`; data "
        f"snapshot `{m['data_sha256'][:16]}…`."),
        "", "## Data and training window", "",
        (f"- {m['n_train']} labelled pre-holdout events accepted "
        f"{report['train_window'][0]} to {report['train_window'][1]}; holdout starts "
        f"{report['holdout_start']} and was not used for training or model choice."),
        (f"- {m['n_oof']} events received out-of-fold predictions (purged walk-forward); "
        f"base rate {m['base_rate']:.4f}."),
        f"- Features ({len(report['columns'])}): " + ", ".join(f"`{c}`" for c in
                                                              report["columns"]) + ".",
        "", "## Configurations tried", "",
        "| Family | Params | OOF Brier |", "|---|---|---|",
        *[f"| {t['family']} | `{json.dumps(t['params'])}` | {t['oof_brier']:.5f} |"
          for t in report["tried"]],
        "", "## Calibration (pre-holdout, out of fold)", "",
        (f"- Brier: raw {m['oof_brier_raw']:.5f} vs base-rate forecast "
        f"{m['oof_brier_base_rate']:.5f}; log loss {m['oof_log_loss_raw']:.5f}."),
        (f"- ECE (10 bins): raw {m['ece_raw']:.4f}; calibrated {m['ece_calibrated']:.4f} "
        "(in-sample for the calibrator, so optimistic)."),
    ]
    if plot:
        lines += ["", f"![Reliability]({plot})"]
    lines += ["", "| Bin | n | Mean predicted | Observed |", "|---|---|---|---|",
              *[f"| {b['lo']:.1f}–{b['hi']:.1f} | {b['n']} | {b['mean_predicted']:.4f} | "
                f"{b['observed_rate']:.4f} |" for b in report["reliability_raw"]["bins"]],
              "", "## Feature importance (OOF permutation, Brier increase)", "",
              "| Feature | Increase | SD |", "|---|---|---|",
              *[f"| `{r['feature']}` | {r['brier_increase']:+.5f} | {r['sd']:.5f} |"
                for r in report["importance"]],
              "", "## Ablations (same protocol, group removed)", "",
              "| Removed | OOF Brier | Change vs full |", "|---|---|---|",
              *[f"| {g} | {a['oof_brier']:.5f} | {a['delta_vs_full']:+.5f} |"
                for g, a in report["ablations"].items()],
              "", "A positive change means the model is worse without the group."]
    if holdout:
        lines += ["", f"## Holdout calibration (run `{holdout['run_id']}`, evaluated once)", "",
                  ("| Bucket | n | Holdout base rate | Brier (calibrated) | Brier (raw) | "
                   "Brier, training base rate | Brier, holdout base rate (oracle) | Log loss |"),
                  "|---|---|---|---|---|---|---|---|",
                  *[f"| {b} | {v['n']} | {v['base_rate']:.4f} | {v['brier']:.5f} | "
                    f"{v['brier_raw']:.5f} | {v['brier_train_base_rate']:.5f} | "
                    f"{v['brier_holdout_base_rate_oracle']:.5f} | {v['log_loss']:.5f} |"
                    for b, v in holdout["buckets"].items()],
                  "", ("The fair constant forecaster predicts the training base rate; the "
                       "oracle knows the holdout frequency in advance (reference only).")]
    lines += ["", "## Limitations", "", *[f"- {item}" for item in LIMITATIONS], ""]
    return "\n".join(lines)
