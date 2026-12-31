"""Champion/challenger harness: frozen-holdout paired comparison and decision records.

A domain adapter evaluates the champion and one challenger on identical holdout
data and returns `Evidence`: one paired observation per unit (an event month for
signals and portfolios, a simulation seed for market making), each value already
net of costs and higher-is-better. `decide` then applies one fixed rule:

  adopt  iff  the cluster-bootstrap CI of the mean paired difference lies above 0,
              the challenger's CVaR (mean of the worst `tail_quantile` outcomes) is
              not worse than the champion's by more than `tail_tolerance`, and at
              least `min_clusters` independent clusters were observed.
  reject otherwise. Rejections are valid results.

Evidence computed on labeled SYNTHETIC data stands in for missing real data and
can never change a champion: its decision is `pending-real-data`, and the rule's
outcome is recorded alongside. Simulation domains (market making) are evaluated
in simulation by definition, so their decisions are binding for the simulator.

Holdout discipline: one evaluation per (domain, champion, challenger, data); a
repeat is refused and names the earlier run. Every evaluation is counted, so the
number of challengers tried on the same holdout is part of each record.
"""

import hashlib
import importlib
import json
import math
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import numpy as np

from apex_mm.core import registry
from apex_mm.core.db import connect

EVIDENCE_KINDS = ("real", "synthetic", "simulation")
DEFAULT_RULE = {"alpha": 0.05, "bootstrap": 4000, "tail_quantile": 0.05, "tail_tolerance": 0.0,
                "min_clusters": 8, "seed": 20261127}
DOMAIN_MODULES = {"signals": "apex_mm.challenge.signals_domain",
                  "mm": "apex_mm.challenge.mm_domain",
                  "portfolio": "apex_mm.challenge.portfolio_domain"}
LEDGER = """
CREATE TABLE IF NOT EXISTS challenge_evaluations (
 domain TEXT NOT NULL, champion_sha256 TEXT NOT NULL, challenger_sha256 TEXT NOT NULL,
 data_sha256 TEXT NOT NULL, run_id TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY (domain, champion_sha256, challenger_sha256, data_sha256)
);
CREATE TABLE IF NOT EXISTS decisions (
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL, created_at TEXT NOT NULL, domain TEXT NOT NULL,
 champion TEXT NOT NULL, challenger TEXT NOT NULL, evidence TEXT NOT NULL,
 decision TEXT NOT NULL, rule_outcome TEXT NOT NULL, summary TEXT NOT NULL
);
"""
DECISIONS_HEADING = "## Champion/challenger decision records (generated)"


@dataclass
class Evidence:
    domain: str
    champion: str
    challenger: str
    metric: str
    unit: str                      # what one cluster is: "event_month" | "seed"
    kind: str                      # "real" | "synthetic" | "simulation"
    clusters: list[str]
    champion_values: list[float]
    challenger_values: list[float]
    costs: str
    breakdown: dict = field(default_factory=dict)   # descriptive sub-comparisons
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.kind not in EVIDENCE_KINDS:
            raise ValueError(f"evidence kind must be one of {EVIDENCE_KINDS}")
        if not (len(self.clusters) == len(self.champion_values) == len(self.challenger_values)):
            raise ValueError("paired evidence needs one cluster label per observation pair")
        values = [*self.champion_values, *self.challenger_values]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("paired evidence contains non-finite values")


@dataclass(frozen=True)
class Challenger:
    name: str
    description: str
    params: dict = field(default_factory=dict)


class Domain:
    """Adapter interface. Subclasses register with `@domain(name)`."""

    name = ""
    champions: ClassVar[dict[str, Challenger]] = {}
    challengers: ClassVar[dict[str, Challenger]] = {}

    def source(self, settings: dict, options: dict, db: Path) -> tuple[dict, dict]:
        """(source description, data snapshots) for the frozen holdout."""
        raise NotImplementedError

    def evaluate(self, settings: dict, champion: Challenger, challenger: Challenger,
                 source: dict, db: Path) -> Evidence:
        raise NotImplementedError


DOMAINS: dict[str, Domain] = {}


def domain(name: str) -> Callable[[type], type]:
    def register(cls):
        cls.name = name
        DOMAINS[name] = cls()
        return cls

    return register


def load_domain(name: str) -> Domain:
    if name not in DOMAIN_MODULES:
        raise ValueError(f"unknown domain {name!r} (choose from {', '.join(DOMAIN_MODULES)})")
    importlib.import_module(DOMAIN_MODULES[name])
    return DOMAINS[name]


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


# --- statistics ---------------------------------------------------------------------------

def cvar(values: np.ndarray, quantile: float) -> float:
    """Mean of the worst ceil(quantile * n) values (higher is better, so lower tail)."""
    x = np.sort(np.asarray(values, float))
    k = max(1, math.ceil(quantile * len(x)))
    return float(x[:k].mean())


def _cluster_index(clusters: list[str]) -> list[np.ndarray]:
    labels = sorted(set(clusters))
    position = {c: i for i, c in enumerate(labels)}
    members: list[list[int]] = [[] for _ in labels]
    for i, c in enumerate(clusters):
        members[position[c]].append(i)
    return [np.asarray(m, int) for m in members]


def decide(evidence: Evidence, rule: dict | None = None) -> dict:
    """Apply the adoption rule to paired evidence; pure and deterministic given the rule seed."""
    rule = {**DEFAULT_RULE, **(rule or {})}
    champion = np.asarray(evidence.champion_values, float)
    challenger = np.asarray(evidence.challenger_values, float)
    diff = challenger - champion
    groups = _cluster_index(evidence.clusters)
    n, g = len(diff), len(groups)
    q, alpha = float(rule["tail_quantile"]), float(rule["alpha"])
    out = {"n": n, "clusters": g, "unit": evidence.unit, "metric": evidence.metric,
           "champion_mean": None, "challenger_mean": None, "mean_diff": None,
           "ci_lo": None, "ci_hi": None, "p_underperform": None,
           "champion_cvar": None, "challenger_cvar": None, "tail_diff": None,
           "tail_ci_lo": None, "tail_ci_hi": None, "rule": rule, "reasons": []}
    if n == 0:
        out["rule_outcome"] = "reject"
        out["reasons"].append("no paired observations")
        return out
    out.update(champion_mean=float(champion.mean()), challenger_mean=float(challenger.mean()),
               mean_diff=float(diff.mean()), champion_cvar=cvar(champion, q),
               challenger_cvar=cvar(challenger, q))
    out["tail_diff"] = out["challenger_cvar"] - out["champion_cvar"]
    if g >= 2 and rule["bootstrap"]:
        rng = np.random.default_rng(int(rule["seed"]))
        draws = rng.integers(0, g, size=(int(rule["bootstrap"]), g))
        sums = np.array([diff[m].sum() for m in groups])
        counts = np.array([len(m) for m in groups], float)
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        tails = np.empty(len(draws))
        for b, row in enumerate(draws):
            index = np.concatenate([groups[i] for i in row])
            tails[b] = cvar(challenger[index], q) - cvar(champion[index], q)
        out.update(ci_lo=float(np.quantile(means, alpha / 2)),
                   ci_hi=float(np.quantile(means, 1 - alpha / 2)),
                   p_underperform=float(np.mean(means < 0)),
                   tail_ci_lo=float(np.quantile(tails, alpha / 2)),
                   tail_ci_hi=float(np.quantile(tails, 1 - alpha / 2)))
    if g < int(rule["min_clusters"]):
        out["reasons"].append(f"only {g} clusters (< {rule['min_clusters']})")
    if out["ci_lo"] is None or not out["ci_lo"] > 0:
        out["reasons"].append("CI of the paired mean difference does not lie above zero")
    if out["tail_diff"] < -float(rule["tail_tolerance"]):
        out["reasons"].append(f"worse tail: CVaR{q:g} difference {out['tail_diff']:+.6g}")
    out["rule_outcome"] = "reject" if out["reasons"] else "adopt"
    return out


# --- ledger, registry and decision records --------------------------------------------------

def _ledger(db: Path) -> None:
    with connect(db) as connection:
        connection.executescript(LEDGER)


def prior_evaluation(db: Path, keys: tuple[str, str, str, str]) -> str | None:
    _ledger(db)
    with connect(db) as connection:
        row = connection.execute(
            "SELECT run_id FROM challenge_evaluations WHERE domain=? AND champion_sha256=? AND "
            "challenger_sha256=? AND data_sha256=?", keys).fetchone()
    return row[0] if row else None


def tried(db: Path, domain_name: str, data_sha: str) -> dict:
    _ledger(db)
    with connect(db) as connection:
        rows = connection.execute(
            "SELECT challenger_sha256 FROM challenge_evaluations WHERE domain=? AND "
            "data_sha256=?", (domain_name, data_sha)).fetchall()
        everywhere = connection.execute(
            "SELECT count(*) FROM challenge_evaluations WHERE domain=?",
            (domain_name,)).fetchone()[0]
    return {"challengers_on_this_holdout": len({r[0] for r in rows}),
            "evaluations_in_domain": everywhere}


def final_decision(evidence_kind: str, rule_outcome: str) -> str:
    return "pending-real-data" if evidence_kind == "synthetic" else rule_outcome


def _fmt(value, digits=6) -> str:
    return "n/a" if value is None else f"{value:+.{digits}g}"


def render_record(record: dict) -> str:
    s = record["stats"]
    lines = [
        (f"### {record['created_at'][:10]} · {record['domain']} · {record['challenger']} vs "
        f"{record['champion']} → **{record['decision']}**"),
        "",
        (f"- Run `{record['run_id']}`; evidence **{record['evidence']}**; rule outcome "
        f"`{s['rule_outcome']}`; metric `{s['metric']}` per {s['unit']} ({record['costs']})."),
        (f"- n={s['n']} over {s['clusters']} clusters. Champion mean {_fmt(s['champion_mean'])}, "
        f"challenger {_fmt(s['challenger_mean'])}; paired difference {_fmt(s['mean_diff'])} "
        f"[{_fmt(s['ci_lo'])}, {_fmt(s['ci_hi'])}], P(underperform) "
        f"{'n/a' if s['p_underperform'] is None else format(s['p_underperform'], '.3f')}."),
        (f"- Tail CVaR{s['rule']['tail_quantile']:g}: champion {_fmt(s['champion_cvar'])}, "
        f"challenger {_fmt(s['challenger_cvar'])}, difference {_fmt(s['tail_diff'])} "
        f"[{_fmt(s['tail_ci_lo'])}, {_fmt(s['tail_ci_hi'])}]."),
        (f"- Challengers tried on this holdout: {record['tried']['challengers_on_this_holdout']}"
        f" (domain total {record['tried']['evaluations_in_domain']})."),
    ]
    if s["reasons"]:
        lines.append("- Reject reasons: " + "; ".join(s["reasons"]) + ".")
    if not record.get("baseline_is_champion", True):
        lines.append(f"- Baseline `{record['champion']}` is not the configured champion: this "
                     "record ranks layers and cannot change the champion by itself.")
    if record["evidence"] == "synthetic":
        lines.append("- SYNTHETIC evidence: validates the machinery only; the champion is "
                     "unchanged until a real holdout is evaluated.")
    return "\n".join(lines) + "\n"


def append_decision_file(path: Path, record: dict) -> None:
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else "# Decisions\n"
    if DECISIONS_HEADING not in text:
        text = text.rstrip("\n") + "\n\n" + DECISIONS_HEADING + "\n\n" + (
            "Written by `apex-mm challenge`; each entry is regenerated from its registry "
            "run, never typed by hand.\n")
    text = text.rstrip("\n") + "\n\n" + render_record(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def compute(settings: dict, domain_name: str, champion: str, challenger: str, source: dict,
            db: Path) -> tuple[Evidence, dict]:
    adapter = load_domain(domain_name)
    evidence = adapter.evaluate(settings[domain_name], adapter.champions[champion],
                                adapter.challengers[challenger], source, Path(db))
    return evidence, decide(evidence, settings.get("rule"))


def run_challenge(db: Path, settings: dict, domain_name: str, challenger: str,
                  options: dict | None = None, decisions_file: Path | None = None,
                  against: str | None = None) -> dict:
    """Evaluate `challenger` against the configured champion, or against `against`.

    `against` names another registered baseline (e.g. L1 against L0); the record
    says so, and only a comparison with the configured champion can change it.
    """
    db = Path(db)
    adapter = load_domain(domain_name)
    domain_settings = settings.get(domain_name)
    if domain_settings is None:
        raise ValueError(f"configuration has no section for domain {domain_name!r}")
    champion = against or domain_settings["champion"]
    if champion not in adapter.champions:
        raise ValueError(f"unknown {domain_name} champion {champion!r}")
    if challenger not in adapter.challengers:
        known = ", ".join(sorted(adapter.challengers)) or "none registered"
        raise ValueError(f"unknown {domain_name} challenger {challenger!r} (known: {known})")
    source, snapshots = adapter.source(domain_settings, options or {}, db)
    rule = {**DEFAULT_RULE, **settings.get("rule", {})}
    champion_sha = sha({"spec": asdict(adapter.champions[champion]), "domain": domain_settings,
                        "rule": rule})
    challenger_sha = sha(asdict(adapter.challengers[challenger]))
    data_sha = sha({k: v.get("sha256", v) if isinstance(v, dict) else v
                    for k, v in snapshots.items()})
    keys = (domain_name, champion_sha, challenger_sha, data_sha)
    earlier = prior_evaluation(db, keys)
    if earlier:
        raise ValueError(f"this challenger was already evaluated against this champion on this "
                         f"holdout in run {earlier}; a repeat evaluation is refused")
    run_id = uuid.uuid4().hex
    output = db.parent / "runs" / run_id / "challenge.json"
    config = {"domain": domain_name, "champion": champion, "challenger": challenger,
              "settings": {"rule": rule, domain_name: domain_settings}, "source": source,
              "champion_sha256": champion_sha, "challenger_sha256": challenger_sha,
              "data_sha256": data_sha}
    registry.start_run(db, f"challenge.{domain_name}", config, snapshots, [output], run_id)
    try:
        evidence, stats = compute(config["settings"], domain_name, champion, challenger,
                                  source, db)
        created = datetime.now(UTC).isoformat()
        with connect(db) as connection:
            connection.execute("INSERT INTO challenge_evaluations VALUES (?,?,?,?,?,?)",
                               (*keys, run_id, created))
        counts = tried(db, domain_name, data_sha)
        decision = final_decision(evidence.kind, stats["rule_outcome"])
        result = {"evidence": asdict(evidence), "stats": stats}
        digest = sha(result)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")
        record = {"run_id": run_id, "created_at": created, "domain": domain_name,
                  "champion": champion, "baseline_is_champion":
                  champion == domain_settings["champion"], "challenger": challenger, "evidence": evidence.kind,
                  "decision": decision, "costs": evidence.costs, "stats": stats,
                  "tried": counts}
        summary = {k: stats[k] for k in ("n", "clusters", "mean_diff", "ci_lo", "ci_hi",
                                         "p_underperform", "tail_diff", "rule_outcome",
                                         "reasons")}
        with connect(db) as connection:
            connection.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (uuid.uuid4().hex, run_id, created, domain_name, champion,
                                challenger, evidence.kind, decision, stats["rule_outcome"],
                                canonical(summary)))
        metrics = {"output_sha256": digest, "decision": decision,
                   "rule_outcome": stats["rule_outcome"], "evidence": evidence.kind,
                   "tried": counts, **{k: summary[k] for k in ("mean_diff", "ci_lo", "ci_hi")}}
        registry.finish_run(db, run_id, metrics)
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    if decisions_file is not None:
        append_decision_file(decisions_file, record)
    return {"run_id": run_id, "artifact": registry.portable(db, output), "record": record,
            "breakdown": evidence.breakdown}


def decisions(db: Path, domain_name: str | None = None) -> list[dict]:
    _ledger(db)
    query = "SELECT * FROM decisions" + (" WHERE domain=?" if domain_name else "")
    with connect(db) as connection:
        rows = connection.execute(query + " ORDER BY created_at",
                                  (domain_name,) if domain_name else ()).fetchall()
    return [dict(r) | {"summary": json.loads(r["summary"])} for r in rows]


def _reproduce_challenge(db: Path, run: dict) -> dict:
    config = run["config"]
    adapter = load_domain(config["domain"])
    if hasattr(adapter, "verify"):
        adapter.verify(run, Path(db))
    evidence, stats = compute(config["settings"], config["domain"], config["champion"],
                              config["challenger"], config["source"], db)
    if sha({"evidence": asdict(evidence), "stats": stats}) != run["metrics"]["output_sha256"]:
        raise ValueError("reproduced challenge differs from the saved run")
    return {"metrics": {k: run["metrics"][k] for k in ("output_sha256", "decision")}}


for _name in DOMAIN_MODULES:
    registry.REPRODUCERS[f"challenge.{_name}"] = _reproduce_challenge
