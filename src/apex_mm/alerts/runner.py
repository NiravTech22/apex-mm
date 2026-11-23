"""One registry-recorded alerts pass: optional ingest, then detect and fire."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from apex_mm.alerts.engine import run_pass
from apex_mm.core import registry
from apex_mm.core.config import load_config
from apex_mm.data import insider_store
from apex_mm.signals.pipeline import load_settings, run_ingest


def load_alert_config(path: Path) -> dict:
    config = load_config(path)
    if not isinstance(config.get("rules"), list):
        raise TypeError("alert configuration needs a rules list (see configs/alerts.yaml)")
    return config


def alerts_pass(db: Path, config: dict, as_of: datetime | None, *, dry_run: bool,
                channels: dict, source=None, holdings: Path | None = None,
                now: datetime | None = None, sleep=None) -> dict:
    now = now or datetime.now(UTC)
    moment = as_of or now
    ingested = None
    if source is not None:
        since = (moment - timedelta(days=max(
            [r.get("window_days", 30) for r in config["rules"]] + [30]) + 5)).date()
        ingested = run_ingest(db, source, min(since, date.today()),
                              {"source": source.name, "trigger": "alerts"})["run_id"]
    signal_settings = load_settings(Path(config.get("signals_config", "configs/signals.yaml")))
    run_config = {"as_of": moment.isoformat(), "dry_run": dry_run, "config": config,
                  "channels": sorted(channels), "ingest_run": ingested,
                  "holdings": None if holdings is None else Path(holdings).name}
    snapshots = {"insider_store": {"sha256": insider_store.content_hash(db)}}
    run_id = registry.start_run(db, "alerts.run", run_config, snapshots)
    try:
        kwargs = {"sleep": sleep} if sleep is not None else {}
        result = run_pass(db, config, signal_settings, moment, dry_run=dry_run,
                          channels=channels, holdings=holdings, now=now, **kwargs)
        registry.finish_run(db, run_id, {"fired": len(result["fired"]),
                                         "deliveries": result["deliveries"]})
    except Exception as exc:
        registry.fail_run(db, run_id, f"{type(exc).__name__}: {exc}")
        raise
    return {"run_id": run_id, **result}
