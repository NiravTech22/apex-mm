"""M5: alert dedupe, escalation, restart safety, channel failure, quiet hours, dry run.

Fixtures are SYNTHETIC. No test touches the network: channels use fake transports.
"""

import copy
import json
import logging
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from apex_mm.alerts.channels import ChannelError, EmailChannel, NtfyChannel, SlackChannel
from apex_mm.alerts.engine import daemon, in_quiet_hours, run_pass
from apex_mm.alerts.runner import alerts_pass, load_alert_config
from apex_mm.cli import app
from apex_mm.data import insider_store
from apex_mm.data.providers.edgar import DirectorySource
from apex_mm.signals.clusters import parse_as_of
from apex_mm.signals.pipeline import load_settings

ROOT = Path(__file__).parents[2]
EDGAR = ROOT / "tests" / "fixtures" / "synthetic" / "edgar"
CONFIG = load_alert_config(ROOT / "configs" / "alerts.yaml")
CONFIG["signals_config"] = str(ROOT / "configs" / "signals.yaml")
SIGNALS = load_settings(ROOT / "configs" / "signals.yaml")
AS_OF = parse_as_of("2026-03-31")
SINCE = date(2026, 1, 1)
DAYTIME = datetime(2026, 4, 1, 16, 0, tzinfo=UTC)  # noon in Toronto
NIGHT = datetime(2026, 4, 2, 4, 0, tzinfo=UTC)     # midnight in Toronto


class Recorder:
    def __init__(self, name="slack", push=True, failures=0):
        self.name, self.push, self.failures, self.sent, self.calls = name, push, failures, [], 0

    def check(self):
        return None

    def send(self, subject, text):
        self.calls += 1
        if self.failures:
            self.failures -= 1
            raise ChannelError("synthetic outage")
        self.sent.append((subject, text))


def db_with(tmp_path, *folders):
    db = tmp_path / "apex.sqlite"
    for folder in folders:
        insider_store.ingest(db, DirectorySource(EDGAR / folder).filings(SINCE))
    return db


def run(db, channels, dry_run=False, now=DAYTIME, config=CONFIG, sleeps=None, holdings=None):
    return run_pass(db, config, SIGNALS, AS_OF, dry_run=dry_run, channels=channels,
                    holdings=holdings, now=now,
                    sleep=(sleeps.append if sleeps is not None else lambda s: None))


def deliveries(db):
    with insider_store.open_store(db) as connection:
        return [dict(r) for r in connection.execute(
            "SELECT a.mode, a.kind, d.channel, d.status, d.attempts, d.last_error "
            "FROM alert_deliveries d JOIN alerts a ON a.id = d.alert_id ORDER BY a.id, d.channel")]


def test_fires_once_then_escalates_once(tmp_path):
    db = db_with(tmp_path, "submissions")
    out = Recorder("stdout", push=False)
    first = run(db, {"stdout": out})
    assert [f["kind"] for f in first["fired"]] == ["new"]
    assert run(db, {"stdout": out})["fired"] == []  # unchanged cluster never refires
    assert len(out.sent) == 1
    insider_store.ingest(db, DirectorySource(EDGAR / "extra").filings(SINCE))
    third = run(db, {"stdout": out})
    assert [f["kind"] for f in third["fired"]] == ["escalation"]
    assert "new members Kim Finley; new thresholds value>=1000000" in out.sent[1][1]
    assert run(db, {"stdout": out})["fired"] == []


def test_alert_content(tmp_path):
    db = db_with(tmp_path, "submissions")
    out = Recorder("stdout", push=False)
    run(db, {"stdout": out})
    subject, text = out.sent[0]
    assert subject == "[APEX insider alert] NEW cluster buy SYNW: 4 insiders, $934,000.00"
    for expected in (
        "Synthetic Widgets Corp (CIK 0009900001)",
        "Doe Alex (ceo, officer, director; Chief Executive Officer)",
        "Roe Blake (cfo, officer; Chief Financial Officer)",
        "trade 2026-03-02, accepted 2026-03-03T22:05:00Z: 10000 @ 25.00 = $250,000.00",
        ("Score 6.9707 = breadth 1.3333 + seniority 1.8667 + dollar_size 1.2794 + "
        "relative_size 0.4913 + opportunistic_share 2.0000 + liquidity 0.0000"),
        ("https://www.sec.gov/Archives/edgar/data/9900001/000999999926000008/"
        "0009999999-26-000008-index.htm"),
        "no order is placed",
    ):
        assert expected in text
    assert text.isascii()


def test_restart_safety_delivers_pending_without_refiring(tmp_path):
    db = db_with(tmp_path, "submissions")
    # Crash between recording and delivery: the channel is unavailable in that process.
    first = run(db, {"slack": Recorder()}, now=NIGHT,
                config=CONFIG | {"quiet_hours": {"start": "22:00", "end": "07:00",
                                                 "timezone": "America/Toronto"}})
    assert len(first["fired"]) == 1 and first["deliveries"]["deferred"] == 1
    restarted = Recorder()
    second = run(db, {"slack": restarted})  # a fresh process: state comes from SQLite
    assert second["fired"] == [] and second["deliveries"]["sent"] == 1
    assert len(restarted.sent) == 1


def test_channel_failure_is_recorded_and_retried(tmp_path):
    db = db_with(tmp_path, "submissions")
    flaky, sleeps = Recorder(failures=4), []
    first = run(db, {"slack": flaky}, sleeps=sleeps)
    assert first["deliveries"]["failed"] == 1
    assert sleeps == [2.0, 4.0]  # exponential backoff between three attempts
    (row,) = deliveries(db)
    assert (row["status"], row["attempts"], row["last_error"]) == ("failed", 3, "synthetic outage")
    second = run(db, {"slack": flaky})
    assert second["fired"] == [] and second["deliveries"]["sent"] == 1
    (row,) = deliveries(db)
    assert (row["status"], row["attempts"], row["last_error"]) == ("sent", 5, None)


def test_failures_are_abandoned_after_the_total_limit(tmp_path):
    db = db_with(tmp_path, "submissions")
    config = copy.deepcopy(CONFIG)
    config["retry"] = {"attempts": 2, "backoff_seconds": 0, "max_total_attempts": 4}
    dead = Recorder(failures=99)
    run(db, {"slack": dead}, config=config)
    assert run(db, {"slack": dead}, config=config)["deliveries"]["abandoned"] == 1
    assert run(db, {"slack": dead}, config=config)["deliveries"] == {
        "sent": 0, "failed": 0, "deferred": 0, "dry_run": 0, "abandoned": 0}
    assert dead.calls == 4


def test_quiet_hours_defer_push_but_not_stdout(tmp_path):
    db = db_with(tmp_path, "submissions")
    config = CONFIG | {"quiet_hours": {"start": "22:00", "end": "07:00",
                                       "timezone": "America/Toronto"}}
    slack, out = Recorder(), Recorder("stdout", push=False)
    night = run(db, {"slack": slack, "stdout": out}, now=NIGHT, config=config)
    assert night["deliveries"] == {"sent": 1, "failed": 0, "deferred": 1, "dry_run": 0,
                                   "abandoned": 0}
    assert slack.sent == [] and len(out.sent) == 1
    morning = run(db, {"slack": slack, "stdout": out}, now=DAYTIME, config=config)
    assert morning["deliveries"]["sent"] == 1 and len(slack.sent) == 1 and len(out.sent) == 1
    quiet = config["quiet_hours"]
    assert in_quiet_hours(quiet, NIGHT) and not in_quiet_hours(quiet, DAYTIME)
    assert in_quiet_hours({"start": "09:00", "end": "17:00", "timezone": "UTC"}, DAYTIME)


def test_dry_run_sends_nothing_and_keeps_live_state_separate(tmp_path):
    db = db_with(tmp_path, "submissions")
    slack, out = Recorder(), Recorder("stdout", push=False)
    dry = run(db, {"slack": slack, "stdout": out}, dry_run=True)
    assert dry["deliveries"]["dry_run"] == 2 and slack.calls == 0 and len(out.sent) == 1
    assert run(db, {"slack": slack}, dry_run=True)["fired"] == []
    live = run(db, {"slack": slack})
    assert len(live["fired"]) == 1 and len(slack.sent) == 1
    assert {(r["mode"], r["status"]) for r in deliveries(db)} == {
        ("dry_run", "dry_run"), ("live", "sent")}


def test_rule_filters(tmp_path):
    db = db_with(tmp_path, "submissions")
    rule = CONFIG["rules"][0]

    def fired(**changes):
        config = CONFIG | {"rules": [rule | changes]}
        return run(tmp_db(), {}, config=config)["fired"]

    counter = iter(range(100))

    def tmp_db():
        target = tmp_path / f"copy{next(counter)}.sqlite"
        target.write_bytes(db.read_bytes())
        return target

    assert len(fired()) == 1
    assert fired(watchlist=["OTHER"]) == []
    assert len(fired(watchlist=["synw"])) == 1
    assert fired(min_insiders=5) == []
    assert len(fired(opportunistic_only=True)) == 1  # every fixture insider is opportunistic
    assert fired(require_ceo_cfo=True, min_insiders=1, min_value=0, watchlist=["SYNB"]) == []
    assert len(fired(require_ceo_cfo=False, min_insiders=1, min_value=0,
                     watchlist=["SYNB"])) == 1


def test_holdings_selling_is_informational(tmp_path):
    db = db_with(tmp_path, "submissions")
    holdings = tmp_path / "synthetic_holdings.csv"
    holdings.write_text("symbol,quantity,cost_basis,currency,account_type\nSYNW,10,250,USD,TFSA\n",
                        encoding="utf-8")
    config = CONFIG | {"rules": [{"name": "held-name-selling", "type": "holdings_selling",
                                  "window_days": 30, "min_value": 100000}]}
    out = Recorder("stdout", push=False)
    result = run(db, {"stdout": out}, config=config, holdings=holdings)
    assert [f["rule"] for f in result["fired"]] == ["held-name-selling"]
    subject, text = out.sent[0]
    assert subject.startswith("[APEX informational] NEW insider selling of held name SYNW")
    assert "Moe Drew (10b5-1 plan): trade 2026-03-12" in text
    assert "5000 @ 26.10 = $130,500.00" in text
    assert run(db, {"stdout": out}, config=config, holdings=holdings)["fired"] == []
    assert run(db, {"stdout": out}, config=config)["fired"] == []  # no holdings, no rule


def test_channels_read_env_and_hide_secrets():
    env = {"APEX_SLACK_WEBHOOK_URL": "https://hooks.example.org/secret-token"}
    posts = []

    class Response:
        status_code = 500

    slack = SlackChannel(env, post=lambda url, **kw: posts.append((url, kw)) or Response())
    with pytest.raises(ChannelError) as info:
        slack.send("subject", "text")
    assert "secret-token" not in str(info.value) and posts[0][1]["json"] == {"text": "text"}
    with pytest.raises(ChannelError, match="APEX_NTFY_URL"):
        NtfyChannel({}).check()
    with pytest.raises(ChannelError, match="https"):
        NtfyChannel({"APEX_NTFY_URL": "http://ntfy.example.org/t"}).check()

    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            self.host, self.port = host, port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            sent.append("tls")

        def login(self, user, password):
            sent.append(("login", user))

        def send_message(self, message):
            sent.append(message["To"])

    email_env = {"APEX_SMTP_HOST": "smtp.example.org", "APEX_SMTP_USER": "u",
                 "APEX_SMTP_PASSWORD": "p", "APEX_ALERT_EMAIL_FROM": "from@example.org",
                 "APEX_ALERT_EMAIL_TO": "to@example.org"}
    EmailChannel(email_env, smtp_factory=FakeSMTP).send("s", "t")
    assert sent == ["tls", ("login", "u"), "to@example.org"]


def test_daemon_heartbeat_and_backoff(caplog):
    outcomes = iter([RuntimeError("feed down"), RuntimeError("feed down"), None])
    sleeps = []

    def pass_once():
        outcome = next(outcomes)
        if outcome:
            raise outcome
        return {"fired": [], "deliveries": {}}

    with caplog.at_level(logging.INFO, logger="apex_mm.alerts"):
        assert daemon(pass_once, 900, max_passes=3, sleep=sleeps.append) == 3
    assert sleeps == [1800, 3600]  # doubled, capped at one hour; no sleep after last pass
    messages = [r.getMessage() for r in caplog.records]
    assert sum("heartbeat" in m for m in messages) == 3
    assert "status=error" in messages[0] and "status=ok" in messages[2]


def test_alerts_pass_records_registry_runs(tmp_path):
    db = tmp_path / "apex.sqlite"
    result = alerts_pass(db, CONFIG, AS_OF, dry_run=True, channels={},
                         source=DirectorySource(EDGAR / "submissions"), now=DAYTIME)
    assert len(result["fired"]) == 1
    with insider_store.open_store(db) as connection:
        kinds = [r[0] for r in connection.execute("SELECT kind FROM runs ORDER BY created_at")]
    assert sorted(kinds) == ["alerts.run", "edgar.ingest"]


def test_cli_gate_sequence(tmp_path):
    db = str(tmp_path / "apex.sqlite")
    runner = CliRunner()
    base = ["alerts", "run", "--dry-run", "--as-of", "2026-03-31", "--db", db,
            "--config", str(ROOT / "configs" / "alerts.yaml")]

    def stdout_of(*extra):
        result = runner.invoke(app, base + list(extra))
        assert result.exit_code == 0, result.output
        return result.stdout

    first = stdout_of("--from-dir", str(EDGAR / "submissions"))
    assert first.count("[APEX insider alert]") == 1 and "NEW cluster buy SYNW" in first
    assert stdout_of() == ""
    third = stdout_of("--from-dir", str(EDGAR / "extra"))
    assert third.count("[APEX insider alert]") == 1 and "ESCALATION" in third
    summary = json.loads(runner.invoke(app, base).stderr.strip().splitlines()[-1])
    assert summary["fired"] == 0
