"""Delivery channels. Credentials and endpoints come from environment variables only."""

import os
import smtplib
from collections.abc import Callable
from email.message import EmailMessage
from urllib.parse import urlparse

import requests


class ChannelError(RuntimeError):
    pass


def _env(name: str, environ) -> str:
    value = (environ.get(name) or "").strip()
    if not value:
        raise ChannelError(f"environment variable {name} is not set")
    return value


class StdoutChannel:
    name = "stdout"
    push = False  # local output; not subject to quiet hours

    def __init__(self, echo: Callable[[str], None] = print):
        self.echo = echo

    def check(self) -> None:
        return None

    def send(self, subject: str, text: str) -> None:
        self.echo(text)


class EmailChannel:
    name = "email"
    push = True
    VARS = ("APEX_SMTP_HOST", "APEX_SMTP_USER", "APEX_SMTP_PASSWORD", "APEX_ALERT_EMAIL_FROM",
            "APEX_ALERT_EMAIL_TO")

    def __init__(self, environ=os.environ, smtp_factory=smtplib.SMTP):
        self.environ, self.smtp_factory = environ, smtp_factory

    def check(self) -> None:
        for name in self.VARS:
            _env(name, self.environ)

    def send(self, subject: str, text: str) -> None:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = _env("APEX_ALERT_EMAIL_FROM", self.environ)
        message["To"] = _env("APEX_ALERT_EMAIL_TO", self.environ)
        message.set_content(text)
        port = int(self.environ.get("APEX_SMTP_PORT") or 587)
        try:
            with self.smtp_factory(_env("APEX_SMTP_HOST", self.environ), port, timeout=30) as smtp:
                smtp.starttls()
                smtp.login(_env("APEX_SMTP_USER", self.environ),
                           _env("APEX_SMTP_PASSWORD", self.environ))
                smtp.send_message(message)
        except (OSError, smtplib.SMTPException) as exc:
            raise ChannelError(f"SMTP delivery failed: {type(exc).__name__}") from None


class _HttpChannel:
    push = True
    VAR = ""

    def __init__(self, environ=os.environ, post=requests.post):
        self.environ, self.post = environ, post

    def _url(self) -> str:
        url = _env(self.VAR, self.environ)
        if urlparse(url).scheme != "https":
            raise ChannelError(f"{self.VAR} must be an https URL")
        return url

    def check(self) -> None:
        self._url()

    def _deliver(self, **kwargs) -> None:
        try:
            response = self.post(self._url(), timeout=20, allow_redirects=False, **kwargs)
        except requests.RequestException as exc:
            raise ChannelError(f"{self.name} request failed: {type(exc).__name__}") from None
        if not 200 <= response.status_code < 300:
            # Never echo the URL: webhook URLs are secrets.
            raise ChannelError(f"{self.name} returned HTTP {response.status_code}")


class SlackChannel(_HttpChannel):
    name = "slack"
    VAR = "APEX_SLACK_WEBHOOK_URL"

    def send(self, subject: str, text: str) -> None:
        self._deliver(json={"text": text})


class NtfyChannel(_HttpChannel):
    name = "ntfy"
    VAR = "APEX_NTFY_URL"

    def send(self, subject: str, text: str) -> None:
        headers = {"Title": subject[:200], "Tags": "chart_with_upwards_trend"}
        token = (self.environ.get("APEX_NTFY_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._deliver(data=text.encode("utf-8"), headers=headers)


FACTORIES = {"stdout": StdoutChannel, "email": EmailChannel, "slack": SlackChannel,
             "ntfy": NtfyChannel}


def build_channels(config: dict, echo: Callable[[str], None]) -> dict:
    channels = {}
    for name, options in (config.get("channels") or {}).items():
        if name not in FACTORIES:
            raise ValueError(f"unknown alert channel: {name}")
        if (options or {}).get("enabled"):
            channels[name] = StdoutChannel(echo) if name == "stdout" else FACTORIES[name]()
    return channels
