"""Typed views of Kalshi API payloads. Money and sizes are exact `Decimal` values.

Kalshi books list bids only. A resting NO bid at price p is an offer to sell YES at
1 - p, so every quantity this engine can *buy* is derived from the opposite side's bids.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

ONE = Decimal(1)


def dec(value) -> Decimal | None:
    return None if value is None or value == "" else Decimal(str(value))


def when(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


@dataclass(frozen=True)
class Level:
    price: Decimal  # dollars paid per contract
    size: Decimal  # contracts available


@dataclass(frozen=True)
class Book:
    """Prices at which each side can be bought, cheapest first."""

    yes: tuple[Level, ...] = ()
    no: tuple[Level, ...] = ()

    @classmethod
    def from_bids(cls, yes_bids, no_bids) -> "Book":
        def asks(bids):
            levels = [Level(ONE - dec(p), dec(s)) for p, s in bids or ()]
            return tuple(sorted((x for x in levels if 0 < x.price < 1 and x.size > 0),
                                key=lambda x: x.price))

        return cls(yes=asks(no_bids), no=asks(yes_bids))

    @classmethod
    def from_api(cls, payload: dict) -> "Book":
        raw = payload["orderbook_fp"]
        return cls.from_bids(raw["yes_dollars"], raw["no_dollars"])

    @property
    def yes_bid(self) -> Decimal | None:
        return ONE - self.no[0].price if self.no else None

    @property
    def yes_ask(self) -> Decimal | None:
        return self.yes[0].price if self.yes else None


@dataclass(frozen=True)
class Market:
    ticker: str
    event_ticker: str
    status: str
    market_type: str
    label: str
    rules: str
    strike_type: str
    floor: Decimal | None
    cap: Decimal | None
    subject: str  # identifies who/what a structured strike refers to
    open_time: datetime | None
    close_time: datetime | None
    payout_time: datetime | None
    can_close_early: bool
    result: str
    bounded: bool
    top: Book

    @classmethod
    def from_api(cls, raw: dict) -> "Market":
        def side(price, size):
            price, size = dec(raw.get(price)), dec(raw.get(size))
            return [(price, size)] if price and size else []

        # Only the displayed YES bid and YES ask carry sizes; a YES ask is a NO bid at 1 - ask.
        no_bids = [(ONE - p, s) for p, s in side("yes_ask_dollars", "yes_ask_size_fp")]
        custom = raw.get("custom_strike")
        return cls(
            ticker=raw["ticker"],
            event_ticker=raw["event_ticker"],
            status=raw.get("status", ""),
            market_type=raw.get("market_type", ""),
            label=raw.get("yes_sub_title") or raw["ticker"],
            rules=raw.get("rules_primary") or "",
            strike_type=raw.get("strike_type") or "",
            floor=dec(raw.get("floor_strike")),
            cap=dec(raw.get("cap_strike")),
            subject=json.dumps([custom, raw.get("primary_participant_key")], sort_keys=True),
            open_time=when(raw.get("open_time")),
            close_time=when(raw.get("close_time")),
            payout_time=when(raw.get("expected_expiration_time")) or when(raw.get("close_time")),
            can_close_early=bool(raw.get("can_close_early")),
            result=raw.get("result") or "",
            bounded=(raw.get("settlement_bounds_type") or "default") != "default",
            top=Book.from_bids(side("yes_bid_dollars", "yes_bid_size_fp"), no_bids),
        )

    @property
    def usable(self) -> bool:
        """Only plain $0/$1 contracts that are trading right now have a known payoff."""
        return self.market_type == "binary" and self.status == "active" and not self.bounded


@dataclass(frozen=True)
class Event:
    ticker: str
    series: str
    title: str
    collateral: str  # MECNET, DIRECNET or ""
    fee_type_override: str | None
    fee_multiplier_override: float | None
    markets: tuple[Market, ...]

    @classmethod
    def from_api(cls, raw: dict) -> "Event":
        return cls(
            ticker=raw["event_ticker"],
            series=raw["series_ticker"],
            title=raw.get("title", ""),
            collateral=raw.get("collateral_return_type") or "",
            fee_type_override=raw.get("fee_type_override"),
            fee_multiplier_override=raw.get("fee_multiplier_override"),
            markets=tuple(Market.from_api(m) for m in raw.get("markets") or ()),
        )
