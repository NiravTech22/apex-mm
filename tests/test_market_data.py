"""Recorder, store, verification and book rebuild. SYNTHETIC messages; never the network."""

import zlib
from decimal import Decimal

import pytest

from apex_mm.market import tape
from apex_mm.market.book import ChecksumError, LevelBook
from apex_mm.market.kraken import Recorder, exchange_ns, parse
from apex_mm.market.store import files, metadata
from apex_mm.market.synthetic import START_NS, synthetic_messages, write_synthetic

DAY = "2026-01-01"


def paths(root, end=DAY):
    return files(root, "kraken", "BTC/USD", DAY, end)


def test_checksum_uses_exact_digits_and_top_ten():
    book = LevelBook(10)
    asks = {Decimal(f"{100 + i}.50"): Decimal("0.00100000") for i in range(10)}
    bids = {Decimal(f"{99 - i}.50"): Decimal("2.00000000") for i in range(10)}
    book.load(bids, asks)
    text = "".join(f"{100 + i}50100000" for i in range(10)) + "".join(
        f"{99 - i}50200000000" for i in range(10))
    assert book.checksum() == zlib.crc32(text.encode())
    book.apply([(Decimal("99.50"), Decimal("1.00000000"))], [])
    with pytest.raises(ChecksumError):
        book.verify(zlib.crc32(text.encode()))


def test_timestamps_keep_nanoseconds():
    assert exchange_ns("2026-01-01T00:00:00.123456789Z") == START_NS + 123456789
    assert exchange_ns("2026-01-01T00:00:00Z") == START_NS


def test_numbers_are_parsed_exactly():
    assert parse('{"p": 47504.10}')["p"].as_tuple().digits == (4, 7, 5, 0, 4, 1, 0)


def test_synthetic_recording_round_trips_and_verifies(tmp_path):
    recorder = write_synthetic(tmp_path, 3, 30)
    report = tape.verify(paths(tmp_path))
    assert report["ok"] and report["gaps"] == 0 and report["synthetic"] is True
    assert report["checksums"] == recorder.counts["book_messages"]
    assert report["trades"] == recorder.counts["trades"] > 0
    assert metadata(paths(tmp_path)[0])["synthetic"] is True


def test_recording_is_deterministic(tmp_path):
    for name in "ab":
        write_synthetic(tmp_path / name, 3, 10)
    assert tape.file_hash(paths(tmp_path / "a")) == tape.file_hash(paths(tmp_path / "b"))


def test_corrupt_book_message_becomes_a_gap_and_nothing_is_filled(tmp_path):
    messages = list(synthetic_messages(5, 40))
    bad = next(i for i, (_, m) in enumerate(messages) if i > 200 and m["channel"] == "book")
    messages[bad][1]["data"][0]["checksum"] += 1
    recorder = Recorder(tmp_path, "BTC/USD", "s", synthetic=True)
    actions = [recorder.message(message, now) for now, message in messages]
    recorder.close(messages[-1][0])
    assert [i for i, action in enumerate(actions) if action == "resync"] == [bad]
    assert recorder.counts["checksum_failures"] == 1 and recorder.counts["gaps"] == 1
    # Without a new snapshot nothing after the gap is stored as book data.
    report = tape.verify(paths(tmp_path))
    assert report["gap_rows"] == 1 and report["gaps"] == 1
    assert report["checksums"] == recorder.counts["book_messages"] < bad


def test_resync_recovers_and_windows_skip_the_gap(tmp_path):
    first = list(synthetic_messages(5, 100))
    second = list(synthetic_messages(6, 100, start_ns=first[-1][0] + 7 * 10**9))
    recorder = Recorder(tmp_path, "BTC/USD", "s", synthetic=True)
    for now, message in first:
        recorder.message(message, now)
    recorder.gap("disconnected: test", first[-1][0])
    for now, message in second:
        recorder.message(message, now)
    recorder.close(second[-1][0])
    meta, columns, notes = tape.load(paths(tmp_path))
    report, windows = tape.walk(meta, columns, notes, 20)
    assert report["checksum_failures"] == 0
    gap = first[-1][0]
    assert report["gap_list"][0]["seconds"] == pytest.approx(7, abs=0.5)
    assert len(windows) >= 6
    assert not [w for w in windows if w.start_ns <= gap < w.end_ns]


def test_missed_trade_id_is_marked(tmp_path):
    seen = []

    def drop(i, message):
        if message["channel"] == "trade":
            seen.append(i)
            if len(seen) == 5:
                return None
        return message

    recorder = write_synthetic(tmp_path, 3, 30, mutate=drop)
    assert recorder.counts["gaps"] == 1
    meta, columns, notes = tape.load(paths(tmp_path))
    report, _ = tape.walk(meta, columns, notes)
    assert report["missed_trade_ids"] == 1
    assert report["gap_list"][0]["reason"].startswith("missed trades")


def test_missing_file_is_detected(tmp_path):
    messages = list(synthetic_messages(3, 40))
    recorder = Recorder(tmp_path, "BTC/USD", "s", flush_rows=200, synthetic=True)
    for now, message in messages:
        recorder.message(message, now)
    recorder.close(messages[-1][0])
    parts = paths(tmp_path)
    assert len(parts) > 3
    assert tape.verify(parts)["ok"]
    broken = tape.verify(parts[:1] + parts[2:])
    assert broken["sequence_breaks"] == 1 and not broken["ok"]


def test_rebuilt_windows_match_the_live_book(tmp_path):
    """The book at each window start equals the recorder's own book at that moment."""
    messages = list(synthetic_messages(9, 50))
    recorder = Recorder(tmp_path, "BTC/USD", "s", synthetic=True)
    books = {}
    for now, message in messages:
        recorder.message(message, now)
        if message["channel"] == "book":
            books[now] = (dict(recorder.book.bids), dict(recorder.book.asks))
    recorder.close(messages[-1][0])
    _, windows = tape.walk(*tape.load(paths(tmp_path)), 10)
    assert windows
    for w in windows:
        bids, asks = books[w.start_ns]
        assert w.bids == {int(p * 10): int(q * 10**8) for p, q in bids.items()}
        assert w.asks == {int(p * 10): int(q * 10**8) for p, q in asks.items()}


def test_fitted_intensity_recovers_known_arrivals():
    import numpy as np

    from apex_mm.market.calibrate import arrival_rate, fit_intensity, intensity_check

    rng = np.random.default_rng(3)
    # 60% of orders stop at the touch, as on the recorded book; the rest reach further.
    depths = np.where(rng.random(200_000) < 0.6, 0.5, 1 + rng.exponential(40, 200_000))
    fit = fit_intensity(depths, 100_000)
    assert fit["k"] == pytest.approx(1 / 40, rel=0.02)
    assert fit["touch"] == 1  # one order a second per side
    assert arrival_rate(fit, 41) == pytest.approx(0.4 * np.exp(-1), rel=0.03)
    # Half the period with half the orders is the same rate, however far the quote.
    for row in intensity_check(fit, depths[::2], 50_000):
        noise = 4 / np.sqrt(row["observed_per_side_per_second"] * 100_000)
        assert row["fitted"] == pytest.approx(row["observed_per_side_per_second"], rel=0.02 + noise)


def test_fill_probability_limits():
    import math

    from apex_mm.market.calibrate import FILL_MODELS, fill_probability

    fit = {"A": 0.4, "k": 0.03, "d0": 0.5, "touch": 0.5}
    p = {m: [fill_probability(m, fit, 50, d, 30) for d in (0, 1, 20, 100, 1000)]
         for m in FILL_MODELS}
    for values in p.values():
        assert values == sorted(values, reverse=True) and 0 <= values[-1] < 0.01
    assert all(e >= max(a, t) for e, a, t in zip(p["either"], p["arrival"], p["touch"], strict=True))
    # Reflection principle: P(touch) = 2 N(-d / (sigma sqrt(T))).
    z = 100 / (50 * math.sqrt(30))
    assert p["touch"][3] == pytest.approx(2 * 0.5 * math.erfc(z / math.sqrt(2)))
