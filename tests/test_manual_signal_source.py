"""
Tests for ManualSignalSource.

Verifies:
  - Loads signals from a JSON file correctly
  - Returns correct TradeSignal objects with all expected fields
  - Does not return the same signal twice (consumed on first read)
  - Returns empty list if file is empty
  - Returns empty list if file is missing
  - Handles legacy flat-array format (auto-migrates)
  - Skips malformed signal entries without crashing
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import BotConfig
from app.signals.manual_signal_source import ManualSignalSource
from tests.conftest import FIXED_NOW


@pytest.fixture
def source(config, clock, tmp_path):
    """ManualSignalSource pointing at a temp directory."""
    signals_path = tmp_path / "signals.json"
    config.manual_signals_file = str(signals_path)
    return ManualSignalSource(config, clock), signals_path


def _write_signals(path: Path, pending: list) -> None:
    path.write_text(json.dumps({"pending": pending, "processed": []}))


def _write_flat(path: Path, signals: list) -> None:
    """Write signals in legacy flat-array format."""
    path.write_text(json.dumps(signals))


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_loads_single_signal(source):
    src, path = source
    _write_signals(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75, "reason": "Test"}])

    signals = await src.get_signals()

    assert len(signals) == 1
    s = signals[0]
    assert s.symbol == "BTC/GBP"
    assert s.side == "buy"
    assert s.confidence == 0.75
    assert s.reason == "Test"
    assert s.source == "manual"
    assert s.asset == "BTC"


@pytest.mark.asyncio
async def test_loads_multiple_signals(source):
    src, path = source
    _write_signals(path, [
        {"symbol": "BTC/GBP", "side": "buy", "confidence": 0.8},
        {"symbol": "ETH/GBP", "side": "sell", "confidence": 0.6},
    ])

    signals = await src.get_signals()
    assert len(signals) == 2
    symbols = {s.symbol for s in signals}
    assert symbols == {"BTC/GBP", "ETH/GBP"}


@pytest.mark.asyncio
async def test_signal_timestamp_from_clock(source, clock):
    src, path = source
    _write_signals(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75}])

    signals = await src.get_signals()
    assert signals[0].timestamp == clock.now()


@pytest.mark.asyncio
async def test_signal_has_uuid(source):
    src, path = source
    _write_signals(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75}])

    signals = await src.get_signals()
    assert signals[0].signal_id is not None
    assert len(signals[0].signal_id) == 36  # UUID4 format


# --------------------------------------------------------------------------- #
# Consume-on-read (no duplicate signals)
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_signal_not_returned_twice(source):
    """Signal consumed on first read — second call returns empty list."""
    src, path = source
    _write_signals(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75}])

    first = await src.get_signals()
    second = await src.get_signals()

    assert len(first) == 1
    assert len(second) == 0


@pytest.mark.asyncio
async def test_consumed_signals_moved_to_processed(source):
    """After reading, pending list is empty and processed list has entries."""
    src, path = source
    _write_signals(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75}])

    await src.get_signals()

    data = json.loads(path.read_text())
    assert data["pending"] == []
    assert len(data["processed"]) == 1


@pytest.mark.asyncio
async def test_new_signal_added_after_consume_is_picked_up(source):
    """Adding a new signal after first read should be returned next call."""
    src, path = source
    _write_signals(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75}])

    await src.get_signals()

    # Add a new signal
    _write_signals(path, [{"symbol": "ETH/GBP", "side": "buy", "confidence": 0.6}])
    second = await src.get_signals()

    assert len(second) == 1
    assert second[0].symbol == "ETH/GBP"


# --------------------------------------------------------------------------- #
# Empty / missing file
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_returns_empty_if_file_missing(source):
    src, path = source
    # Don't create the file
    signals = await src.get_signals()
    assert signals == []


@pytest.mark.asyncio
async def test_returns_empty_if_pending_is_empty(source):
    src, path = source
    _write_signals(path, [])
    signals = await src.get_signals()
    assert signals == []


@pytest.mark.asyncio
async def test_returns_empty_for_empty_json_file(source):
    src, path = source
    path.write_text("{}")
    signals = await src.get_signals()
    assert signals == []


# --------------------------------------------------------------------------- #
# Format handling
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_accepts_legacy_flat_array_format(source):
    """Legacy format (plain list) should be accepted and migrated."""
    src, path = source
    _write_flat(path, [{"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75}])

    signals = await src.get_signals()
    assert len(signals) == 1
    assert signals[0].symbol == "BTC/GBP"


@pytest.mark.asyncio
async def test_malformed_json_returns_empty(source):
    """Corrupted JSON file returns empty list without crashing."""
    src, path = source
    path.write_text("{not: valid json!!!")
    signals = await src.get_signals()
    assert signals == []


@pytest.mark.asyncio
async def test_skips_invalid_signal_entries(source):
    """Malformed individual entries are skipped; valid ones still returned."""
    src, path = source
    _write_signals(path, [
        {"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75},
        {"symbol": "INVALID", "side": "buy", "confidence": 2.0},   # confidence > 1.0
        {"symbol": "ETH/GBP", "side": "buy", "confidence": 0.6},
    ])

    signals = await src.get_signals()
    # The middle entry has confidence > 1.0 which fails validation — skipped
    symbols = [s.symbol for s in signals]
    assert "BTC/GBP" in symbols
    assert "ETH/GBP" in symbols
