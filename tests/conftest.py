"""
Shared pytest fixtures for the crypto bot test suite.

All tests use SimulationClock with a fixed timestamp so results are
deterministic regardless of when the tests run.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.config import BotConfig
from app.core.clock import SimulationClock
from app.core.db import init_db

# Fixed test timestamp — 2026-01-15 12:00:00 UTC
FIXED_NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)

# BTC price used across tests
BTC_PRICE = 75_500.0
ETH_PRICE = 2_800.0
SOL_PRICE = 180.0


@pytest.fixture
def clock() -> SimulationClock:
    """Simulation clock pinned to FIXED_NOW."""
    return SimulationClock(start=FIXED_NOW)


@pytest.fixture
def config(tmp_path) -> BotConfig:
    """
    BotConfig with test-safe values.

    Uses a temp env file so tests don't depend on the real .env.
    """
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "BOT_MODE=paper\n"
        "PAPER_STARTING_BALANCE_GBP=500\n"
        "PAPER_FEE_RATE=0.0026\n"
        "PAPER_SLIPPAGE_BPS=15.0\n"
        "CORE_ALLOCATION_PCT=0.70\n"
        "CORE_MAX_TRADE_PCT=0.08\n"
        "CORE_MIN_TRADE_GBP=10.0\n"
        "CORE_MAX_TRADE_GBP=50.0\n"
        "EXIT_STOP_LOSS_PCT=0.04\n"
        "EXIT_TAKE_PROFIT_PCT=0.08\n"
        "EXIT_TRAILING_STOP_PCT=0.03\n"
        "EXIT_TRAILING_ARM_PCT=0.03\n"
        "EXIT_MAX_HOLD_HOURS=72\n"
        "SIGNAL_SOURCE=manual\n"
        "KILL_SWITCH=false\n"
    )
    return BotConfig(_env_file=str(env_file))


@pytest.fixture
def db() -> sqlite3.Connection:
    """In-memory SQLite database with full schema."""
    conn = init_db(db_path=Path(":memory:"))
    yield conn
    conn.close()


@pytest.fixture
def signals_file(tmp_path) -> Path:
    """Temporary signals JSON file with one pending BTC buy."""
    path = tmp_path / "manual_signals.json"
    path.write_text(json.dumps({
        "pending": [
            {
                "symbol": "BTC/GBP",
                "side": "buy",
                "confidence": 0.75,
                "reason": "Test signal",
            }
        ],
        "processed": [],
    }))
    return path
