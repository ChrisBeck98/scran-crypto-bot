"""
Tests for BacktestScheduler.

All tests use mocked dates and a disabled notifier — no actual
backtest runs are triggered.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.backtesting.scheduler import BacktestScheduler, _QUIET_HOUR_START, _QUIET_HOUR_END


def _make_scheduler(
    enabled: bool = True,
    frequency: str = "quarterly",
    optimise: bool = True,
    lookback_days: int = 730,
    notify: bool = False,
) -> BacktestScheduler:
    """Create a BacktestScheduler with a mock config."""
    config = MagicMock()
    config.backtest_schedule_enabled = enabled
    config.backtest_schedule_frequency = frequency
    config.backtest_schedule_optimise = optimise
    config.backtest_schedule_lookback_days = lookback_days
    config.backtest_schedule_symbol = "BTC/GBP"
    config.backtest_schedule_notify = notify
    config.technical_ema_fast = 12
    config.technical_ema_slow = 26
    config.technical_rsi_oversold = 35.0
    config.technical_rsi_overbought = 65.0
    config.exit_stop_loss_pct = 0.04
    config.exit_take_profit_pct = 0.08
    scheduler = BacktestScheduler.__new__(BacktestScheduler)
    scheduler._config = config
    scheduler._last_run_date = None
    scheduler._running = False
    return scheduler


# --------------------------------------------------------------------------- #
# Quiet window
# --------------------------------------------------------------------------- #

def test_in_quiet_window():
    s = _make_scheduler()
    in_window = datetime(2026, 1, 1, _QUIET_HOUR_START, 30, 0, tzinfo=timezone.utc)
    assert s._is_in_quiet_window(in_window) is True


def test_outside_quiet_window():
    s = _make_scheduler()
    outside = datetime(2026, 1, 1, 14, 0, 0, tzinfo=timezone.utc)
    assert s._is_in_quiet_window(outside) is False


def test_exactly_at_quiet_window_start():
    s = _make_scheduler()
    at_start = datetime(2026, 1, 1, _QUIET_HOUR_START, 0, 0, tzinfo=timezone.utc)
    assert s._is_in_quiet_window(at_start) is True


def test_exactly_at_quiet_window_end():
    s = _make_scheduler()
    at_end = datetime(2026, 1, 1, _QUIET_HOUR_END, 0, 0, tzinfo=timezone.utc)
    assert s._is_in_quiet_window(at_end) is False


# --------------------------------------------------------------------------- #
# Schedule logic — quarterly
# --------------------------------------------------------------------------- #

def test_quarterly_due_on_quarter_start():
    s = _make_scheduler(frequency="quarterly")
    assert s._is_run_due(date(2026, 1, 1)) is True
    assert s._is_run_due(date(2026, 4, 1)) is True
    assert s._is_run_due(date(2026, 7, 1)) is True
    assert s._is_run_due(date(2026, 10, 1)) is True


def test_quarterly_not_due_mid_quarter():
    s = _make_scheduler(frequency="quarterly")
    assert s._is_run_due(date(2026, 2, 15)) is False
    assert s._is_run_due(date(2026, 5, 1)) is False
    assert s._is_run_due(date(2026, 8, 20)) is False


def test_quarterly_not_due_if_already_ran_today():
    s = _make_scheduler(frequency="quarterly")
    today = date(2026, 4, 1)
    s._last_run_date = today
    assert s._is_run_due(today) is False


# --------------------------------------------------------------------------- #
# Schedule logic — monthly
# --------------------------------------------------------------------------- #

def test_monthly_due_on_first():
    s = _make_scheduler(frequency="monthly")
    assert s._is_run_due(date(2026, 3, 1)) is True
    assert s._is_run_due(date(2026, 6, 1)) is True


def test_monthly_not_due_other_days():
    s = _make_scheduler(frequency="monthly")
    assert s._is_run_due(date(2026, 3, 2)) is False
    assert s._is_run_due(date(2026, 6, 15)) is False


# --------------------------------------------------------------------------- #
# Schedule logic — weekly
# --------------------------------------------------------------------------- #

def test_weekly_due_on_monday():
    s = _make_scheduler(frequency="weekly")
    monday = date(2026, 5, 4)   # known Monday
    assert monday.weekday() == 0
    assert s._is_run_due(monday) is True


def test_weekly_not_due_other_days():
    s = _make_scheduler(frequency="weekly")
    tuesday = date(2026, 5, 5)
    assert s._is_run_due(tuesday) is False


# --------------------------------------------------------------------------- #
# check() — disabled scheduler
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_check_does_nothing_when_disabled():
    """Disabled scheduler never fires."""
    s = _make_scheduler(enabled=False)
    # Should complete without doing anything
    await s.check(notifier=None)
    assert s._running is False
    assert s._last_run_date is None


@pytest.mark.asyncio
async def test_check_does_nothing_if_already_running():
    """If a run is in progress, check() skips."""
    s = _make_scheduler(enabled=True)
    s._running = True
    await s.check(notifier=None)
    # _running stays True (we set it, nothing cleared it)
    assert s._running is True


# --------------------------------------------------------------------------- #
# Next run date
# --------------------------------------------------------------------------- #

def test_next_run_date_disabled_returns_none():
    s = _make_scheduler(enabled=False)
    assert s.get_next_run_date() is None


def test_next_run_date_quarterly():
    s = _make_scheduler(frequency="quarterly")
    next_run = s.get_next_run_date()
    assert next_run is not None
    assert next_run.month in (1, 4, 7, 10)
    assert next_run.day == 1


def test_next_run_date_monthly():
    s = _make_scheduler(frequency="monthly")
    next_run = s.get_next_run_date()
    assert next_run is not None
    assert next_run.day == 1


def test_next_run_date_weekly():
    s = _make_scheduler(frequency="weekly")
    next_run = s.get_next_run_date()
    assert next_run is not None
    assert next_run.weekday() == 0   # Monday


# --------------------------------------------------------------------------- #
# Recommendation logic
# --------------------------------------------------------------------------- #

def test_recommendation_no_changes():
    """Same params → no update recommended."""
    s = _make_scheduler()
    current = {
        "ema_fast": 12, "ema_slow": 26,
        "rsi_oversold": 35.0, "rsi_overbought": 65.0,
        "stop_loss_pct": 0.04, "take_profit_pct": 0.08,
    }
    best = MagicMock()
    best.config_params = current.copy()
    best.sharpe_ratio = 1.5
    best.total_return_pct = 20.0

    rec = s._build_recommendation(best, current)
    assert rec["changed"] == []
    assert rec["should_update"] is False
    assert "no changes" in rec["summary"].lower()


def test_recommendation_with_changes():
    """Different params + good Sharpe → update recommended."""
    s = _make_scheduler()
    current = {
        "ema_fast": 12, "ema_slow": 26,
        "rsi_oversold": 35.0, "rsi_overbought": 65.0,
        "stop_loss_pct": 0.04, "take_profit_pct": 0.08,
    }
    best = MagicMock()
    best.config_params = {
        "ema_fast": 9, "ema_slow": 21,
        "rsi_oversold": 30.0, "rsi_overbought": 70.0,
        "stop_loss_pct": 0.03, "take_profit_pct": 0.10,
    }
    best.sharpe_ratio = 1.8

    rec = s._build_recommendation(best, current)
    assert len(rec["changed"]) > 0
    assert rec["should_update"] is True


def test_recommendation_below_sharpe_threshold():
    """Changes but Sharpe too low → no update recommended."""
    s = _make_scheduler()
    current = {"ema_fast": 12, "ema_slow": 26,
               "rsi_oversold": 35.0, "rsi_overbought": 65.0,
               "stop_loss_pct": 0.04, "take_profit_pct": 0.08}
    best = MagicMock()
    best.config_params = {"ema_fast": 9, "ema_slow": 21,
                          "rsi_oversold": 30.0, "rsi_overbought": 70.0,
                          "stop_loss_pct": 0.03, "take_profit_pct": 0.10}
    best.sharpe_ratio = 0.05   # below _MIN_SHARPE_IMPROVEMENT

    rec = s._build_recommendation(best, current)
    assert rec["should_update"] is False


# --------------------------------------------------------------------------- #
# State persistence
# --------------------------------------------------------------------------- #

def test_save_and_load_state(tmp_path):
    """Last run date survives a save/load cycle."""
    import app.backtesting.scheduler as sched_module
    original = sched_module._STATE_PATH
    sched_module._STATE_PATH = tmp_path / "scheduler_state.json"

    try:
        s = _make_scheduler()
        s._last_run_date = date(2026, 4, 1)
        s._save_state()

        s2 = _make_scheduler()
        s2._load_state()
        assert s2._last_run_date == date(2026, 4, 1)
    finally:
        sched_module._STATE_PATH = original


def test_load_state_missing_file():
    """Missing state file → no crash, last_run_date stays None."""
    import app.backtesting.scheduler as sched_module
    import tempfile, pathlib
    original = sched_module._STATE_PATH
    sched_module._STATE_PATH = pathlib.Path(tempfile.mktemp())

    try:
        s = _make_scheduler()
        s._load_state()
        assert s._last_run_date is None
    finally:
        sched_module._STATE_PATH = original


def test_get_current_params_from_config():
    """_get_current_params extracts all expected keys."""
    s = _make_scheduler()
    params = s._get_current_params()
    assert "ema_fast" in params
    assert "ema_slow" in params
    assert "rsi_oversold" in params
    assert "rsi_overbought" in params
    assert "stop_loss_pct" in params
    assert "take_profit_pct" in params
    assert params["ema_fast"] == 12
    assert params["rsi_oversold"] == 35.0
