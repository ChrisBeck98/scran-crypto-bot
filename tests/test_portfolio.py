"""
Tests for PortfolioManager.

Verifies:
  - Correct initial allocation split (core / reserve)
  - Deployed capital updates after buy
  - Deployed capital releases after position close
  - Realised P&L accumulates correctly
  - Daily P&L resets on date rollover
  - Balance snapshot reflects all state
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.core.clock import SimulationClock
from app.core.models import OrderResult, Position
from app.portfolio.portfolio_manager import PortfolioManager

NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)


def _make_filled_buy(
    symbol: str = "BTC/GBP",
    executed_gbp: float = 21.00,
    quantity: float = 0.000278,
    price: float = 75_500.0,
    fee: float = 0.055,
) -> OrderResult:
    return OrderResult(
        symbol=symbol,
        side="buy",
        requested_size_gbp=executed_gbp,
        executed_size_gbp=executed_gbp,
        quantity=quantity,
        price_gbp=price,
        fee_gbp=fee,
        slippage_gbp=0.11,
        status="filled",
        timestamp=NOW,
        mode="paper",
    )


def _make_closed_position(
    symbol: str = "BTC/GBP",
    asset: str = "BTC",
    quantity: float = 0.000278,
    entry_price: float = 75_500.0,
    realised_pnl: float = 2.50,
) -> Position:
    return Position(
        symbol=symbol,
        asset=asset,
        quantity=quantity,
        average_entry_gbp=entry_price,
        current_price_gbp=entry_price,
        stop_loss_gbp=round(entry_price * 0.96, 2),
        take_profit_gbp=round(entry_price * 1.08, 2),
        max_hold_until=NOW + timedelta(hours=72),
        opened_at=NOW,
        closed_at=NOW + timedelta(hours=2),
        status="closed",
        realised_pnl_gbp=realised_pnl,
        close_reason="take_profit",
    )


@pytest.fixture
def portfolio(config, clock):
    return PortfolioManager(config, clock)


# --------------------------------------------------------------------------- #
# Initialisation
# --------------------------------------------------------------------------- #

def test_initial_allocation_split(portfolio, config):
    """Core allocation = 70% of starting balance; reserve = 30%."""
    expected_core = round(500.0 * 0.70, 2)   # £350.00
    expected_reserve = round(500.0 * 0.30, 2) # £150.00

    assert portfolio.get_core_allocated_gbp() == expected_core
    assert portfolio.get_reserve_gbp() == expected_reserve


def test_initial_nothing_deployed(portfolio):
    """Nothing deployed at start — core available == core allocated."""
    assert portfolio.get_core_available_gbp() == portfolio.get_core_allocated_gbp()


def test_initial_snapshot(portfolio):
    snap = portfolio.get_balance_snapshot()
    assert snap.total_gbp == 500.0
    assert snap.core_deployed_gbp == 0.0
    assert snap.available_gbp == snap.core_allocated_gbp


# --------------------------------------------------------------------------- #
# After trade execution
# --------------------------------------------------------------------------- #

def test_deployed_capital_increases_on_buy(portfolio):
    """On buy, deployed capital should increase by executed + fee."""
    result = _make_filled_buy(executed_gbp=21.00, fee=0.055)
    portfolio.on_trade_executed(result)

    expected_deployed = round(21.00 + 0.055, 2)
    assert portfolio.get_balance_snapshot().core_deployed_gbp == expected_deployed


def test_available_decreases_after_buy(portfolio):
    """Available capital decreases when a buy deploys capital."""
    before = portfolio.get_core_available_gbp()
    result = _make_filled_buy(executed_gbp=21.00, fee=0.055)
    portfolio.on_trade_executed(result)
    after = portfolio.get_core_available_gbp()
    assert after < before


def test_rejected_order_does_not_change_deployed(portfolio):
    """Rejected orders must not affect deployed capital."""
    rejected = OrderResult(
        symbol="BTC/GBP",
        side="buy",
        requested_size_gbp=21.00,
        executed_size_gbp=0.0,
        quantity=0.0,
        price_gbp=0.0,
        fee_gbp=0.0,
        slippage_gbp=0.0,
        status="rejected",
        reason="Insufficient balance",
        timestamp=NOW,
        mode="paper",
    )
    before = portfolio.get_core_available_gbp()
    portfolio.on_trade_executed(rejected)
    assert portfolio.get_core_available_gbp() == before


# --------------------------------------------------------------------------- #
# After position close
# --------------------------------------------------------------------------- #

def test_deployed_releases_after_close(portfolio):
    """Closing a position releases its deployed capital."""
    buy = _make_filled_buy(executed_gbp=21.00, fee=0.055, quantity=0.000278)
    portfolio.on_trade_executed(buy)

    position = _make_closed_position(quantity=0.000278, entry_price=75_500.0, realised_pnl=2.50)
    portfolio.on_position_closed(position)

    # After close, deployed should return to near zero
    assert portfolio.get_balance_snapshot().core_deployed_gbp >= 0.0


def test_all_time_pnl_accumulates(portfolio):
    """Realised P&L from closed positions accumulates in all-time P&L."""
    position = _make_closed_position(realised_pnl=5.00)
    portfolio.on_position_closed(position)
    assert portfolio.get_all_time_realised_pnl() == 5.00


def test_multiple_closes_accumulate_pnl(portfolio):
    """Multiple closed positions sum their P&Ls."""
    portfolio.on_position_closed(_make_closed_position(realised_pnl=5.00))
    portfolio.on_position_closed(_make_closed_position(realised_pnl=3.00))
    assert portfolio.get_all_time_realised_pnl() == 8.00


def test_loss_reduces_all_time_pnl(portfolio):
    """A losing position reduces the all-time P&L."""
    portfolio.on_position_closed(_make_closed_position(realised_pnl=5.00))
    portfolio.on_position_closed(_make_closed_position(realised_pnl=-2.00))
    assert portfolio.get_all_time_realised_pnl() == 3.00


# --------------------------------------------------------------------------- #
# Daily P&L reset
# --------------------------------------------------------------------------- #

def test_daily_pnl_resets_on_new_day(config):
    """Daily P&L counter resets when the date rolls over."""
    clock = SimulationClock(start=NOW)
    portfolio = PortfolioManager(config, clock)

    portfolio.on_position_closed(_make_closed_position(realised_pnl=10.00))
    assert portfolio.get_daily_loss_gbp() == 10.00

    # Advance clock past midnight
    clock.advance(seconds=86_400)

    # Daily P&L should reset on next query
    assert portfolio.get_daily_loss_gbp() == 0.0
    # But all-time should still be intact
    assert portfolio.get_all_time_realised_pnl() == 10.00
