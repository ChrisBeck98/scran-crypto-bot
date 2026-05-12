"""
Tests for PnLCalculator.

Verifies:
  - Unrealised P&L correct for open positions (up, down, flat)
  - Realised P&L correct for buy → close (profit, loss, break-even)
  - Portfolio P&L aggregates correctly across multiple positions
  - Symbols with no price are skipped (not an error)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.core.models import PortfolioPnL, Position
from app.portfolio.pnl_calculator import PnLCalculator

NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)


def _make_position(
    symbol: str = "BTC/GBP",
    asset: str = "BTC",
    quantity: float = 0.001,
    entry_price: float = 75_000.0,
    current_price: float = 75_000.0,
) -> Position:
    return Position(
        symbol=symbol,
        asset=asset,
        quantity=quantity,
        average_entry_gbp=entry_price,
        current_price_gbp=current_price,
        stop_loss_gbp=round(entry_price * 0.96, 2),
        take_profit_gbp=round(entry_price * 1.08, 2),
        max_hold_until=NOW + timedelta(hours=72),
        opened_at=NOW,
    )


@pytest.fixture
def calc():
    return PnLCalculator()


# --------------------------------------------------------------------------- #
# Unrealised P&L
# --------------------------------------------------------------------------- #

def test_unrealised_profit(calc):
    """Price above entry → positive unrealised P&L."""
    position = _make_position(entry_price=75_000.0, current_price=76_500.0, quantity=0.001)
    pnl = calc.calculate_unrealised(position, 76_500.0)
    expected = round((76_500.0 - 75_000.0) * 0.001, 4)
    assert pnl == expected
    assert pnl > 0


def test_unrealised_loss(calc):
    """Price below entry → negative unrealised P&L."""
    position = _make_position(entry_price=75_000.0, quantity=0.001)
    pnl = calc.calculate_unrealised(position, 73_000.0)
    expected = round((73_000.0 - 75_000.0) * 0.001, 4)
    assert pnl == expected
    assert pnl < 0


def test_unrealised_flat(calc):
    """Price unchanged → zero unrealised P&L."""
    position = _make_position(entry_price=75_000.0, quantity=0.001)
    pnl = calc.calculate_unrealised(position, 75_000.0)
    assert pnl == 0.0


def test_unrealised_scales_with_quantity(calc):
    """Doubling quantity doubles unrealised P&L."""
    pos_small = _make_position(quantity=0.001, entry_price=70_000.0)
    pos_large = _make_position(quantity=0.002, entry_price=70_000.0)
    price = 71_000.0
    pnl_small = calc.calculate_unrealised(pos_small, price)
    pnl_large = calc.calculate_unrealised(pos_large, price)
    assert round(pnl_large, 8) == round(pnl_small * 2, 8)


# --------------------------------------------------------------------------- #
# Realised P&L
# --------------------------------------------------------------------------- #

def test_realised_profit(calc):
    """Close above entry → positive realised P&L."""
    position = _make_position(entry_price=70_000.0, quantity=0.001)
    pnl = calc.calculate_realised(position, close_price=75_000.0)
    expected = round((75_000.0 - 70_000.0) * 0.001, 4)
    assert pnl == expected
    assert pnl > 0


def test_realised_loss(calc):
    """Close below entry → negative realised P&L."""
    position = _make_position(entry_price=75_000.0, quantity=0.001)
    pnl = calc.calculate_realised(position, close_price=72_000.0)
    expected = round((72_000.0 - 75_000.0) * 0.001, 4)
    assert pnl == expected
    assert pnl < 0


def test_realised_break_even(calc):
    """Close at entry price → zero realised P&L."""
    position = _make_position(entry_price=75_000.0, quantity=0.001)
    pnl = calc.calculate_realised(position, close_price=75_000.0)
    assert pnl == 0.0


# --------------------------------------------------------------------------- #
# Portfolio P&L aggregation
# --------------------------------------------------------------------------- #

def test_portfolio_pnl_aggregates_multiple_positions(calc):
    """Total unrealised P&L is the sum across all positions."""
    positions = [
        _make_position(symbol="BTC/GBP", quantity=0.001, entry_price=75_000.0),
        _make_position(symbol="ETH/GBP", asset="ETH", quantity=0.1, entry_price=2_800.0),
    ]
    prices = {"BTC/GBP": 76_000.0, "ETH/GBP": 2_900.0}

    result = calc.calculate_portfolio_pnl(positions, prices)

    btc_pnl = (76_000.0 - 75_000.0) * 0.001
    eth_pnl = (2_900.0 - 2_800.0) * 0.1
    expected_total = round(btc_pnl + eth_pnl, 2)

    assert result.unrealised_gbp == expected_total
    assert result.position_count == 2


def test_portfolio_pnl_empty_positions(calc):
    """No positions → zero P&L."""
    result = calc.calculate_portfolio_pnl([], {})
    assert result.unrealised_gbp == 0.0
    assert result.position_count == 0


def test_portfolio_pnl_skips_missing_price(calc):
    """Position with no price in dict is skipped, not an error."""
    positions = [
        _make_position(symbol="BTC/GBP", quantity=0.001, entry_price=75_000.0),
    ]
    prices = {}   # no prices

    result = calc.calculate_portfolio_pnl(positions, prices)
    assert result.unrealised_gbp == 0.0
    assert result.position_count == 1


def test_portfolio_pnl_mixed_gains_losses(calc):
    """Gains and losses net correctly."""
    positions = [
        _make_position(symbol="BTC/GBP", quantity=0.001, entry_price=75_000.0),
        _make_position(symbol="ETH/GBP", asset="ETH", quantity=1.0, entry_price=3_000.0),
    ]
    prices = {
        "BTC/GBP": 76_000.0,  # +£1.00
        "ETH/GBP": 2_800.0,   # -£200.00
    }
    result = calc.calculate_portfolio_pnl(positions, prices)
    assert result.unrealised_gbp < 0  # net loss
