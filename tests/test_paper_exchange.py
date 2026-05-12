"""
Tests for PaperExchange — Phase 1 paper trading simulation.

Verifies:
  - Buy reduces balance by correct amount (size + fee)
  - Sell increases balance by correct amount (proceeds - fee)
  - Slippage applied correctly on both sides
  - Insufficient balance returns rejected order
  - Below minimum size returns rejected order
  - Sequential trades update balance correctly
"""

from __future__ import annotations

import pytest

from app.exchanges.paper_exchange import PaperExchange
from tests.conftest import BTC_PRICE, ETH_PRICE


@pytest.fixture
def exchange(config, clock):
    ex = PaperExchange(config, clock)
    ex.set_mock_price("BTC/GBP", BTC_PRICE)
    ex.set_mock_price("ETH/GBP", ETH_PRICE)
    return ex


# --------------------------------------------------------------------------- #
# Buy tests
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_buy_reduces_balance_correctly(exchange, config):
    """Buy should deduct executed_size + fee from balance."""
    initial = exchange.balance
    size_gbp = 21.00

    result = await exchange.place_market_buy("BTC/GBP", size_gbp)

    assert result.status == "filled"
    expected_fee = round(size_gbp * config.paper_fee_rate, 4)
    expected_total = round(size_gbp + expected_fee, 2)
    expected_balance = round(initial - expected_total, 2)

    assert exchange.balance == expected_balance
    assert result.fee_gbp == expected_fee


@pytest.mark.asyncio
async def test_buy_slippage_increases_price(exchange, config):
    """Buy fill price should be above mid price by slippage_bps."""
    result = await exchange.place_market_buy("BTC/GBP", 21.00)

    expected_price = round(BTC_PRICE * (1 + config.paper_slippage_bps / 10_000), 2)
    assert result.price_gbp == expected_price
    assert result.slippage_gbp > 0


@pytest.mark.asyncio
async def test_buy_quantity_calculated_from_effective_price(exchange, config):
    """Quantity should be size_gbp / effective_price (after slippage)."""
    size_gbp = 21.00
    result = await exchange.place_market_buy("BTC/GBP", size_gbp)

    effective_price = round(BTC_PRICE * (1 + config.paper_slippage_bps / 10_000), 2)
    expected_qty = round(size_gbp / effective_price, 8)
    assert result.quantity == expected_qty


@pytest.mark.asyncio
async def test_buy_rejected_on_insufficient_balance(exchange):
    """Buy larger than balance should return rejected status."""
    result = await exchange.place_market_buy("BTC/GBP", 10_000.00)

    assert result.status == "rejected"
    assert result.quantity == 0.0
    assert result.fee_gbp == 0.0
    assert "Insufficient" in result.reason


@pytest.mark.asyncio
async def test_buy_rejected_below_minimum(exchange):
    """Buy below £5 minimum should return rejected status."""
    result = await exchange.place_market_buy("BTC/GBP", 3.00)

    assert result.status == "rejected"
    assert "minimum" in result.reason.lower()


@pytest.mark.asyncio
async def test_buy_rejected_does_not_change_balance(exchange):
    """A rejected buy must not affect the balance."""
    initial = exchange.balance
    await exchange.place_market_buy("BTC/GBP", 10_000.00)
    assert exchange.balance == initial


# --------------------------------------------------------------------------- #
# Sell tests
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_sell_increases_balance_correctly(exchange, config):
    """Sell should credit (proceeds - fee) to the balance."""
    initial = exchange.balance
    quantity = 0.001  # ~£75.50 at BTC_PRICE

    result = await exchange.place_market_sell("BTC/GBP", quantity)

    assert result.status == "filled"
    effective_price = round(BTC_PRICE * (1 - config.paper_slippage_bps / 10_000), 2)
    gross = round(quantity * effective_price, 2)
    expected_fee = round(gross * config.paper_fee_rate, 4)
    expected_net = round(gross - expected_fee, 2)

    assert exchange.balance == round(initial + expected_net, 2)
    assert result.fee_gbp == expected_fee


@pytest.mark.asyncio
async def test_sell_slippage_reduces_price(exchange, config):
    """Sell fill price should be below mid price by slippage_bps."""
    result = await exchange.place_market_sell("BTC/GBP", 0.001)

    expected_price = round(BTC_PRICE * (1 - config.paper_slippage_bps / 10_000), 2)
    assert result.price_gbp == expected_price
    assert result.slippage_gbp > 0


@pytest.mark.asyncio
async def test_sell_rejected_below_minimum(exchange):
    """Sell worth less than £5 should return rejected status."""
    # 0.00001 BTC at £75,500 = £0.755 — below minimum
    result = await exchange.place_market_sell("BTC/GBP", 0.00001)

    assert result.status == "rejected"
    assert "minimum" in result.reason.lower()


# --------------------------------------------------------------------------- #
# Sequential trade tests
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_sequential_buys_update_balance_correctly(exchange, config):
    """Two sequential buys should each reduce balance correctly."""
    initial = exchange.balance

    r1 = await exchange.place_market_buy("BTC/GBP", 20.00)
    after_first = exchange.balance

    r2 = await exchange.place_market_buy("ETH/GBP", 15.00)
    after_second = exchange.balance

    assert r1.status == "filled"
    assert r2.status == "filled"
    assert after_first < initial
    assert after_second < after_first

    fee1 = round(20.00 * config.paper_fee_rate, 4)
    fee2 = round(15.00 * config.paper_fee_rate, 4)
    expected_final = round(initial - 20.00 - fee1 - 15.00 - fee2, 2)
    assert exchange.balance == expected_final


@pytest.mark.asyncio
async def test_buy_then_sell_roundtrip_net_loss(exchange):
    """
    A buy + immediate sell should result in a net loss due to fees and slippage.
    (Never break-even or profit — the spread + fee always costs something.)
    """
    initial = exchange.balance

    buy = await exchange.place_market_buy("BTC/GBP", 21.00)
    assert buy.status == "filled"

    sell = await exchange.place_market_sell("BTC/GBP", buy.quantity)
    assert sell.status == "filled"

    # Balance should be lower than initial due to fees + double slippage
    assert exchange.balance < initial


@pytest.mark.asyncio
async def test_timestamps_from_clock(exchange, clock):
    """Order timestamps should come from the injected clock, not system time."""
    result = await exchange.place_market_buy("BTC/GBP", 21.00)
    assert result.timestamp == clock.now()
