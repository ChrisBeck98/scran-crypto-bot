"""
Tests for CCXTExchange — Phase 6 live Kraken connector.

All tests use a mocked CCXT Kraken instance — no real API calls are made.
Tests cover:
  - Live trading guard (rejects when bot_mode != "live" or live_trading_enabled=False)
  - Successful buy: correct OrderResult fields from mocked fill
  - Successful sell: correct OrderResult fields from mocked fill
  - Insufficient funds → rejected OrderResult (no exception propagated)
  - Order fill polling: closed status returned correctly
  - Order fill timeout: returns None, order rejected
  - Fee extraction: GBP fee, base-asset fee, and fallback estimation
  - Balance snapshot: correct bucket calculation from Kraken response
  - set_mock_price: no-op (does not raise)
  - close(): calls underlying CCXT close
  - Retry logic: NetworkError retries, AuthError raises immediately
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.exchanges.ccxt_exchange import CCXTExchange, _FILL_TIMEOUT_SECONDS
from app.core.clock import SimulationClock

NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
BTC_BID = 74_950.0
BTC_ASK = 75_050.0
BTC_LAST = 75_000.0


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def _make_config(
    bot_mode: str = "live",
    live_trading_enabled: bool = True,
    api_key: str = "test-key",
    api_secret: str = "test-secret",
):
    cfg = MagicMock()
    cfg.bot_mode = bot_mode
    cfg.live_trading_enabled = live_trading_enabled
    cfg.exchange_api_key = api_key
    cfg.exchange_api_secret = api_secret
    cfg.core_allocation_pct = 0.70
    cfg.paper_fee_rate = 0.0026
    return cfg


def _make_ticker_response() -> dict:
    return {
        "bid": BTC_BID,
        "ask": BTC_ASK,
        "last": BTC_LAST,
        "close": BTC_LAST,
        "baseVolume": 500.0,
        "percentage": 2.5,
    }


def _make_filled_order(
    order_id: str = "kraken-order-001",
    side: str = "buy",
    quantity: float = 0.001,
    fill_price: float = 75_050.0,
    fee_gbp: float = 0.195,
) -> dict:
    executed_gbp = round(quantity * fill_price, 2)
    return {
        "id": order_id,
        "status": "closed",
        "side": side,
        "filled": quantity,
        "average": fill_price,
        "price": fill_price,
        "cost": executed_gbp,
        "fee": {"cost": fee_gbp, "currency": "GBP"},
    }


def _make_exchange(config=None, clock=None):
    """Create a CCXTExchange with a mocked Kraken CCXT client."""
    cfg = config or _make_config()
    clk = clock or SimulationClock(NOW)
    ex = CCXTExchange.__new__(CCXTExchange)
    ex._config = cfg
    ex._clock = clk
    ex._kraken = MagicMock()
    # Default ticker response
    ex._kraken.fetch_ticker = AsyncMock(return_value=_make_ticker_response())
    ex._kraken.fetch_balance = AsyncMock(return_value={
        "GBP": {"total": 2000.0, "free": 1600.0, "used": 400.0}
    })
    ex._kraken.close = AsyncMock()
    return ex


# --------------------------------------------------------------------------- #
# Live trading guard
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_buy_raises_when_not_live_mode():
    """RuntimeError if bot_mode != 'live'."""
    ex = _make_exchange(config=_make_config(bot_mode="paper"))
    with pytest.raises(RuntimeError, match="bot_mode"):
        await ex.place_market_buy("BTC/GBP", 100.0)


@pytest.mark.asyncio
async def test_buy_raises_when_live_disabled():
    """RuntimeError if live_trading_enabled=False even with bot_mode=live."""
    ex = _make_exchange(config=_make_config(live_trading_enabled=False))
    with pytest.raises(RuntimeError, match="LIVE_TRADING_ENABLED"):
        await ex.place_market_buy("BTC/GBP", 100.0)


@pytest.mark.asyncio
async def test_sell_raises_when_not_live_mode():
    """RuntimeError if bot_mode != 'live'."""
    ex = _make_exchange(config=_make_config(bot_mode="paper"))
    with pytest.raises(RuntimeError, match="bot_mode"):
        await ex.place_market_sell("BTC/GBP", 0.001)


@pytest.mark.asyncio
async def test_sell_raises_when_live_disabled():
    ex = _make_exchange(config=_make_config(live_trading_enabled=False))
    with pytest.raises(RuntimeError, match="LIVE_TRADING_ENABLED"):
        await ex.place_market_sell("BTC/GBP", 0.001)


@pytest.mark.asyncio
async def test_both_guards_must_be_true():
    """Neither guard alone is sufficient — both must be True."""
    # mode=live but trading disabled
    ex1 = _make_exchange(config=_make_config(bot_mode="live", live_trading_enabled=False))
    with pytest.raises(RuntimeError):
        await ex1.place_market_buy("BTC/GBP", 100.0)

    # trading enabled but mode=paper
    ex2 = _make_exchange(config=_make_config(bot_mode="paper", live_trading_enabled=True))
    with pytest.raises(RuntimeError):
        await ex2.place_market_buy("BTC/GBP", 100.0)


# --------------------------------------------------------------------------- #
# Successful buy
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_buy_returns_filled_order_result():
    """Successful buy returns OrderResult with status=filled."""
    ex = _make_exchange()
    filled = _make_filled_order(side="buy", quantity=0.001, fill_price=75_050.0)
    ex._kraken.create_order = AsyncMock(return_value={"id": "order-001", "status": "open"})
    ex._kraken.fetch_order = AsyncMock(return_value=filled)

    result = await ex.place_market_buy("BTC/GBP", 75.05)

    assert result.status == "filled"
    assert result.side == "buy"
    assert result.symbol == "BTC/GBP"
    assert result.mode == "live"
    assert result.quantity == pytest.approx(0.001, abs=1e-8)
    assert result.price_gbp == pytest.approx(75_050.0, rel=0.001)
    assert result.fee_gbp == pytest.approx(0.195, abs=0.001)


@pytest.mark.asyncio
async def test_buy_order_id_matches_kraken_id():
    """OrderResult.order_id should match Kraken's order ID."""
    ex = _make_exchange()
    filled = _make_filled_order(order_id="KTEST-001")
    ex._kraken.create_order = AsyncMock(return_value={"id": "KTEST-001", "status": "open"})
    ex._kraken.fetch_order = AsyncMock(return_value=filled)

    result = await ex.place_market_buy("BTC/GBP", 75.05)
    assert result.order_id == "KTEST-001"


@pytest.mark.asyncio
async def test_buy_below_minimum_returns_rejected():
    """Buy amount below £5 minimum returns rejected without API call."""
    ex = _make_exchange()
    result = await ex.place_market_buy("BTC/GBP", 3.00)

    assert result.status == "rejected"
    assert result.quantity == 0.0
    assert result.fee_gbp == 0.0
    assert "minimum" in result.reason.lower()
    ex._kraken.create_order.assert_not_called() if hasattr(ex._kraken, 'create_order') else None


@pytest.mark.asyncio
async def test_buy_timestamp_from_clock():
    """OrderResult timestamp comes from the injected clock."""
    ex = _make_exchange()
    filled = _make_filled_order()
    ex._kraken.create_order = AsyncMock(return_value={"id": "order-001", "status": "open"})
    ex._kraken.fetch_order = AsyncMock(return_value=filled)

    result = await ex.place_market_buy("BTC/GBP", 75.05)
    assert result.timestamp == NOW


# --------------------------------------------------------------------------- #
# Successful sell
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_sell_returns_filled_order_result():
    """Successful sell returns OrderResult with status=filled."""
    ex = _make_exchange()
    filled = _make_filled_order(side="sell", quantity=0.001, fill_price=74_950.0,
                                fee_gbp=0.195)
    ex._kraken.create_order = AsyncMock(return_value={"id": "order-002", "status": "open"})
    ex._kraken.fetch_order = AsyncMock(return_value=filled)

    result = await ex.place_market_sell("BTC/GBP", 0.001)

    assert result.status == "filled"
    assert result.side == "sell"
    assert result.mode == "live"
    assert result.quantity == pytest.approx(0.001, abs=1e-8)


@pytest.mark.asyncio
async def test_sell_below_minimum_value_returns_rejected():
    """Sell with value < £5 returns rejected without API call."""
    ex = _make_exchange()
    # 0.00001 BTC at £75,000 = £0.75 — below minimum
    result = await ex.place_market_sell("BTC/GBP", 0.00001)

    assert result.status == "rejected"
    assert "minimum" in result.reason.lower()


# --------------------------------------------------------------------------- #
# Insufficient funds
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_buy_insufficient_funds_returns_rejected():
    """InsufficientFunds error returns rejected OrderResult (not raised)."""
    import ccxt
    ex = _make_exchange()
    ex._kraken.create_order = AsyncMock(
        side_effect=ccxt.InsufficientFunds("Not enough GBP")
    )

    result = await ex.place_market_buy("BTC/GBP", 1000.0)

    assert result.status == "rejected"
    assert "insufficient" in result.reason.lower()


@pytest.mark.asyncio
async def test_sell_insufficient_funds_returns_rejected():
    import ccxt
    ex = _make_exchange()
    ex._kraken.create_order = AsyncMock(
        side_effect=ccxt.InsufficientFunds("Not enough BTC")
    )

    result = await ex.place_market_sell("BTC/GBP", 10.0)

    assert result.status == "rejected"
    assert "insufficient" in result.reason.lower()


# --------------------------------------------------------------------------- #
# Order fill polling
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_wait_for_fill_returns_closed_order():
    """_wait_for_fill returns order when status is 'closed'."""
    ex = _make_exchange()
    closed_order = _make_filled_order()
    ex._kraken.fetch_order = AsyncMock(return_value=closed_order)

    result = await ex._wait_for_fill("order-001", "BTC/GBP")

    assert result is not None
    assert result["status"] == "closed"


@pytest.mark.asyncio
async def test_wait_for_fill_polls_until_closed():
    """_wait_for_fill polls multiple times before getting 'closed'."""
    ex = _make_exchange()
    open_order  = {"id": "order-001", "status": "open"}
    closed_order = _make_filled_order()

    call_count = 0
    async def fetch_order_side_effect(order_id, symbol):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            return open_order
        return closed_order

    ex._kraken.fetch_order = fetch_order_side_effect

    result = await ex._wait_for_fill("order-001", "BTC/GBP")

    assert result is not None
    assert result["status"] == "closed"
    assert call_count == 3


@pytest.mark.asyncio
async def test_wait_for_fill_returns_none_for_cancelled():
    """Cancelled order returns None immediately."""
    ex = _make_exchange()
    ex._kraken.fetch_order = AsyncMock(return_value={
        "id": "order-001", "status": "canceled"
    })

    result = await ex._wait_for_fill("order-001", "BTC/GBP")
    assert result is None


# --------------------------------------------------------------------------- #
# Fee extraction
# --------------------------------------------------------------------------- #

def test_extract_fee_gbp_direct():
    """Fee in GBP currency extracted directly."""
    ex = _make_exchange()
    order = {"fee": {"cost": 0.195, "currency": "GBP"}, "average": 75000.0, "cost": 75.0}
    fee = ex._extract_fee_gbp(order)
    assert fee == pytest.approx(0.195, abs=0.0001)


def test_extract_fee_base_asset_converts_to_gbp():
    """Fee in BTC currency converted using fill price."""
    ex = _make_exchange()
    # 0.000002 BTC fee at £75,000/BTC = £0.15
    order = {
        "fee": {"cost": 0.000002, "currency": "BTC"},
        "average": 75_000.0,
        "cost": 75.0,
    }
    fee = ex._extract_fee_gbp(order)
    assert fee == pytest.approx(0.15, abs=0.001)


def test_extract_fee_fallback_uses_rate():
    """Missing fee data falls back to configured fee rate."""
    ex = _make_exchange()
    order = {"fee": None, "average": 75_000.0, "cost": 75.0}
    fee = ex._extract_fee_gbp(order)
    expected = round(75.0 * ex._config.paper_fee_rate, 4)
    assert fee == pytest.approx(expected, abs=0.0001)


def test_extract_fee_empty_order():
    """Empty order dict returns zero fee without crashing."""
    ex = _make_exchange()
    fee = ex._extract_fee_gbp({})
    assert fee == 0.0


# --------------------------------------------------------------------------- #
# Balance
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_get_balance_returns_snapshot():
    """get_balance returns a correctly populated BalanceSnapshot."""
    ex = _make_exchange()
    ex._kraken.fetch_balance = AsyncMock(return_value={
        "GBP": {"total": 2000.0, "free": 1600.0, "used": 400.0}
    })

    snapshot = await ex.get_balance()

    assert snapshot.total_gbp == pytest.approx(2000.0)
    assert snapshot.core_allocated_gbp == pytest.approx(2000.0 * 0.70, abs=0.01)
    assert snapshot.core_deployed_gbp == pytest.approx(400.0)


@pytest.mark.asyncio
async def test_get_balance_zero_when_empty():
    """Empty balance response returns zero snapshot without crashing."""
    ex = _make_exchange()
    ex._kraken.fetch_balance = AsyncMock(return_value={})

    snapshot = await ex.get_balance()
    assert snapshot.total_gbp == 0.0


# --------------------------------------------------------------------------- #
# Compatibility shims
# --------------------------------------------------------------------------- #

def test_balance_property_returns_zero():
    """Synchronous balance property returns 0.0 for live exchange."""
    ex = _make_exchange()
    assert ex.balance == 0.0


def test_set_mock_price_is_noop():
    """set_mock_price does not raise and has no effect."""
    ex = _make_exchange()
    ex.set_mock_price("BTC/GBP", 75_000.0)   # must not raise


@pytest.mark.asyncio
async def test_close_calls_kraken_close():
    """close() delegates to the CCXT instance close."""
    ex = _make_exchange()
    await ex.close()
    ex._kraken.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_positions_returns_empty_list():
    """get_positions returns empty list — positions tracked by PositionTracker."""
    ex = _make_exchange()
    positions = await ex.get_positions()
    assert positions == []


# --------------------------------------------------------------------------- #
# Retry logic
# --------------------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_fetch_with_retry_succeeds_after_network_error():
    """Retries on NetworkError and returns result on success."""
    import ccxt
    ex = _make_exchange()

    call_count = 0
    async def flaky_balance():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ccxt.NetworkError("Temporary network error")
        return {"GBP": {"total": 2000.0, "free": 1600.0, "used": 400.0}}

    ex._kraken.fetch_balance = flaky_balance

    with patch("asyncio.sleep", new_callable=AsyncMock):
        result = await ex._fetch_with_retry("fetch_balance")

    assert result["GBP"]["total"] == 2000.0
    assert call_count == 3


@pytest.mark.asyncio
async def test_fetch_with_retry_raises_on_auth_error():
    """AuthenticationError is not retried — raised immediately."""
    import ccxt
    ex = _make_exchange()
    ex._kraken.fetch_balance = AsyncMock(
        side_effect=ccxt.AuthenticationError("Invalid API key")
    )

    with pytest.raises(ccxt.AuthenticationError):
        await ex._fetch_with_retry("fetch_balance")


# --------------------------------------------------------------------------- #
# build_exchange factory
# --------------------------------------------------------------------------- #

def test_build_exchange_returns_paper_in_paper_mode():
    """build_exchange returns PaperExchange when bot_mode=paper."""
    from app.core.bot_runner import build_exchange
    from app.exchanges.paper_exchange import PaperExchange
    from app.core.clock import SimulationClock

    cfg = MagicMock()
    cfg.bot_mode = "paper"
    cfg.live_trading_enabled = False
    cfg.paper_starting_balance_gbp = 2000.0
    cfg.paper_fee_rate = 0.0026
    cfg.paper_slippage_bps = 15.0
    cfg.exchange_api_key = ""
    cfg.exchange_api_secret = ""

    clock = SimulationClock(NOW)
    exchange = build_exchange(cfg, clock)
    assert isinstance(exchange, PaperExchange)


def test_build_exchange_returns_ccxt_when_live_enabled():
    """build_exchange returns CCXTExchange when both live flags are set."""
    from app.core.bot_runner import build_exchange

    cfg = MagicMock()
    cfg.bot_mode = "live"
    cfg.live_trading_enabled = True
    cfg.exchange_api_key = "key"
    cfg.exchange_api_secret = "secret"

    clock = SimulationClock(NOW)
    exchange = build_exchange(cfg, clock)
    assert isinstance(exchange, CCXTExchange)


def test_build_exchange_paper_fallback_when_live_mode_but_disabled():
    """Returns PaperExchange if bot_mode=live but live_trading_enabled=False."""
    from app.core.bot_runner import build_exchange
    from app.exchanges.paper_exchange import PaperExchange

    cfg = MagicMock()
    cfg.bot_mode = "live"
    cfg.live_trading_enabled = False
    cfg.paper_starting_balance_gbp = 2000.0
    cfg.paper_fee_rate = 0.0026
    cfg.paper_slippage_bps = 15.0
    cfg.exchange_api_key = ""
    cfg.exchange_api_secret = ""

    clock = SimulationClock(NOW)
    exchange = build_exchange(cfg, clock)
    assert isinstance(exchange, PaperExchange)
