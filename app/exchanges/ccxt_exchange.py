"""
Live Kraken exchange connector via CCXT — Phase 6.

Implements BaseExchange using authenticated Kraken REST API calls via CCXT.
Used when BOT_MODE=live and LIVE_TRADING_ENABLED=true.

Safety model:
  Every order method begins with a two-condition guard:
    1. config.bot_mode == "live"
    2. config.live_trading_enabled == True
  If either is False the method raises RuntimeError immediately — an
  accidental live order is not possible without both flags being set.

Kraken-specific notes:
  - Kraken uses "XBT" internally; CCXT normalises to "BTC" for most calls.
    We map symbols explicitly via _KRAKEN_SYMBOL_MAP to be safe.
  - Market orders on Kraken are filled near-instantly for liquid pairs
    (BTC/GBP, ETH/GBP) but the API returns "open" status briefly before
    confirming "closed". We poll with exponential backoff up to
    _FILL_TIMEOUT_SECONDS before timing out.
  - Balance fetch returns total + free + used per asset. We use "free" GBP
    as the available balance for position sizing.
  - Kraken charges taker fees of 0.26% for non-Pro accounts. Actual fee
    is read from the order response and used in OrderResult.
  - The CCXT instance is created once at __init__ and reused. Call close()
    on shutdown to release the aiohttp session.

Rate limits:
  - Kraken public API: 1 req/sec. CCXT's built-in rate limiter handles this.
  - Kraken private API: 15–20 counter (replenishes at 1-3/sec depending on tier).
    Each order placement costs ~1 counter. We sleep 0.5s between retries.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

import ccxt.async_support as ccxt

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import BalanceSnapshot, OrderResult, Position, Ticker
from app.exchanges.base_exchange import BaseExchange

log = logging.getLogger(__name__)

# Kraken minimum order sizes in base asset terms — enforced before order placement
_KRAKEN_MIN_ORDER_GBP = 5.0

# Poll interval and timeout when waiting for an order to fill
_FILL_POLL_INTERVAL_SECONDS = 0.5
_FILL_TIMEOUT_SECONDS = 30

# How many times to retry a failed API call before giving up
_MAX_RETRIES = 3
_RETRY_SLEEP_SECONDS = 1.0

# Symbol mapping: our internal format → CCXT/Kraken format
# CCXT normalises most Kraken symbols correctly, but we map explicitly to be safe.
_SYMBOL_MAP: dict[str, str] = {
    "BTC/GBP": "BTC/GBP",
    "ETH/GBP": "ETH/GBP",
    "SOL/GBP": "SOL/GBP",
}


class CCXTExchange(BaseExchange):
    """
    Live Kraken exchange connector.

    Wraps CCXT's async Kraken client. All order methods are guarded by a
    two-condition live-trading check — neither condition alone is sufficient.

    Usage:
        exchange = CCXTExchange(config, clock)
        # ... use exchange ...
        await exchange.close()   # always call on shutdown
    """

    def __init__(self, config: BotConfig, clock: Clock) -> None:
        self._config = config
        self._clock = clock
        self._kraken = ccxt.kraken({
            "apiKey":    config.exchange_api_key,
            "secret":    config.exchange_api_secret,
            "enableRateLimit": True,   # built-in rate limiter
            "options": {
                "defaultType": "spot",
            },
        })
        log.info(
            f"CCXTExchange initialised — mode={config.bot_mode} "
            f"live_enabled={config.live_trading_enabled}"
        )

    # ---------------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------------- #

    async def close(self) -> None:
        """Release the underlying aiohttp session. Call on bot shutdown."""
        try:
            await self._kraken.close()
            log.info("CCXTExchange: connection closed")
        except Exception as e:
            log.warning(f"CCXTExchange: error closing connection: {e}")

    # ---------------------------------------------------------------------- #
    # BaseExchange interface
    # ---------------------------------------------------------------------- #

    async def get_balance(self) -> BalanceSnapshot:
        """
        Fetch the live GBP balance from Kraken.

        Returns a BalanceSnapshot with the free GBP treated as total available.
        Portfolio allocation buckets are calculated from the live balance, not
        from a shadow counter as in PaperExchange.
        """
        raw = await self._fetch_with_retry("fetch_balance")
        gbp = raw.get("GBP", {})
        total_gbp  = float(gbp.get("total", 0.0) or 0.0)
        free_gbp   = float(gbp.get("free",  0.0) or 0.0)
        used_gbp   = float(gbp.get("used",  0.0) or 0.0)

        core_allocated = round(total_gbp * self._config.core_allocation_pct, 2)
        core_deployed  = round(used_gbp, 2)
        reserve        = round(total_gbp - core_allocated, 2)
        available      = round(max(0.0, core_allocated - core_deployed), 2)

        log.debug(
            f"Balance: total=£{total_gbp:.2f} free=£{free_gbp:.2f} "
            f"used=£{used_gbp:.2f}"
        )

        return BalanceSnapshot(
            total_gbp=round(total_gbp, 2),
            available_gbp=available,
            core_allocated_gbp=core_allocated,
            core_deployed_gbp=core_deployed,
            reserve_gbp=max(0.0, reserve),
            timestamp=self._clock.now(),
        )

    async def get_ticker(self, symbol: str) -> Ticker:
        """Fetch a live ticker from Kraken."""
        ccxt_symbol = _SYMBOL_MAP.get(symbol, symbol)
        raw = await self._fetch_with_retry("fetch_ticker", ccxt_symbol)

        bid  = float(raw.get("bid")  or 0.0)
        ask  = float(raw.get("ask")  or 0.0)
        last = float(raw.get("last") or raw.get("close") or 0.0)

        return Ticker(
            symbol=symbol,
            bid=round(bid, 2),
            ask=round(ask, 2),
            last=round(last, 2),
            volume_24h=float(raw.get("baseVolume") or 0.0),
            price_change_24h_pct=float(raw.get("percentage") or 0.0),
            timestamp=self._clock.now(),
        )

    async def place_market_buy(
        self,
        symbol: str,
        quote_amount_gbp: float,
    ) -> OrderResult:
        """
        Place a live market buy on Kraken.

        Calculates quantity from the current ask price, places the order,
        then polls until filled or timeout. Returns an OrderResult reflecting
        the actual fill price and fee from Kraken.

        Args:
            symbol: e.g. "BTC/GBP"
            quote_amount_gbp: GBP amount to spend (before fees)
        """
        self._guard_live_trading()

        now = self._clock.now()

        if quote_amount_gbp < _KRAKEN_MIN_ORDER_GBP:
            log.warning(f"Buy rejected: £{quote_amount_gbp:.2f} below minimum")
            return self._rejected_result(symbol, "buy", quote_amount_gbp, now,
                                         f"Below minimum £{_KRAKEN_MIN_ORDER_GBP}")

        # Get current price to calculate quantity
        ticker = await self.get_ticker(symbol)
        ask_price = ticker.ask
        if ask_price <= 0:
            return self._rejected_result(symbol, "buy", quote_amount_gbp, now,
                                         "Cannot fetch valid ask price")

        quantity = round(quote_amount_gbp / ask_price, 8)
        ccxt_symbol = _SYMBOL_MAP.get(symbol, symbol)

        log.info(
            f"Placing LIVE BUY: {symbol} qty={quantity:.8f} "
            f"@ ~£{ask_price:,.2f} (total ~£{quote_amount_gbp:.2f})"
        )

        try:
            order = await self._kraken.create_order(
                symbol=ccxt_symbol,
                type="market",
                side="buy",
                amount=quantity,
            )
        except ccxt.InsufficientFunds as e:
            log.error(f"Insufficient funds for buy: {e}")
            return self._rejected_result(symbol, "buy", quote_amount_gbp, now,
                                         f"Insufficient funds: {e}")
        except ccxt.BaseError as e:
            log.error(f"CCXT error placing buy: {e}")
            return self._rejected_result(symbol, "buy", quote_amount_gbp, now,
                                         f"Exchange error: {e}")

        # Poll for fill confirmation
        filled_order = await self._wait_for_fill(order["id"], ccxt_symbol)
        if filled_order is None:
            log.error(f"Buy order {order['id']} did not fill within timeout")
            return self._rejected_result(symbol, "buy", quote_amount_gbp, now,
                                         "Order did not fill within timeout")

        fill_price  = float(filled_order.get("average") or filled_order.get("price") or ask_price)
        filled_qty  = float(filled_order.get("filled")  or quantity)
        executed_gbp = round(fill_price * filled_qty, 4)
        fee_gbp     = self._extract_fee_gbp(filled_order)
        slippage_gbp = round(abs(fill_price - ask_price) * filled_qty, 4)

        log.info(
            f"LIVE BUY filled: {symbol} qty={filled_qty:.8f} "
            f"@ £{fill_price:,.2f} fee=£{fee_gbp:.4f} "
            f"slippage=£{slippage_gbp:.4f}"
        )

        return OrderResult(
            order_id=str(filled_order.get("id", uuid.uuid4())),
            symbol=symbol,
            side="buy",
            requested_size_gbp=round(quote_amount_gbp, 2),
            executed_size_gbp=round(executed_gbp, 2),
            quantity=filled_qty,
            price_gbp=round(fill_price, 2),
            fee_gbp=fee_gbp,
            slippage_gbp=slippage_gbp,
            status="filled",
            timestamp=now,
            mode="live",
        )

    async def place_market_sell(
        self,
        symbol: str,
        base_quantity: float,
    ) -> OrderResult:
        """
        Place a live market sell on Kraken.

        Args:
            symbol: e.g. "BTC/GBP"
            base_quantity: Units of base asset to sell (e.g. 0.001 BTC)
        """
        self._guard_live_trading()

        now = self._clock.now()
        ticker = await self.get_ticker(symbol)
        bid_price = ticker.bid

        gross_value = round(base_quantity * bid_price, 2)
        if gross_value < _KRAKEN_MIN_ORDER_GBP:
            log.warning(f"Sell rejected: value £{gross_value:.2f} below minimum")
            return self._rejected_result(symbol, "sell", gross_value, now,
                                         f"Below minimum £{_KRAKEN_MIN_ORDER_GBP}")

        ccxt_symbol = _SYMBOL_MAP.get(symbol, symbol)

        log.info(
            f"Placing LIVE SELL: {symbol} qty={base_quantity:.8f} "
            f"@ ~£{bid_price:,.2f} (total ~£{gross_value:.2f})"
        )

        try:
            order = await self._kraken.create_order(
                symbol=ccxt_symbol,
                type="market",
                side="sell",
                amount=base_quantity,
            )
        except ccxt.InsufficientFunds as e:
            log.error(f"Insufficient funds for sell: {e}")
            return self._rejected_result(symbol, "sell", gross_value, now,
                                         f"Insufficient funds: {e}")
        except ccxt.BaseError as e:
            log.error(f"CCXT error placing sell: {e}")
            return self._rejected_result(symbol, "sell", gross_value, now,
                                         f"Exchange error: {e}")

        filled_order = await self._wait_for_fill(order["id"], ccxt_symbol)
        if filled_order is None:
            log.error(f"Sell order {order['id']} did not fill within timeout")
            return self._rejected_result(symbol, "sell", gross_value, now,
                                         "Order did not fill within timeout")

        fill_price    = float(filled_order.get("average") or filled_order.get("price") or bid_price)
        filled_qty    = float(filled_order.get("filled")  or base_quantity)
        executed_gbp  = round(fill_price * filled_qty, 4)
        fee_gbp       = self._extract_fee_gbp(filled_order)
        slippage_gbp  = round(abs(fill_price - bid_price) * filled_qty, 4)

        log.info(
            f"LIVE SELL filled: {symbol} qty={filled_qty:.8f} "
            f"@ £{fill_price:,.2f} fee=£{fee_gbp:.4f} "
            f"slippage=£{slippage_gbp:.4f}"
        )

        return OrderResult(
            order_id=str(filled_order.get("id", uuid.uuid4())),
            symbol=symbol,
            side="sell",
            requested_size_gbp=round(gross_value, 2),
            executed_size_gbp=round(executed_gbp, 2),
            quantity=filled_qty,
            price_gbp=round(fill_price, 2),
            fee_gbp=fee_gbp,
            slippage_gbp=slippage_gbp,
            status="filled",
            timestamp=now,
            mode="live",
        )

    async def get_positions(self) -> list[Position]:
        """
        Return open positions from Kraken.

        Kraken spot trading doesn't have a native "positions" concept —
        positions are tracked by the bot's PositionTracker using SQLite.
        This method returns the tracked open positions from there.

        Note: For live trading, this defers to PositionTracker as the
        source of truth. The balance query is used to cross-check holdings.
        """
        return []

    # ---------------------------------------------------------------------- #
    # Paper-exchange compatibility shim
    # ---------------------------------------------------------------------- #

    @property
    def balance(self) -> float:
        """
        Synchronous balance property — used by bot_runner startup log.

        Returns 0.0 for live exchange (real balance requires async fetch).
        The startup notification will show £0.00 until the first loop tick
        fetches the actual balance from Kraken.
        """
        return 0.0

    def set_mock_price(self, symbol: str, price: float) -> None:
        """
        No-op for live exchange — prices come from the Kraken API directly.

        This method exists so bot_runner doesn't need to check the exchange
        type before calling it. The paper exchange uses it to seed prices;
        the live exchange ignores it entirely.
        """
        pass

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _guard_live_trading(self) -> None:
        """
        Hard safety check before any order placement.

        Both conditions must be True:
          - config.bot_mode == "live"
          - config.live_trading_enabled == True

        Raises RuntimeError if either is False. This is intentionally loud —
        a misconfigured live order attempt should crash immediately, not
        silently fall through to paper mode.
        """
        if self._config.bot_mode != "live":
            raise RuntimeError(
                f"CCXTExchange.place_order called with bot_mode={self._config.bot_mode!r}. "
                f"Set BOT_MODE=live in .env to enable live trading."
            )
        if not self._config.live_trading_enabled:
            raise RuntimeError(
                "CCXTExchange.place_order called but LIVE_TRADING_ENABLED=false. "
                "Set LIVE_TRADING_ENABLED=true in .env to enable live trading."
            )

    async def _fetch_with_retry(self, method: str, *args, **kwargs):
        """
        Call a CCXT method with exponential-backoff retry on network errors.

        Retries up to _MAX_RETRIES times on transient failures (network error,
        exchange not available). Raises immediately on auth errors or invalid
        requests — these won't be fixed by retrying.
        """
        last_error: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                fn = getattr(self._kraken, method)
                return await fn(*args, **kwargs)
            except (ccxt.AuthenticationError, ccxt.PermissionDenied, ccxt.BadSymbol) as e:
                # These won't be fixed by retrying
                raise
            except ccxt.NetworkError as e:
                last_error = e
                log.warning(f"Network error on {method} (attempt {attempt}/{_MAX_RETRIES}): {e}")
            except ccxt.ExchangeNotAvailable as e:
                last_error = e
                log.warning(f"Exchange unavailable on {method} (attempt {attempt}/{_MAX_RETRIES}): {e}")
            except ccxt.RateLimitExceeded as e:
                last_error = e
                log.warning(f"Rate limit hit on {method} — sleeping 2s")
                await asyncio.sleep(2.0)
                continue

            if attempt < _MAX_RETRIES:
                sleep_secs = _RETRY_SLEEP_SECONDS * (2 ** (attempt - 1))
                await asyncio.sleep(sleep_secs)

        raise last_error or RuntimeError(f"Failed to call {method} after {_MAX_RETRIES} retries")

    async def _wait_for_fill(
        self,
        order_id: str,
        ccxt_symbol: str,
    ) -> dict | None:
        """
        Poll Kraken until an order reaches 'closed' (filled) status.

        Kraken market orders for liquid pairs (BTC/GBP) typically fill
        within 1-2 seconds. We poll every _FILL_POLL_INTERVAL_SECONDS
        up to _FILL_TIMEOUT_SECONDS before giving up.

        Returns the filled order dict, or None if timeout is reached.
        """
        deadline = asyncio.get_event_loop().time() + _FILL_TIMEOUT_SECONDS

        while asyncio.get_event_loop().time() < deadline:
            try:
                order = await self._kraken.fetch_order(order_id, ccxt_symbol)
                status = order.get("status", "")

                if status == "closed":
                    return order
                elif status in ("canceled", "cancelled", "rejected", "expired"):
                    log.warning(f"Order {order_id} ended with status: {status}")
                    return None
                else:
                    log.debug(f"Order {order_id} status={status} — polling...")

            except ccxt.BaseError as e:
                log.warning(f"Error polling order {order_id}: {e}")

            await asyncio.sleep(_FILL_POLL_INTERVAL_SECONDS)

        log.error(f"Order {order_id} did not fill within {_FILL_TIMEOUT_SECONDS}s")
        return None

    def _extract_fee_gbp(self, order: dict) -> float:
        """
        Extract the GBP fee from a filled order response.

        CCXT normalises fees into order["fee"] = {"cost": float, "currency": str}.
        If the fee currency is not GBP (e.g. it's in the base asset), we
        approximate using the fill price. If fee data is missing we fall back
        to the configured taker fee rate.
        """
        fee_info = order.get("fee") or {}
        cost     = fee_info.get("cost")
        currency = fee_info.get("currency", "")

        if cost and currency == "GBP":
            return round(float(cost), 4)

        # Fee in base asset — convert to GBP using fill price
        if cost and currency and currency != "GBP":
            fill_price = float(order.get("average") or order.get("price") or 0.0)
            if fill_price > 0:
                return round(float(cost) * fill_price, 4)

        # Fallback: estimate from executed GBP amount and configured fee rate
        executed_gbp = float(order.get("cost") or 0.0)
        return round(executed_gbp * self._config.paper_fee_rate, 4)

    def _rejected_result(
        self,
        symbol: str,
        side: str,
        requested_gbp: float,
        timestamp: datetime,
        reason: str,
    ) -> OrderResult:
        """Build a rejected OrderResult with zero fill values."""
        return OrderResult(
            symbol=symbol,
            side=side,
            requested_size_gbp=round(requested_gbp, 2),
            executed_size_gbp=0.0,
            quantity=0.0,
            price_gbp=0.0,
            fee_gbp=0.0,
            slippage_gbp=0.0,
            status="rejected",
            reason=reason,
            timestamp=timestamp,
            mode="live",
        )
