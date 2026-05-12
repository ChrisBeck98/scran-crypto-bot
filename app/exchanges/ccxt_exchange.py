"""
Live Kraken exchange connector via CCXT.

Phase 6 implementation stub. All methods raise NotImplementedError.

Important notes for Phase 6 implementation:
  - Kraken uses "XBT" internally, not "BTC". CCXT normalises most symbols
    but pair name mapping (e.g. XXBTZGBP vs BTC/GBP) must be explicitly
    tested before any orders are placed.
  - Two guards must both be True before any order is placed:
      config.live_trading_enabled == True
      config.bot_mode == "live"
  - Rate limits: Kraken REST API allows ~1 request/second for non-Pro.
    CCXT's built-in rate limiter should be enabled.
  - Order status polling: Kraken orders are not always immediately filled.
    Implement a polling loop with timeout rather than assuming instant fill.
"""

from __future__ import annotations

import logging

from app.core.models import BalanceSnapshot, OrderResult, Position, Ticker
from app.exchanges.base_exchange import BaseExchange

log = logging.getLogger(__name__)


class CCXTExchange(BaseExchange):
    """
    Live Kraken connector via CCXT.

    Note: Kraken uses XBT internally, not BTC. CCXT normalises most of this
    but pair name mapping must be explicitly tested before use.

    LIVE_TRADING_ENABLED must be True and BOT_MODE must be "live" before
    any orders are placed. Both checks must happen inside each order method.

    Implemented in Phase 6.
    """

    async def get_balance(self) -> BalanceSnapshot:
        """Fetch live GBP balance from Kraken. Phase 6."""
        raise NotImplementedError("CCXTExchange not implemented until Phase 6")

    async def get_ticker(self, symbol: str) -> Ticker:
        """Fetch live ticker from Kraken. Phase 6."""
        raise NotImplementedError("CCXTExchange not implemented until Phase 6")

    async def place_market_buy(self, symbol: str, quote_amount_gbp: float) -> OrderResult:
        """
        Place a live market buy on Kraken via CCXT.

        Both config.live_trading_enabled and config.bot_mode == 'live' must be
        True. If either guard fails, raise RuntimeError — never place an
        accidental live order. Phase 6.
        """
        raise NotImplementedError("CCXTExchange not implemented until Phase 6")

    async def place_market_sell(self, symbol: str, base_quantity: float) -> OrderResult:
        """Place a live market sell on Kraken via CCXT. Phase 6."""
        raise NotImplementedError("CCXTExchange not implemented until Phase 6")

    async def get_positions(self) -> list[Position]:
        """Return open positions from Kraken account. Phase 6."""
        raise NotImplementedError("CCXTExchange not implemented until Phase 6")
