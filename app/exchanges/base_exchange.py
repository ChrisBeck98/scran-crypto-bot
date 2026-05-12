"""
Abstract base class for all exchange implementations.

Both PaperExchange and CCXTExchange implement this interface. The rest of the
bot only depends on BaseExchange — never on concrete implementations directly.
This makes swapping paper → live trivial and keeps tests isolated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.core.models import BalanceSnapshot, OrderResult, Position, Ticker


class BaseExchange(ABC):
    """
    Exchange interface.

    All order-placing methods are async because live exchange calls involve
    network I/O. Paper exchange is also async for interface consistency.
    """

    @abstractmethod
    async def get_balance(self) -> BalanceSnapshot:
        """Return the current balance split by allocation bucket."""
        ...

    @abstractmethod
    async def get_ticker(self, symbol: str) -> Ticker:
        """
        Return the current ticker for a symbol.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
        """
        ...

    @abstractmethod
    async def place_market_buy(self, symbol: str, quote_amount_gbp: float) -> OrderResult:
        """
        Place a market buy order for a given GBP amount.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            quote_amount_gbp: GBP amount to spend (before fees/slippage).
        """
        ...

    @abstractmethod
    async def place_market_sell(self, symbol: str, base_quantity: float) -> OrderResult:
        """
        Place a market sell order for a given quantity of base asset.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            base_quantity: Units of base asset to sell (e.g. 0.001 BTC).
        """
        ...

    @abstractmethod
    async def get_positions(self) -> list[Position]:
        """Return all open positions tracked by the exchange."""
        ...
