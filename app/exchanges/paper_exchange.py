"""
Paper exchange — full simulated trading implementation for Phase 1.

Simulates:
  - GBP balance tracking (updated on every fill)
  - Fee: executed_size_gbp * config.paper_fee_rate
  - Slippage on buy: price * (1 + slippage_bps / 10000)   — you pay slightly more
  - Slippage on sell: price * (1 - slippage_bps / 10000)  — you receive slightly less
  - Rejection on insufficient balance
  - Rejection below exchange minimum (£5)

All timestamps use the injected Clock — never datetime.now() directly.
"""

from __future__ import annotations

import logging
import uuid
from datetime import timedelta

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import BalanceSnapshot, OrderResult, Position, Ticker
from app.exchanges.base_exchange import BaseExchange

log = logging.getLogger(__name__)

_EXCHANGE_MINIMUM_GBP = 5.0     # Kraken minimum order size (hardcoded for Phase 1)


class PaperExchange(BaseExchange):
    """
    Simulated exchange for paper trading.

    Maintains an internal GBP balance and a registry of mock prices that must
    be set externally (via set_mock_price) before any trades can execute. This
    mirrors how the real exchange will provide live prices in Phase 4.

    All order results are deterministic given the same price and config — there
    is no randomness in the simulation.
    """

    def __init__(self, config: BotConfig, clock: Clock) -> None:
        """
        Initialise the paper exchange.

        Args:
            config: Bot configuration (fee rate, slippage, starting balance, etc.)
            clock: Clock instance for all timestamps.
        """
        self._config = config
        self._clock = clock
        self._balance_gbp: float = round(config.paper_starting_balance_gbp, 2)
        self._mock_prices: dict[str, float] = {
            "BTC/GBP": 75_500.0,
            "ETH/GBP": 2_800.0,
            "SOL/GBP": 180.0,
            "LINK/GBP": 12.0,
        }
        self._positions: dict[str, Position] = {}  # position_id -> Position

        log.info(
            f"PaperExchange initialised — starting balance: £{self._balance_gbp:.2f}"
        )

    # ---------------------------------------------------------------------- #
    # Price management (paper-mode specific)
    # ---------------------------------------------------------------------- #

    def set_mock_price(self, symbol: str, price: float) -> None:
        """
        Set the simulated market price for a symbol.

        Must be called before any orders for that symbol. In Phase 4, live
        Kraken prices will replace this mechanism.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            price: Mid-market price in GBP.
        """
        self._mock_prices[symbol] = price
        log.debug(f"Mock price set: {symbol} = £{price:,.2f}")

    def _get_price(self, symbol: str) -> float:
        """
        Retrieve the current mock price, raising clearly if not set.

        Args:
            symbol: Market symbol.

        Returns:
            The mock price in GBP.

        Raises:
            ValueError: If no price has been set for this symbol.
        """
        if symbol not in self._mock_prices:
            raise ValueError(
                f"No mock price set for {symbol}. "
                f"Call set_mock_price('{symbol}', price) before trading."
            )
        return self._mock_prices[symbol]

    # ---------------------------------------------------------------------- #
    # BaseExchange interface
    # ---------------------------------------------------------------------- #

    async def get_balance(self) -> BalanceSnapshot:
        """Return a snapshot of the current GBP balance."""
        core_allocated = round(
            self._balance_gbp * self._config.core_allocation_pct, 2
        )
        core_deployed = round(
            sum(
                p.quantity * p.current_price_gbp
                for p in self._positions.values()
                if p.status == "open"
            ),
            2,
        )
        reserve = round(self._balance_gbp - core_allocated, 2)
        available = round(core_allocated - core_deployed, 2)

        return BalanceSnapshot(
            total_gbp=round(self._balance_gbp, 2),
            available_gbp=available,
            core_allocated_gbp=core_allocated,
            core_deployed_gbp=core_deployed,
            reserve_gbp=max(0.0, reserve),
            timestamp=self._clock.now(),
        )

    async def get_ticker(self, symbol: str) -> Ticker:
        """
        Return a simulated ticker from the mock price.

        Bid/ask are ±0.05% of the mid price to simulate a realistic spread.
        In Phase 4 this is replaced by live Kraken data.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
        """
        mid = self._get_price(symbol)
        spread_half = mid * 0.0005    # 0.05% half-spread

        return Ticker(
            symbol=symbol,
            bid=round(mid - spread_half, 2),
            ask=round(mid + spread_half, 2),
            last=round(mid, 2),
            volume_24h=0.0,
            price_change_24h_pct=0.0,
            timestamp=self._clock.now(),
        )

    async def place_market_buy(self, symbol: str, quote_amount_gbp: float) -> OrderResult:
        """
        Execute a simulated market buy.

        Buy mechanics:
          - Effective price = mid * (1 + slippage_bps / 10000)
          - Quantity = quote_amount_gbp / effective_price
          - Fee = quote_amount_gbp * fee_rate
          - Total deducted from balance = quote_amount_gbp + fee
          - Rejected if balance < total cost or quote_amount_gbp < minimum

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            quote_amount_gbp: GBP amount to spend (before fees).
        """
        now = self._clock.now()

        if quote_amount_gbp < _EXCHANGE_MINIMUM_GBP:
            log.warning(
                f"Buy rejected: £{quote_amount_gbp:.2f} below minimum £{_EXCHANGE_MINIMUM_GBP}"
            )
            return OrderResult(
                symbol=symbol,
                side="buy",
                requested_size_gbp=round(quote_amount_gbp, 2),
                executed_size_gbp=0.0,
                quantity=0.0,
                price_gbp=0.0,
                fee_gbp=0.0,
                slippage_gbp=0.0,
                status="rejected",
                reason=f"Below exchange minimum £{_EXCHANGE_MINIMUM_GBP}",
                timestamp=now,
                mode="paper",
            )

        mid_price = self._get_price(symbol)
        slippage_factor = self._config.paper_slippage_bps / 10_000
        effective_price = round(mid_price * (1 + slippage_factor), 2)
        slippage_gbp = round(mid_price * slippage_factor * (quote_amount_gbp / mid_price), 4)

        fee_gbp = round(quote_amount_gbp * self._config.paper_fee_rate, 4)
        total_cost = round(quote_amount_gbp + fee_gbp, 2)

        if total_cost > self._balance_gbp:
            log.warning(
                f"Buy rejected: need £{total_cost:.2f}, have £{self._balance_gbp:.2f}"
            )
            return OrderResult(
                symbol=symbol,
                side="buy",
                requested_size_gbp=round(quote_amount_gbp, 2),
                executed_size_gbp=0.0,
                quantity=0.0,
                price_gbp=0.0,
                fee_gbp=0.0,
                slippage_gbp=0.0,
                status="rejected",
                reason=f"Insufficient balance (need £{total_cost:.2f}, have £{self._balance_gbp:.2f})",
                timestamp=now,
                mode="paper",
            )

        quantity = round(quote_amount_gbp / effective_price, 8)
        self._balance_gbp = round(self._balance_gbp - total_cost, 2)

        log.info(
            f"Paper fill: {symbol} BUY qty={quantity:.6f} @ £{effective_price:,.2f} "
            f"fee=£{fee_gbp:.4f} slippage=£{slippage_gbp:.4f} "
            f"balance=£{self._balance_gbp:.2f}"
        )

        return OrderResult(
            symbol=symbol,
            side="buy",
            requested_size_gbp=round(quote_amount_gbp, 2),
            executed_size_gbp=round(quote_amount_gbp, 2),
            quantity=quantity,
            price_gbp=effective_price,
            fee_gbp=fee_gbp,
            slippage_gbp=slippage_gbp,
            status="filled",
            timestamp=now,
            mode="paper",
        )

    async def place_market_sell(self, symbol: str, base_quantity: float) -> OrderResult:
        """
        Execute a simulated market sell.

        Sell mechanics:
          - Effective price = mid * (1 - slippage_bps / 10000)
          - Gross proceeds = base_quantity * effective_price
          - Fee = gross_proceeds * fee_rate
          - Net proceeds added to balance = gross_proceeds - fee
          - Rejected if base_quantity * mid_price < minimum

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            base_quantity: Units of base asset to sell (e.g. 0.001 BTC).
        """
        now = self._clock.now()

        mid_price = self._get_price(symbol)
        gross_value = round(base_quantity * mid_price, 2)

        if gross_value < _EXCHANGE_MINIMUM_GBP:
            log.warning(
                f"Sell rejected: value £{gross_value:.2f} below minimum £{_EXCHANGE_MINIMUM_GBP}"
            )
            return OrderResult(
                symbol=symbol,
                side="sell",
                requested_size_gbp=round(gross_value, 2),
                executed_size_gbp=0.0,
                quantity=0.0,
                price_gbp=0.0,
                fee_gbp=0.0,
                slippage_gbp=0.0,
                status="rejected",
                reason=f"Below exchange minimum £{_EXCHANGE_MINIMUM_GBP}",
                timestamp=now,
                mode="paper",
            )

        slippage_factor = self._config.paper_slippage_bps / 10_000
        effective_price = round(mid_price * (1 - slippage_factor), 2)
        gross_proceeds = round(base_quantity * effective_price, 2)
        slippage_gbp = round(base_quantity * mid_price * slippage_factor, 4)
        fee_gbp = round(gross_proceeds * self._config.paper_fee_rate, 4)
        net_proceeds = round(gross_proceeds - fee_gbp, 2)

        self._balance_gbp = round(self._balance_gbp + net_proceeds, 2)

        log.info(
            f"Paper fill: {symbol} SELL qty={base_quantity:.6f} @ £{effective_price:,.2f} "
            f"net=£{net_proceeds:.2f} fee=£{fee_gbp:.4f} slippage=£{slippage_gbp:.4f} "
            f"balance=£{self._balance_gbp:.2f}"
        )

        return OrderResult(
            symbol=symbol,
            side="sell",
            requested_size_gbp=round(gross_value, 2),
            executed_size_gbp=round(gross_proceeds, 2),
            quantity=base_quantity,
            price_gbp=effective_price,
            fee_gbp=fee_gbp,
            slippage_gbp=slippage_gbp,
            status="filled",
            timestamp=now,
            mode="paper",
        )

    async def get_positions(self) -> list[Position]:
        """Return all open positions tracked by this paper exchange."""
        return [p for p in self._positions.values() if p.status == "open"]

    # ---------------------------------------------------------------------- #
    # Internal helpers used by bot_runner
    # ---------------------------------------------------------------------- #

    def register_position(self, position: Position) -> None:
        """Track an opened position (called by PositionTracker after open)."""
        self._positions[position.position_id] = position

    def deregister_position(self, position_id: str) -> None:
        """Remove a closed position from tracking."""
        self._positions.pop(position_id, None)

    @property
    def balance(self) -> float:
        """Current GBP balance (read-only)."""
        return self._balance_gbp
