"""
Portfolio manager — tracks GBP balance and bucket allocations.

Maintains the split between:
  - Core bucket (70% by default): used for BTC/ETH/SOL trades
  - Reserve bucket (30%): held back as a buffer

The portfolio manager does not place orders — it tracks state and answers
balance queries used by the risk manager and position sizer.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import BalanceSnapshot, OrderResult, Position

log = logging.getLogger(__name__)


class PortfolioManager:
    """
    Tracks capital allocation and updates balances after trade execution.

    The portfolio manager works alongside the exchange — the exchange tracks
    the raw GBP balance, while the portfolio manager tracks the logical split
    between core and reserve buckets.

    In Phase 1 the portfolio manager maintains its own shadow balance that
    mirrors the paper exchange. In Phase 6, the exchange balance becomes the
    source of truth and this class fetches from it.
    """

    def __init__(self, config: BotConfig, clock: Clock) -> None:
        """
        Initialise the portfolio manager.

        Args:
            config: Bot configuration (starting balance, allocation percentages).
            clock: Clock instance for timestamps.
        """
        self._config = config
        self._clock = clock
        self._total_gbp: float = round(config.paper_starting_balance_gbp, 2)
        self._core_deployed_gbp: float = 0.0
        self._all_time_realised_pnl: float = 0.0
        self._today_realised_pnl: float = 0.0
        self._today_date: datetime = clock.now().date()

        log.info(
            f"PortfolioManager initialised — "
            f"total=£{self._total_gbp:.2f} "
            f"core_allocated=£{self.get_core_allocated_gbp():.2f} "
            f"reserve=£{self.get_reserve_gbp():.2f}"
        )

    # ---------------------------------------------------------------------- #
    # Balance queries
    # ---------------------------------------------------------------------- #

    def get_core_allocated_gbp(self) -> float:
        """Total GBP allocated to the core engine (deployed + available)."""
        return round(self._total_gbp * self._config.core_allocation_pct, 2)

    def get_core_available_gbp(self) -> float:
        """GBP available within the core bucket for new trades."""
        available = self.get_core_allocated_gbp() - self._core_deployed_gbp
        return round(max(0.0, available), 2)

    def get_reserve_gbp(self) -> float:
        """GBP held in the reserve bucket."""
        return round(self._total_gbp - self.get_core_allocated_gbp(), 2)

    def get_balance_snapshot(self) -> BalanceSnapshot:
        """Return a point-in-time snapshot of the portfolio balance."""
        return BalanceSnapshot(
            total_gbp=round(self._total_gbp, 2),
            available_gbp=self.get_core_available_gbp(),
            core_allocated_gbp=self.get_core_allocated_gbp(),
            core_deployed_gbp=round(self._core_deployed_gbp, 2),
            reserve_gbp=self.get_reserve_gbp(),
            timestamp=self._clock.now(),
        )

    def get_daily_loss_gbp(self) -> float:
        """P&L realised today (negative = loss)."""
        self._maybe_reset_daily()
        return round(self._today_realised_pnl, 2)

    def get_all_time_realised_pnl(self) -> float:
        """Total realised P&L since bot started."""
        return round(self._all_time_realised_pnl, 2)

    # ---------------------------------------------------------------------- #
    # State updates
    # ---------------------------------------------------------------------- #

    def on_trade_executed(self, result: OrderResult) -> None:
        """
        Update deployed capital after a buy order fills.

        Called by bot_runner after a successful buy. Updates core_deployed_gbp
        to reflect capital now locked in an open position.

        Args:
            result: The filled OrderResult from the exchange.
        """
        if result.status != "filled":
            return

        if result.side == "buy":
            cost = result.executed_size_gbp + result.fee_gbp
            self._core_deployed_gbp = round(self._core_deployed_gbp + cost, 2)
            log.debug(f"Portfolio: deployed +£{cost:.2f} → total deployed £{self._core_deployed_gbp:.2f}")

    def on_position_closed(self, position: Position) -> None:
        """
        Update balances after a position closes.

        Releases deployed capital and records the realised P&L. The actual
        GBP credit from the sell is handled by the exchange; this method
        tracks the logical accounting.

        Args:
            position: The closed Position object with realised_pnl_gbp set.
        """
        # Release the original deployed cost from the position
        original_cost = round(
            position.quantity * position.average_entry_gbp, 2
        )
        self._core_deployed_gbp = round(
            max(0.0, self._core_deployed_gbp - original_cost), 2
        )

        # Record realised P&L
        pnl = round(position.realised_pnl_gbp, 2)
        self._all_time_realised_pnl = round(self._all_time_realised_pnl + pnl, 2)

        self._maybe_reset_daily()
        self._today_realised_pnl = round(self._today_realised_pnl + pnl, 2)

        # Update total balance with the P&L (exchange already has the cash)
        self._total_gbp = round(self._total_gbp + pnl, 2)

        log.info(
            f"Portfolio: position closed pnl=£{pnl:+.2f} "
            f"all_time=£{self._all_time_realised_pnl:+.2f} "
            f"deployed=£{self._core_deployed_gbp:.2f}"
        )

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _maybe_reset_daily(self) -> None:
        """Reset daily P&L counter if the date has rolled over."""
        today = self._clock.now().date()
        if today != self._today_date:
            log.info(f"New trading day — resetting daily P&L (was £{self._today_realised_pnl:+.2f})")
            self._today_realised_pnl = 0.0
            self._today_date = today
