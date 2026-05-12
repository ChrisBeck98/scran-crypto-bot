"""
P&L calculator for open and closed positions.

Calculates unrealised P&L for open positions and realised P&L when positions
close. Fees are included in cost basis — they reduce the effective gain.
"""

from __future__ import annotations

import logging

from app.core.models import PortfolioPnL, Position

log = logging.getLogger(__name__)


class PnLCalculator:
    """
    Calculates profit and loss for individual positions and the portfolio.

    All calculations use the position's average_entry_gbp which already
    includes the buy-side fee in the cost basis (fee increases the cost, so
    it reduces the gain on disposal).
    """

    def calculate_unrealised(self, position: Position, current_price: float) -> float:
        """
        Calculate unrealised P&L for an open position.

        P&L = (current_price - average_entry_gbp) * quantity

        Note: This is gross unrealised P&L. Sell-side fees are not deducted
        until the position actually closes (since we don't know the exact
        fill price yet).

        Args:
            position: The open position.
            current_price: Current market price in GBP.

        Returns:
            Unrealised P&L in GBP (positive = profit, negative = loss).
        """
        pnl = (current_price - position.average_entry_gbp) * position.quantity
        return round(pnl, 4)

    def calculate_realised(self, position: Position, close_price: float) -> float:
        """
        Calculate the realised P&L when a position closes.

        Realised P&L = gross proceeds (after sell slippage + fee) minus the
        total cost basis (buy amount + buy fee).

        This is called by the position tracker after computing the actual fill.
        The close_price here is the effective sell price after sell-side slippage.

        Args:
            position: The position being closed (must include original cost).
            close_price: Effective sell fill price in GBP (after slippage).

        Returns:
            Realised P&L in GBP.
        """
        cost_basis = position.average_entry_gbp * position.quantity
        gross_proceeds = close_price * position.quantity
        pnl = gross_proceeds - cost_basis
        return round(pnl, 4)

    def calculate_portfolio_pnl(
        self,
        positions: list[Position],
        current_prices: dict[str, float],
    ) -> PortfolioPnL:
        """
        Aggregate unrealised P&L across all open positions.

        Args:
            positions: List of open Position objects.
            current_prices: Dict of symbol → current GBP price.

        Returns:
            PortfolioPnL with summed unrealised P&L and position count.
        """
        total_unrealised = 0.0

        for position in positions:
            price = current_prices.get(position.symbol)
            if price is None:
                log.warning(
                    f"No price for {position.symbol} in calculate_portfolio_pnl — skipping"
                )
                continue
            total_unrealised += self.calculate_unrealised(position, price)

        return PortfolioPnL(
            unrealised_gbp=round(total_unrealised, 2),
            position_count=len(positions),
        )
