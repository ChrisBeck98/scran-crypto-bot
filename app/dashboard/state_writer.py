"""
State writer — builds and writes the bot_state.json snapshot each loop.

Phase 5 adds the React dashboard that reads this file. In Phase 1 the file
is written every loop for basic monitoring.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import PortfolioPnL
from app.core.state_manager import StateManager
from app.portfolio.cgt_tracker import CGTTracker
from app.portfolio.portfolio_manager import PortfolioManager
from app.portfolio.position_tracker import PositionTracker

log = logging.getLogger(__name__)


def build_state_snapshot(
    config: BotConfig,
    portfolio: PortfolioManager,
    position_tracker: PositionTracker,
    portfolio_pnl: PortfolioPnL,
    cgt_tracker: CGTTracker,
    clock: Clock,
    recent_trades: list[dict] | None = None,
    recent_signals: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Build the full state snapshot dict written to bot_state.json.

    Args:
        config: Bot configuration.
        portfolio: Portfolio manager for balance data.
        position_tracker: For open position list.
        portfolio_pnl: Calculated P&L this loop.
        cgt_tracker: For CGT summary.
        clock: Clock for the updated_at timestamp.
        recent_trades: Last few trade dicts for the dashboard.
        recent_signals: Last few signal dicts for the dashboard.

    Returns:
        Dict matching the bot_state.json schema.
    """
    balance = portfolio.get_balance_snapshot()
    cgt_summary = cgt_tracker.get_cgt_summary()
    open_positions = position_tracker.get_open_positions()

    positions_json = [
        {
            "position_id": p.position_id,
            "symbol": p.symbol,
            "quantity": p.quantity,
            "entry_gbp": p.average_entry_gbp,
            "current_gbp": p.current_price_gbp,
            "unrealised_pnl_gbp": p.unrealised_pnl_gbp,
            "stop_gbp": p.stop_loss_gbp,
            "target_gbp": p.take_profit_gbp,
            "opened_at": p.opened_at.isoformat(),
        }
        for p in open_positions
    ]

    return {
        "updated_at": clock.now().isoformat(),
        "mode": config.bot_mode,
        "kill_switch": config.kill_switch,
        "total_equity_gbp": balance.total_gbp,
        "cash_gbp": round(balance.total_gbp - balance.core_deployed_gbp, 2),
        "daily_pnl_gbp": round(portfolio.get_daily_loss_gbp(), 2),
        "all_time_pnl_gbp": round(portfolio.get_all_time_realised_pnl(), 2),
        "realised_pnl_gbp": round(portfolio.get_all_time_realised_pnl(), 2),
        "unrealised_pnl_gbp": round(portfolio_pnl.unrealised_gbp, 2),
        "core": {
            "allocated_gbp": balance.core_allocated_gbp,
            "deployed_gbp": balance.core_deployed_gbp,
            "pnl_gbp": round(portfolio_pnl.unrealised_gbp, 2),
            "open_positions": positions_json,
        },
        "risk": {
            "trading_allowed": not config.kill_switch,
            "daily_loss_limit_hit": False,   # Phase 2 populates this
            "kill_switch": config.kill_switch,
            "last_check": clock.now().isoformat(),
        },
        "recent_trades": recent_trades or [],
        "recent_signals": recent_signals or [],
        "cgt_summary": {
            "total_gains_gbp": cgt_summary.total_gains_gbp,
            "total_losses_gbp": cgt_summary.total_losses_gbp,
            "net_gain_gbp": cgt_summary.net_gain_gbp,
            "disposal_count": cgt_summary.disposal_count,
        },
    }
