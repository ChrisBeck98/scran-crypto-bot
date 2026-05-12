"""
Risk manager — evaluates trade signals against portfolio state and risk rules.

Phase 2: all rules implemented. Called by bot_runner before every order.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.config import BotConfig
from app.core.clock import Clock, RealClock
from app.core.models import RiskDecision, Ticker, TradeSignal
from app.risk.position_sizer import PositionSizer
from app.risk.rules import (
    check_asset_exposure,
    check_daily_loss_limit,
    check_kill_switch,
    check_max_trade_size,
    check_max_trades_per_day,
    check_min_trade_size,
    check_portfolio_exposure,
    check_price_staleness,
    check_pump_filter,
    check_symbol_allowlist,
)

log = logging.getLogger(__name__)


class RiskManager:
    """
    Central risk gate — must approve every trade before execution.

    evaluate() is the single entry point. Returns a RiskDecision.
    If allowed=False, the trade must not proceed. The adjusted_size_gbp
    may be reduced from the originally requested size by exposure checks.

    Rules evaluated in order (first rejection wins):
      1.  Kill switch active → reject
      2.  Daily loss limit breached → reject
      3.  Price data stale → reject
      4.  Symbol not in allowlist → reject
      5.  Asset exposure would exceed cap → reject or reduce size
      6.  Portfolio (core bucket) exposure would exceed cap → reject or reduce
      7.  24h price pump too extreme → reject (buy signals only)
      8.  Daily trade count exceeded → reject
      9.  Trade size below minimum → reject
      10. Trade size above per-trade cap → reduce to cap
    """

    def __init__(self, config: BotConfig, clock: Clock | None = None) -> None:
        self._config = config
        self._clock = clock or RealClock()
        self._sizer = PositionSizer()
        self._trades_today: int = 0
        self._today_date = self._clock.now().date()

    # ---------------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------------- #

    def evaluate(
        self,
        signal: TradeSignal,
        portfolio,                      # PortfolioManager
        ticker: Ticker | None = None,   # used for staleness + pump checks
        position_tracker=None,          # used for per-asset exposure
    ) -> RiskDecision:
        """
        Evaluate a signal against all risk rules.

        Args:
            signal: The trade signal to evaluate.
            portfolio: PortfolioManager for balance/exposure queries.
            ticker: Current market ticker for this symbol (may be None if
                    prices haven't been fetched yet — triggers staleness reject).
            position_tracker: PositionTracker for per-asset exposure calculation.
                              If None, asset exposure check is skipped with a warning.

        Returns:
            RiskDecision with allowed status, adjusted size, and reason.
        """
        self._maybe_reset_daily()

        log.info(
            f"Risk evaluating: {signal.symbol} {signal.side.upper()} "
            f"confidence={signal.confidence:.2f}"
        )

        cfg = self._config
        balance = portfolio.get_balance_snapshot()
        warnings: list[str] = []

        # ------------------------------------------------------------------ #
        # 1. Kill switch
        # ------------------------------------------------------------------ #
        ok, reason = check_kill_switch(cfg.kill_switch)
        if not ok:
            return self._reject(reason)

        # ------------------------------------------------------------------ #
        # 2. Daily loss limit
        # ------------------------------------------------------------------ #
        ok, reason = check_daily_loss_limit(
            daily_pnl_gbp=portfolio.get_daily_loss_gbp(),
            total_gbp=balance.total_gbp,
            max_daily_loss_pct=cfg.global_max_daily_loss_pct,
        )
        if not ok:
            return self._reject(reason)

        # ------------------------------------------------------------------ #
        # 3. Price staleness
        # ------------------------------------------------------------------ #
        if ticker is None:
            return self._reject(
                f"No price data available for {signal.symbol} — "
                "cannot evaluate trade safely"
            )

        price_age = (self._clock.now() - ticker.timestamp).total_seconds()
        ok, reason = check_price_staleness(price_age, cfg.price_staleness_seconds)
        if not ok:
            return self._reject(reason)

        # ------------------------------------------------------------------ #
        # 4. Symbol allowlist
        # ------------------------------------------------------------------ #
        ok, reason = check_symbol_allowlist(signal.symbol, cfg.core_allowed_symbols)
        if not ok:
            return self._reject(reason)

        # ------------------------------------------------------------------ #
        # Initial size from position sizer
        # ------------------------------------------------------------------ #
        size = self._sizer.calculate_size_gbp(
            available_gbp=portfolio.get_core_available_gbp(),
            confidence=signal.confidence,
            max_trade_pct=cfg.core_max_trade_pct,
            min_trade_gbp=cfg.core_min_trade_gbp,
            max_trade_gbp=cfg.core_max_trade_gbp,
        )

        # ------------------------------------------------------------------ #
        # 5. Asset exposure cap
        # ------------------------------------------------------------------ #
        if position_tracker is not None:
            current_asset_exposure = self._get_asset_exposure(
                signal.symbol, position_tracker, ticker.last
            )
            ok, size, reason = check_asset_exposure(
                current_exposure_gbp=current_asset_exposure,
                trade_size_gbp=size,
                total_gbp=balance.total_gbp,
                max_exposure_pct=cfg.core_max_asset_exposure_pct,
                min_trade_gbp=cfg.core_min_trade_gbp,
            )
            if not ok:
                return self._reject(reason)
            if reason:
                warnings.append(reason)
        else:
            log.warning("Risk: position_tracker not provided — skipping asset exposure check")

        # ------------------------------------------------------------------ #
        # 6. Portfolio (core bucket) exposure
        # ------------------------------------------------------------------ #
        ok, size, reason = check_portfolio_exposure(
            core_deployed_gbp=balance.core_deployed_gbp,
            trade_size_gbp=size,
            core_allocated_gbp=balance.core_allocated_gbp,
            min_trade_gbp=cfg.core_min_trade_gbp,
        )
        if not ok:
            return self._reject(reason)
        if reason:
            warnings.append(reason)

        # ------------------------------------------------------------------ #
        # 7. 24h pump filter (buy signals only)
        # ------------------------------------------------------------------ #
        if signal.side == "buy":
            ok, reason = check_pump_filter(
                price_change_24h_pct=ticker.price_change_24h_pct,
                max_pump_pct=cfg.max_24h_pump_pct,
            )
            if not ok:
                return self._reject(reason)

        # ------------------------------------------------------------------ #
        # 8. Daily trade count
        # ------------------------------------------------------------------ #
        ok, reason = check_max_trades_per_day(self._trades_today, cfg.max_trades_per_day)
        if not ok:
            return self._reject(reason)

        # ------------------------------------------------------------------ #
        # 9. Min trade size (after all reductions)
        # ------------------------------------------------------------------ #
        ok, reason = check_min_trade_size(size, cfg.core_min_trade_gbp)
        if not ok:
            return self._reject(reason)

        # ------------------------------------------------------------------ #
        # 10. Max trade size cap (backstop)
        # ------------------------------------------------------------------ #
        ok, size, reason = check_max_trade_size(size, cfg.core_max_trade_gbp)
        if reason:
            warnings.append(reason)

        # ------------------------------------------------------------------ #
        # Approved
        # ------------------------------------------------------------------ #
        log.info(f"Risk check: ALLOWED size=£{size:.2f}" +
                 (f" warnings={warnings}" if warnings else ""))

        return RiskDecision(
            allowed=True,
            adjusted_size_gbp=round(size, 2),
            reason="All risk checks passed",
            warnings=warnings,
        )

    def record_trade(self) -> None:
        """
        Increment today's trade counter.

        Must be called by bot_runner after every successfully filled order.
        """
        self._maybe_reset_daily()
        self._trades_today += 1
        log.debug(f"Risk: trades today = {self._trades_today}")

    def get_trades_today(self) -> int:
        """Return the number of trades executed today."""
        self._maybe_reset_daily()
        return self._trades_today

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _reject(self, reason: str) -> RiskDecision:
        log.warning(f"Risk check: REJECTED — {reason}")
        return RiskDecision(allowed=False, adjusted_size_gbp=0.0, reason=reason)

    def _maybe_reset_daily(self) -> None:
        """Reset the daily trade counter when the date rolls over."""
        today = self._clock.now().date()
        if today != self._today_date:
            log.info(
                f"Risk: new trading day — resetting trade counter "
                f"(was {self._trades_today})"
            )
            self._trades_today = 0
            self._today_date = today

    def _get_asset_exposure(
        self,
        symbol: str,
        position_tracker,
        current_price: float,
    ) -> float:
        """
        Calculate current GBP exposure in a specific asset.

        Sums quantity * current_price for all open positions in this symbol.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            position_tracker: PositionTracker instance.
            current_price: Current market price for the asset.

        Returns:
            Total GBP currently deployed in this asset.
        """
        total = 0.0
        for position in position_tracker.get_open_positions():
            if position.symbol == symbol:
                total += position.quantity * current_price
        return round(total, 2)
