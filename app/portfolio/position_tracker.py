"""
Position tracker — opens, updates, and closes trading positions.

Persists all position state to SQLite. Checks exit conditions on each loop.

Exit condition evaluation order (per spec):
  1. Stop loss hit
  2. Signal reversal (sell signal for an open long)
  3. Trailing stop armed and hit
  4. Take profit hit
  5. Max hold time exceeded
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import timedelta

from app.core.clock import Clock
from app.core.models import ExitConfig, OrderResult, Position, TradeSignal

log = logging.getLogger(__name__)


class PositionTracker:
    """
    Manages the lifecycle of trading positions.

    Positions live in memory (dict) for fast access and are persisted to
    SQLite on every open/update/close for crash recovery.
    """

    def __init__(self, db_conn: sqlite3.Connection, clock: Clock) -> None:
        """
        Initialise the position tracker.

        Args:
            db_conn: Active SQLite connection (from init_db()).
            clock: Clock instance for timestamps.
        """
        self._conn = db_conn
        self._clock = clock
        self._positions: dict[str, Position] = {}
        self._load_open_positions()

    # ---------------------------------------------------------------------- #
    # Lifecycle
    # ---------------------------------------------------------------------- #

    def open_position(
        self,
        order: OrderResult,
        signal: TradeSignal,
        exit_config: ExitConfig,
    ) -> Position:
        """
        Open a new position from a filled buy order.

        Calculates stop loss, take profit, trailing stop arm price, and max
        hold time from the exit config. Persists to SQLite immediately.

        Args:
            order: The filled buy OrderResult.
            signal: The signal that triggered this trade.
            exit_config: Exit configuration snapshot from BotConfig.

        Returns:
            The newly opened Position.
        """
        now = self._clock.now()
        entry_price = order.price_gbp

        stop_loss = round(entry_price * (1 - exit_config.stop_loss_pct), 2)
        take_profit = round(entry_price * (1 + exit_config.take_profit_pct), 2)
        trailing_arm = round(entry_price * (1 + exit_config.trailing_arm_pct), 2)
        max_hold_until = now + timedelta(hours=exit_config.max_hold_hours)

        asset = signal.asset

        position = Position(
            position_id=str(uuid.uuid4()),
            symbol=order.symbol,
            asset=asset,
            quantity=order.quantity,
            average_entry_gbp=entry_price,
            current_price_gbp=entry_price,
            unrealised_pnl_gbp=0.0,
            realised_pnl_gbp=0.0,
            stop_loss_gbp=stop_loss,
            take_profit_gbp=take_profit,
            trailing_stop_arm_gbp=trailing_arm,
            trailing_stop_gbp=None,   # arms later when price crosses trailing_arm
            max_hold_until=max_hold_until,
            opened_at=now,
            status="open",
            signal_id=signal.signal_id,
        )

        self._positions[position.position_id] = position
        self._upsert_position(position)

        log.info(
            f"Position opened: {order.symbol} qty={order.quantity:.6f} "
            f"entry=£{entry_price:,.2f} "
            f"stop=£{stop_loss:,.0f} target=£{take_profit:,.0f} "
            f"max_hold={exit_config.max_hold_hours}h"
        )

        return position

    def update_prices(self, prices: dict[str, float]) -> list[Position]:
        """
        Update current_price_gbp and unrealised P&L for all open positions.

        Also advances the trailing stop high-water mark if price has risen
        above the trailing stop arm price.

        Args:
            prices: Dict of symbol → current price in GBP.

        Returns:
            List of updated Position objects.
        """
        updated = []
        for position in self._get_open():
            price = prices.get(position.symbol)
            if price is None:
                continue

            position.current_price_gbp = price
            position.unrealised_pnl_gbp = round(
                (price - position.average_entry_gbp) * position.quantity, 4
            )

            # Trailing stop logic
            if position.trailing_stop_arm_gbp and price >= position.trailing_stop_arm_gbp:
                # Trailing stop is armed — update the stop level upward
                from app.config import BotConfig  # avoid circular at module level
                # The trailing stop lives at (current_price * (1 - trailing_stop_pct))
                # We need the trailing stop pct — read it from a default for now
                # Phase 3: pass config into position tracker properly
                trailing_stop_pct = 0.03   # default from config
                new_trailing = round(price * (1 - trailing_stop_pct), 2)
                if position.trailing_stop_gbp is None or new_trailing > position.trailing_stop_gbp:
                    position.trailing_stop_gbp = new_trailing
                    log.debug(
                        f"Trailing stop updated: {position.symbol} stop=£{new_trailing:,.2f}"
                    )

            self._upsert_position(position)
            updated.append(position)

        return updated

    def check_exits(
        self,
        current_prices: dict[str, float],
        current_signals: list[TradeSignal],
    ) -> list[tuple[Position, str]]:
        """
        Check all open positions for exit conditions.

        Evaluation order (per spec):
          1. Stop loss hit
          2. Signal reversal (sell signal for the asset)
          3. Trailing stop armed and hit
          4. Take profit hit
          5. Max hold time exceeded

        Args:
            current_prices: Dict of symbol → current GBP price.
            current_signals: Signals generated this loop (used for reversal check).

        Returns:
            List of (position, exit_reason) tuples for positions that should close.
        """
        exits = []
        now = self._clock.now()

        # Build set of symbols with active sell signals for reversal check
        sell_signal_symbols = {
            s.symbol for s in current_signals if s.side == "sell"
        }

        for position in self._get_open():
            price = current_prices.get(position.symbol)
            if price is None:
                log.warning(f"No price for {position.symbol} during exit check")
                continue

            # 1. Stop loss
            if price <= position.stop_loss_gbp:
                log.info(
                    f"Stop loss triggered: {position.symbol} "
                    f"price=£{price:,.2f} stop=£{position.stop_loss_gbp:,.2f}"
                )
                exits.append((position, "stop_loss"))
                continue

            # 2. Signal reversal
            if position.symbol in sell_signal_symbols:
                log.info(f"Signal reversal: sell signal for open {position.symbol} position")
                exits.append((position, "signal_reversal"))
                continue

            # 3. Trailing stop (only if armed)
            if (
                position.trailing_stop_gbp is not None
                and price <= position.trailing_stop_gbp
            ):
                log.info(
                    f"Trailing stop hit: {position.symbol} "
                    f"price=£{price:,.2f} trailing_stop=£{position.trailing_stop_gbp:,.2f}"
                )
                exits.append((position, "trailing_stop"))
                continue

            # 4. Take profit
            if price >= position.take_profit_gbp:
                log.info(
                    f"Take profit hit: {position.symbol} "
                    f"price=£{price:,.2f} target=£{position.take_profit_gbp:,.2f}"
                )
                exits.append((position, "take_profit"))
                continue

            # 5. Max hold time
            if now >= position.max_hold_until:
                log.info(
                    f"Max hold time exceeded: {position.symbol} "
                    f"opened={position.opened_at.isoformat()}"
                )
                exits.append((position, "max_hold_time"))
                continue

        return exits

    def close_position(
        self, position_id: str, close_price: float, reason: str
    ) -> Position:
        """
        Mark a position as closed and persist to SQLite.

        Does not execute any orders — the bot_runner handles that. This method
        just updates the position state after the sell has been confirmed.

        Args:
            position_id: ID of the position to close.
            close_price: Effective sell fill price in GBP.
            reason: Exit reason string (e.g. "stop_loss", "take_profit").

        Returns:
            The closed Position with realised_pnl_gbp and closed_at set.

        Raises:
            KeyError: If position_id is not found.
        """
        position = self._positions[position_id]
        now = self._clock.now()

        realised_pnl = round(
            (close_price - position.average_entry_gbp) * position.quantity, 4
        )

        position.status = "closed"
        position.closed_at = now
        position.close_reason = reason
        position.current_price_gbp = close_price
        position.realised_pnl_gbp = realised_pnl
        position.unrealised_pnl_gbp = 0.0

        self._upsert_position(position)

        log.info(
            f"Position closed: {position.symbol} reason={reason} "
            f"pnl=£{realised_pnl:+.4f}"
        )

        return position

    def get_open_positions(self) -> list[Position]:
        """Return all currently open positions."""
        return list(self._get_open())

    def get_position(self, position_id: str) -> Position | None:
        """Return a position by ID, or None if not found."""
        return self._positions.get(position_id)

    # ---------------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------------- #

    def _get_open(self):
        """Iterate over open positions."""
        return (p for p in self._positions.values() if p.status == "open")

    def _load_open_positions(self) -> None:
        """
        Reload open positions from SQLite on startup.

        Allows the bot to resume after a crash without losing position state.
        """
        try:
            rows = self._conn.execute(
                "SELECT * FROM positions WHERE status = 'open'"
            ).fetchall()
            for row in rows:
                position = self._row_to_position(dict(row))
                self._positions[position.position_id] = position
            if rows:
                log.info(f"Resumed {len(rows)} open position(s) from database")
        except Exception as e:
            log.error(f"Failed to load open positions from database: {e}")

    def _upsert_position(self, position: Position) -> None:
        """Persist a position to SQLite (insert or replace)."""
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO positions (
                    id, symbol, asset, quantity, average_entry_gbp,
                    current_price_gbp, unrealised_pnl_gbp, realised_pnl_gbp,
                    stop_loss_gbp, take_profit_gbp, trailing_stop_arm_gbp,
                    trailing_stop_gbp, max_hold_until, opened_at, closed_at,
                    status, close_reason, signal_id
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    position.position_id,
                    position.symbol,
                    position.asset,
                    position.quantity,
                    position.average_entry_gbp,
                    position.current_price_gbp,
                    position.unrealised_pnl_gbp,
                    position.realised_pnl_gbp,
                    position.stop_loss_gbp,
                    position.take_profit_gbp,
                    position.trailing_stop_arm_gbp,
                    position.trailing_stop_gbp,
                    position.max_hold_until.isoformat(),
                    position.opened_at.isoformat(),
                    position.closed_at.isoformat() if position.closed_at else None,
                    position.status,
                    position.close_reason,
                    position.signal_id,
                ),
            )
            self._conn.commit()
        except Exception as e:
            log.error(f"Failed to persist position {position.position_id}: {e}")

    @staticmethod
    def _row_to_position(row: dict) -> Position:
        """Convert a SQLite row dict to a Position model."""
        from datetime import datetime, timezone

        def parse_dt(s: str | None) -> datetime | None:
            if s is None:
                return None
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt

        return Position(
            position_id=row["id"],
            symbol=row["symbol"],
            asset=row["asset"],
            quantity=row["quantity"],
            average_entry_gbp=row["average_entry_gbp"],
            current_price_gbp=row["current_price_gbp"],
            unrealised_pnl_gbp=row["unrealised_pnl_gbp"] or 0.0,
            realised_pnl_gbp=row["realised_pnl_gbp"] or 0.0,
            stop_loss_gbp=row["stop_loss_gbp"],
            take_profit_gbp=row["take_profit_gbp"],
            trailing_stop_arm_gbp=row["trailing_stop_arm_gbp"],
            trailing_stop_gbp=row["trailing_stop_gbp"],
            max_hold_until=parse_dt(row["max_hold_until"]),
            opened_at=parse_dt(row["opened_at"]),
            closed_at=parse_dt(row["closed_at"]),
            status=row["status"],
            close_reason=row["close_reason"],
            signal_id=row["signal_id"],
        )
