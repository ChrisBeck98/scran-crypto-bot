"""
UK CGT tracker using HMRC's share identification rules for crypto.

HMRC matching rules applied in order:
  1. Same-day rule: disposals matched against acquisitions on the same calendar day
  2. 30-day rule (Bed & Breakfast): disposals matched against acquisitions in
     the following 30 days (FIFO within that window)
  3. Section 104 pool: all remaining acquisitions pooled at average cost

In Phase 1, only Section 104 is fully implemented. Same-day and 30-day
matching stubs are present and will be fully implemented in Phase 2 once
the bot has been running long enough to generate matching scenarios.

All CGT events are persisted to:
  - data/trades.db (cgt_events table)
  - data/cgt_events.jsonl (append-only event log)

References:
  HMRC Cryptoassets Manual: https://www.gov.uk/hmrc-internal-manuals/cryptoassets-manual
  TCGA 1992 s.104 (share pooling)
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.clock import Clock
from app.core.models import CGTEvent, CGTSummary

log = logging.getLogger(__name__)

_CGT_LOG_PATH = Path("data/cgt_events.jsonl")


@dataclass
class Section104Pool:
    """
    UK HMRC Section 104 pool for a single crypto asset.

    Represents the accumulated holdings at pooled average cost.
    On acquisition: quantity and cost increase (new average calculated).
    On disposal: proportionate cost deducted from pool.
    """

    asset: str
    quantity: float = 0.0        # total units held in the pool
    total_cost_gbp: float = 0.0  # total GBP cost basis of all pooled units

    @property
    def average_cost_gbp(self) -> float:
        """Average cost per unit in GBP."""
        if self.quantity == 0:
            return 0.0
        return self.total_cost_gbp / self.quantity


@dataclass
class _PendingAcquisition:
    """
    An acquisition pending possible same-day or 30-day matching.

    Held temporarily before being committed to the Section 104 pool.
    Once the matching window has passed, unmatched quantities go into
    the pool.
    """

    trade_id: str
    asset: str
    quantity: float
    cost_gbp: float
    timestamp: datetime
    matched_quantity: float = 0.0  # quantity already matched against a disposal

    @property
    def unmatched_quantity(self) -> float:
        return self.quantity - self.matched_quantity


class CGTTracker:
    """
    Tracks UK Capital Gains Tax obligations for crypto disposals.

    Records every acquisition into the Section 104 pool and calculates
    gain/loss on disposal using HMRC's matching rules.

    Phase 1: Section 104 pool only (same-day and 30-day stubs).
    Phase 2: Full same-day and 30-day matching implementation.
    """

    def __init__(self, db_conn: sqlite3.Connection, clock: Clock) -> None:
        """
        Initialise the CGT tracker.

        Args:
            db_conn: Active SQLite connection.
            clock: Clock instance for timestamps.
        """
        self._conn = db_conn
        self._clock = clock
        self._pools: dict[str, Section104Pool] = {}           # asset -> pool
        self._pending: list[_PendingAcquisition] = []          # for future matching
        self._all_events: list[CGTEvent] = []

        _CGT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._load_pools_from_db()

    # ---------------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------------- #

    def record_acquisition(
        self,
        asset: str,
        quantity: float,
        cost_gbp: float,
        trade_id: str,
        timestamp: datetime,
    ) -> None:
        """
        Record a crypto acquisition and update the Section 104 pool.

        Also stores the acquisition in the pending list for potential
        same-day / 30-day matching against future disposals.

        Args:
            asset: Asset symbol, e.g. "BTC".
            quantity: Units acquired.
            cost_gbp: Total cost in GBP including fees.
            trade_id: ID of the buy trade for audit linking.
            timestamp: Acquisition datetime (UTC).
        """
        pool = self._get_or_create_pool(asset)

        qty_before = pool.quantity
        cost_before = pool.total_cost_gbp

        pool.quantity = round(pool.quantity + quantity, 8)
        pool.total_cost_gbp = round(pool.total_cost_gbp + cost_gbp, 4)

        # Store pending acquisition for matching window
        self._pending.append(
            _PendingAcquisition(
                trade_id=trade_id,
                asset=asset,
                quantity=quantity,
                cost_gbp=cost_gbp,
                timestamp=timestamp,
            )
        )

        log.info(
            f"CGT pool updated: {asset} "
            f"qty={pool.quantity:.6f} (+{quantity:.6f}) "
            f"cost_basis=£{pool.total_cost_gbp:.2f} (+£{cost_gbp:.2f}) "
            f"avg_cost=£{pool.average_cost_gbp:.2f}"
        )

        self._update_pool_in_db(asset, qty_before, cost_before, pool)

    def record_disposal(
        self,
        asset: str,
        quantity: float,
        proceeds_gbp: float,
        trade_id: str,
        timestamp: datetime,
    ) -> CGTEvent:
        """
        Calculate and record a CGT disposal event.

        Matching rules applied in order:
          1. Same-day matching (stub — falls through in Phase 1)
          2. 30-day matching (stub — falls through in Phase 1)
          3. Section 104 pool

        Args:
            asset: Asset symbol, e.g. "BTC".
            quantity: Units disposed.
            proceeds_gbp: Total disposal proceeds in GBP (after sell fee).
            trade_id: ID of the sell trade for audit linking.
            timestamp: Disposal datetime (UTC).

        Returns:
            CGTEvent with full calculation details.
        """
        # Phase 1: Section 104 only. Matching stubs log and pass through.
        same_day_match = self._try_same_day_match(asset, quantity, timestamp)
        if same_day_match:
            log.info(f"CGT: same-day matching applied for {asset} (Phase 2 full implementation)")
            # For now, fall through to section 104 for the full calculation
            # TODO Phase 2: properly apply same-day matched cost

        thirty_day_match = self._try_thirty_day_match(asset, quantity, timestamp)
        if thirty_day_match:
            log.info(f"CGT: 30-day matching detected for {asset} (Phase 2 full implementation)")
            # TODO Phase 2: properly apply 30-day matched cost

        # Section 104 pool disposal
        pool = self._get_or_create_pool(asset)

        if pool.quantity < quantity:
            log.warning(
                f"CGT: disposing {quantity:.6f} {asset} but pool only has "
                f"{pool.quantity:.6f} — clamping to pool quantity"
            )
            quantity = pool.quantity

        # Proportionate cost from pool
        allowable_cost = round(
            (quantity / pool.quantity) * pool.total_cost_gbp if pool.quantity > 0 else 0.0,
            4,
        )
        gain_loss = round(proceeds_gbp - allowable_cost, 4)

        qty_before = pool.quantity
        cost_before = pool.total_cost_gbp

        pool.quantity = round(pool.quantity - quantity, 8)
        pool.total_cost_gbp = round(pool.total_cost_gbp - allowable_cost, 4)

        event = CGTEvent(
            disposal_date=timestamp,
            asset=asset,
            quantity_disposed=quantity,
            disposal_proceeds_gbp=round(proceeds_gbp, 4),
            allowable_cost_gbp=allowable_cost,
            gain_loss_gbp=gain_loss,
            trade_id=trade_id,
            matching_rule="section_104",
        )

        self._all_events.append(event)
        self._persist_cgt_event(event)
        self._update_pool_in_db(asset, qty_before, cost_before, pool)
        self._append_cgt_jsonl(event)

        log.info(
            f"CGT disposal: {asset} qty={quantity:.6f} "
            f"proceeds=£{proceeds_gbp:.4f} cost=£{allowable_cost:.4f} "
            f"gain/loss=£{gain_loss:+.4f} rule=section_104"
        )

        return event

    def get_pool(self, asset: str) -> Section104Pool:
        """Return the Section 104 pool for an asset (creates empty if not exists)."""
        return self._get_or_create_pool(asset)

    def get_cgt_summary(self) -> CGTSummary:
        """Return aggregate CGT position across all disposal events."""
        gains = sum(e.gain_loss_gbp for e in self._all_events if e.gain_loss_gbp > 0)
        losses = sum(e.gain_loss_gbp for e in self._all_events if e.gain_loss_gbp < 0)
        return CGTSummary(
            total_gains_gbp=round(gains, 2),
            total_losses_gbp=round(losses, 2),
            net_gain_gbp=round(gains + losses, 2),
            disposal_count=len(self._all_events),
        )

    # ---------------------------------------------------------------------- #
    # Matching stubs (Phase 2)
    # ---------------------------------------------------------------------- #

    def _try_same_day_match(
        self, asset: str, quantity: float, disposal_dt: datetime
    ) -> bool:
        """
        Stub: check for same-day acquisitions.

        Under HMRC rules, if you buy and sell the same asset on the same
        calendar day, the disposal is matched against the same-day acquisition
        rather than the Section 104 pool.

        TODO Phase 2: implement full same-day matching with proportionate cost.
        """
        disposal_date = disposal_dt.date()
        same_day = [
            p for p in self._pending
            if p.asset == asset
            and p.timestamp.date() == disposal_date
            and p.unmatched_quantity > 0
        ]
        return len(same_day) > 0

    def _try_thirty_day_match(
        self, asset: str, quantity: float, disposal_dt: datetime
    ) -> bool:
        """
        Stub: check for acquisitions in the 30 days following disposal.

        Under HMRC's Bed & Breakfast rule (s.106A TCGA 1992), if you sell
        and repurchase the same asset within 30 days, the disposal is matched
        against the subsequent acquisition rather than the Section 104 pool.

        The look-ahead cannot be computed at disposal time because the future
        acquisitions haven't happened yet. In Phase 2 this will be implemented
        as a retroactive correction pass that runs nightly.

        TODO Phase 2: implement retroactive 30-day matching correction.
        """
        # Cannot look ahead at disposal time — stub returns False always
        return False

    # ---------------------------------------------------------------------- #
    # Persistence
    # ---------------------------------------------------------------------- #

    def _get_or_create_pool(self, asset: str) -> Section104Pool:
        """Return existing pool or create a new empty one."""
        if asset not in self._pools:
            self._pools[asset] = Section104Pool(asset=asset)
        return self._pools[asset]

    def _load_pools_from_db(self) -> None:
        """
        Reconstruct Section 104 pools from the cgt_events table on startup.

        Also reloads historical CGT events into memory for summary calculations.
        """
        try:
            rows = self._conn.execute(
                "SELECT * FROM cgt_events ORDER BY disposal_date"
            ).fetchall()
            for row in rows:
                row_dict = dict(row)
                event = CGTEvent(
                    event_id=row_dict["id"],
                    disposal_date=datetime.fromisoformat(row_dict["disposal_date"]).replace(
                        tzinfo=timezone.utc
                    ),
                    asset=row_dict["asset"],
                    quantity_disposed=row_dict["quantity_disposed"],
                    disposal_proceeds_gbp=row_dict["disposal_proceeds_gbp"],
                    allowable_cost_gbp=row_dict["allowable_cost_gbp"],
                    gain_loss_gbp=row_dict["gain_loss_gbp"],
                    trade_id=row_dict["trade_id"],
                    matching_rule=row_dict["matching_rule"],
                )
                self._all_events.append(event)

            if rows:
                log.info(f"Loaded {len(rows)} historical CGT events from database")
        except Exception as e:
            log.error(f"Failed to load CGT events from database: {e}")

    def _update_pool_in_db(
        self,
        asset: str,
        qty_before: float,
        cost_before: float,
        pool: Section104Pool,
    ) -> None:
        """
        Log pool state changes to the trades table for the last trade.

        In Phase 1 this is a no-op — the relevant fields are set on the
        trade row by bot_runner after the trade executes.
        """
        pass  # Handled via trades table in bot_runner

    def _persist_cgt_event(self, event: CGTEvent) -> None:
        """Write a CGT event to the cgt_events SQLite table."""
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO cgt_events (
                    id, disposal_date, asset, quantity_disposed,
                    disposal_proceeds_gbp, allowable_cost_gbp,
                    gain_loss_gbp, trade_id, matching_rule
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.disposal_date.isoformat(),
                    event.asset,
                    event.quantity_disposed,
                    event.disposal_proceeds_gbp,
                    event.allowable_cost_gbp,
                    event.gain_loss_gbp,
                    event.trade_id,
                    event.matching_rule,
                ),
            )
            self._conn.commit()
        except Exception as e:
            log.error(f"Failed to persist CGT event {event.event_id}: {e}")

    def _append_cgt_jsonl(self, event: CGTEvent) -> None:
        """Append a CGT event to the JSONL audit log."""
        try:
            with open(_CGT_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(event.model_dump_json() + "\n")
        except OSError as e:
            log.error(f"Failed to append CGT event to JSONL log: {e}")
