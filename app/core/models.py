"""
Shared Pydantic v2 models used across the entire bot.

All datetimes are UTC and timezone-aware.
All GBP amounts are floats; rounding to 2dp happens at system boundaries.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def _new_uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Signal models
# --------------------------------------------------------------------------- #

class TradeSignal(BaseModel):
    """
    A normalised trading signal from any source (manual, technical, on-chain).

    The signal_id is stable — it links the signal to the trade and CGT records.
    """

    signal_id: str = Field(default_factory=_new_uuid)
    source: str                              # "manual" | "technical" | "onchain"
    symbol: str                              # "BTC/GBP"
    asset: str                               # "BTC"
    side: Literal["buy", "sell"]
    confidence: float                        # 0.0–1.0
    timestamp: datetime
    reason: str
    observed_price: float | None = None      # price at signal generation, if known
    source_wallet: str | None = None         # on-chain: originating wallet address
    chain: str | None = None                 # on-chain: "ethereum" | "solana"
    metadata: dict = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Confidence must be 0.0–1.0, got {v}")
        return v

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, v: str) -> str:
        if "/" not in v:
            raise ValueError(f"Symbol must be in BASE/QUOTE format, got {v}")
        return v


# --------------------------------------------------------------------------- #
# Order / execution models
# --------------------------------------------------------------------------- #

class OrderResult(BaseModel):
    """
    The result of a market order (paper or live).

    executed_size_gbp may differ from requested_size_gbp due to balance limits.
    fee_gbp and slippage_gbp are tracked separately for P&L accuracy.
    """

    order_id: str = Field(default_factory=_new_uuid)
    symbol: str
    side: Literal["buy", "sell"]
    requested_size_gbp: float
    executed_size_gbp: float
    quantity: float                          # units of base asset (e.g. BTC)
    price_gbp: float                         # effective fill price after slippage
    fee_gbp: float
    slippage_gbp: float
    status: Literal["filled", "rejected", "failed"]
    reason: str | None = None               # rejection/failure reason if not filled
    timestamp: datetime
    mode: Literal["paper", "live"]


# --------------------------------------------------------------------------- #
# Position model
# --------------------------------------------------------------------------- #

class Position(BaseModel):
    """
    An open or closed trading position.

    Tracks entry price, current price, unrealised P&L, stop/target levels,
    and the trailing stop state machine.
    """

    position_id: str = Field(default_factory=_new_uuid)
    symbol: str
    asset: str
    quantity: float
    average_entry_gbp: float
    current_price_gbp: float
    unrealised_pnl_gbp: float = 0.0
    realised_pnl_gbp: float = 0.0
    stop_loss_gbp: float
    take_profit_gbp: float
    trailing_stop_arm_gbp: float | None = None   # price at which trailing stop arms
    trailing_stop_gbp: float | None = None        # current trailing stop level
    max_hold_until: datetime
    opened_at: datetime
    closed_at: datetime | None = None
    status: Literal["open", "closed"] = "open"
    close_reason: str | None = None
    signal_id: str | None = None


# --------------------------------------------------------------------------- #
# Risk model
# --------------------------------------------------------------------------- #

class RiskDecision(BaseModel):
    """
    The output of the RiskManager for a given signal + portfolio state.

    If allowed=False, the trade must not proceed regardless of other logic.
    adjusted_size_gbp may be reduced from the originally requested size.
    """

    allowed: bool
    adjusted_size_gbp: float
    reason: str
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Portfolio / balance models
# --------------------------------------------------------------------------- #

class BalanceSnapshot(BaseModel):
    """
    Point-in-time view of the bot's GBP balance split by allocation bucket.
    """

    total_gbp: float
    available_gbp: float
    core_allocated_gbp: float
    core_deployed_gbp: float
    reserve_gbp: float
    timestamp: datetime


class PortfolioPnL(BaseModel):
    """
    Aggregated P&L across all open positions and completed trades today.
    """

    unrealised_gbp: float = 0.0
    realised_today_gbp: float = 0.0
    all_time_realised_gbp: float = 0.0
    daily_pnl_gbp: float = 0.0
    position_count: int = 0


# --------------------------------------------------------------------------- #
# Market data models
# --------------------------------------------------------------------------- #

class Ticker(BaseModel):
    """Live or mock market ticker for a symbol."""

    symbol: str
    bid: float
    ask: float
    last: float
    volume_24h: float
    price_change_24h_pct: float
    timestamp: datetime


# --------------------------------------------------------------------------- #
# CGT models
# --------------------------------------------------------------------------- #

class CGTEvent(BaseModel):
    """
    A single CGT disposal event under UK HMRC rules.

    matching_rule indicates which rule was applied: "same_day", "thirty_day",
    or "section_104". gain_loss_gbp is positive for gains, negative for losses.
    """

    event_id: str = Field(default_factory=_new_uuid)
    disposal_date: datetime
    asset: str
    quantity_disposed: float
    disposal_proceeds_gbp: float
    allowable_cost_gbp: float
    gain_loss_gbp: float
    trade_id: str
    matching_rule: Literal["same_day", "thirty_day", "section_104"]


class CGTSummary(BaseModel):
    """Aggregate CGT position for the current tax year."""

    total_gains_gbp: float = 0.0
    total_losses_gbp: float = 0.0
    net_gain_gbp: float = 0.0
    disposal_count: int = 0


# --------------------------------------------------------------------------- #
# Risk event (for logging)
# --------------------------------------------------------------------------- #

class RiskEvent(BaseModel):
    """
    A logged risk management event (rule trigger, limit breach, kill switch, etc.).
    """

    event_id: str = Field(default_factory=_new_uuid)
    timestamp: datetime = Field(default_factory=_utcnow)
    severity: Literal["info", "warning", "critical"]
    rule: str
    symbol: str | None = None
    context: dict = Field(default_factory=dict)
    action: str


# --------------------------------------------------------------------------- #
# Exit config (passed to position tracker on open)
# --------------------------------------------------------------------------- #

@dataclass
class ExitConfig:
    """
    Per-position exit configuration derived from BotConfig at open time.

    Snapshot at open so config changes mid-hold don't affect existing positions.
    """

    stop_loss_pct: float
    take_profit_pct: float
    trailing_stop_pct: float
    trailing_arm_pct: float
    max_hold_hours: int


# --------------------------------------------------------------------------- #
# AI review result (Phase 9 stub model, used now for type safety)
# --------------------------------------------------------------------------- #

class AIReviewResult(BaseModel):
    """Result from the optional Claude AI review layer."""

    approved: bool
    confidence_adjustment: float = 0.0      # delta applied to signal confidence
    reason: str
    raw_response: str | None = None


# --------------------------------------------------------------------------- #
# Market data — OHLCV candle
# --------------------------------------------------------------------------- #

@dataclass
class Candle:
    """
    A single OHLCV candle from Kraken.

    timestamp is the candle open time (UTC, timezone-aware).
    All price fields are in GBP.
    """
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
