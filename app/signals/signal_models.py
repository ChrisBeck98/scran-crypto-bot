"""Signal-specific data models."""

from __future__ import annotations

from pydantic import BaseModel


class RawManualSignal(BaseModel):
    """
    Schema for a signal in the manual_signals.json input file.

    Only the fields a human needs to specify — the rest are derived when
    the ManualSignalSource converts this to a full TradeSignal.
    """

    symbol: str
    side: str
    confidence: float = 0.75
    reason: str = "Manual signal"
    observed_price: float | None = None
