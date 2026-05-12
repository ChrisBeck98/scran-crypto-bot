"""Engine-specific data models."""

from __future__ import annotations

from pydantic import BaseModel


class EngineStatus(BaseModel):
    """Current status of a trading engine."""

    name: str
    enabled: bool
    open_position_count: int
    deployed_gbp: float
    pnl_today_gbp: float
