"""Exchange-specific data models."""

from __future__ import annotations

from pydantic import BaseModel


class ExchangeInfo(BaseModel):
    """Basic information about the connected exchange."""

    exchange_id: str
    mode: str          # "paper" | "live"
    base_currency: str
