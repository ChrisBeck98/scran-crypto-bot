"""Validation helpers used across the bot."""

from __future__ import annotations

_VALID_SYMBOLS = {"BTC/GBP", "ETH/GBP", "SOL/GBP"}
_VALID_SIDES = {"buy", "sell"}


def is_valid_symbol(symbol: str) -> bool:
    """Return True if the symbol is in the configured allowlist."""
    return symbol in _VALID_SYMBOLS


def is_valid_side(side: str) -> bool:
    """Return True if the side is 'buy' or 'sell'."""
    return side.lower() in _VALID_SIDES
