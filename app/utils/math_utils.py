"""Math utility functions used across the bot."""

from __future__ import annotations


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value to the range [min_val, max_val]."""
    return max(min_val, min(value, max_val))


def pct_change(old: float, new: float) -> float:
    """Calculate percentage change from old to new. Returns 0 if old is 0."""
    if old == 0:
        return 0.0
    return (new - old) / old * 100


def round_gbp(value: float) -> float:
    """Round a GBP amount to 2 decimal places."""
    return round(value, 2)
