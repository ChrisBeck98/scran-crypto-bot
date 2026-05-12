"""
Position sizer — calculates trade size from available capital and signal confidence.

Size is scaled linearly by confidence, then clamped to [min_trade_gbp, max_trade_gbp].
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


class PositionSizer:
    """
    Calculates the GBP trade size for a given signal confidence level.

    Formula:
      raw = available_gbp * max_trade_pct * confidence
      size = clamp(raw, min_trade_gbp, max_trade_gbp)

    Examples (with available=£350, max_trade_pct=0.08, min=£10, max=£50):
      confidence=1.0 → raw=£28.00 → size=£28.00
      confidence=0.75 → raw=£21.00 → size=£21.00
      confidence=0.5 → raw=£14.00 → size=£14.00
      confidence=0.2 → raw=£5.60  → size=£10.00 (floored)
      confidence=1.0 but available=£700 → raw=£56.00 → size=£50.00 (capped)
    """

    def calculate_size_gbp(
        self,
        available_gbp: float,
        confidence: float,
        max_trade_pct: float,
        min_trade_gbp: float,
        max_trade_gbp: float,
    ) -> float:
        """
        Calculate the GBP trade size for this signal.

        Args:
            available_gbp: Available capital in the core bucket.
            confidence: Signal confidence, 0.0–1.0.
            max_trade_pct: Maximum fraction of available capital per trade.
            min_trade_gbp: Minimum acceptable trade size in GBP.
            max_trade_gbp: Maximum acceptable trade size in GBP.

        Returns:
            Trade size in GBP, rounded to 2 decimal places.
        """
        raw = available_gbp * max_trade_pct * confidence
        size = max(min_trade_gbp, min(raw, max_trade_gbp))
        size = round(size, 2)

        log.debug(
            f"PositionSizer: available=£{available_gbp:.2f} "
            f"confidence={confidence:.2f} "
            f"raw=£{raw:.2f} → size=£{size:.2f}"
        )

        return size
