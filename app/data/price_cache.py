"""
Simple TTL price cache.

Stores the last fetched price for each symbol with a timestamp.
Used by the bot to detect stale prices without re-fetching every loop.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

log = logging.getLogger(__name__)


class PriceCache:
    """
    In-memory TTL cache for asset prices.

    Entries expire after ttl_seconds. Expired entries are not returned —
    callers must re-fetch and update the cache.
    """

    def __init__(self, ttl_seconds: int = 300) -> None:
        self._ttl = timedelta(seconds=ttl_seconds)
        self._cache: dict[str, tuple[float, datetime]] = {}

    def set(self, symbol: str, price: float, timestamp: datetime | None = None) -> None:
        """Cache a price with a timestamp."""
        ts = timestamp or datetime.now(timezone.utc)
        self._cache[symbol] = (price, ts)

    def get(self, symbol: str) -> float | None:
        """
        Return the cached price if it exists and has not expired.

        Returns None if the symbol is not cached or the entry is stale.
        """
        entry = self._cache.get(symbol)
        if entry is None:
            return None
        price, ts = entry
        if datetime.now(timezone.utc) - ts > self._ttl:
            log.debug(f"Cache expired for {symbol}")
            return None
        return price

    def is_stale(self, symbol: str) -> bool:
        """Return True if the price is missing or expired."""
        return self.get(symbol) is None

    def get_all(self) -> dict[str, float]:
        """Return all non-expired prices as a symbol → price dict."""
        now = datetime.now(timezone.utc)
        return {
            sym: price
            for sym, (price, ts) in self._cache.items()
            if now - ts <= self._ttl
        }
