"""
Market data fetcher — Phase 4.

Wraps Kraken's public CCXT API for tickers and OHLCV candles.
No API keys required — all public endpoints.

Provides two data types:
  - Tickers: bid/ask/last/24h change, fetched every loop
  - OHLCV candles: cached with a longer TTL since they're expensive to fetch
    and 1h candles only change once per hour anyway

This replaces the inline fetch_live_tickers() stub that was in bot_runner.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import ccxt.async_support as ccxt

from app.core.models import Candle, Ticker

log = logging.getLogger(__name__)

# Candle cache: symbol+timeframe → (candles, fetched_at)
_CandleCache = dict[str, tuple[list[Candle], datetime]]

# Kraken normalises most symbols fine via CCXT but we map explicitly to be safe
_CCXT_SYMBOL_MAP = {
    "BTC/GBP": "BTC/GBP",
    "ETH/GBP": "ETH/GBP",
    "SOL/GBP": "SOL/GBP",
}

# How long to cache candle data. 1h candles only close once an hour so
# caching for 55 minutes avoids redundant fetches while staying fresh.
_CANDLE_CACHE_TTL_SECONDS = 55 * 60


class MarketDataFetcher:
    """
    Fetches tickers and OHLCV candles from Kraken via CCXT.

    All methods are async. The CCXT exchange instance is created fresh per
    call to avoid connection state issues across long-running loops. Phase 6
    will reuse a persistent authenticated instance for live trading.

    Candle data is cached in memory with a TTL. Tickers are not cached —
    they're cheap and called every loop anyway.
    """

    def __init__(self) -> None:
        self._candle_cache: _CandleCache = {}

    async def get_tickers(self, symbols: list[str]) -> dict[str, Ticker]:
        """
        Fetch live tickers for a list of symbols.

        Returns a dict of symbol → Ticker. Symbols that fail to fetch are
        omitted with a warning — partial results are better than a full crash.

        Args:
            symbols: e.g. ["BTC/GBP", "ETH/GBP", "SOL/GBP"]
        """
        tickers: dict[str, Ticker] = {}
        now = datetime.now(timezone.utc)
        exchange = ccxt.kraken({"enableRateLimit": True})

        try:
            for symbol in symbols:
                ccxt_symbol = _CCXT_SYMBOL_MAP.get(symbol, symbol)
                try:
                    raw = await exchange.fetch_ticker(ccxt_symbol)
                    bid = raw.get("bid") or 0.0
                    ask = raw.get("ask") or 0.0
                    last = raw.get("last") or raw.get("close") or 0.0

                    if not (bid and ask and last):
                        log.warning(f"Incomplete ticker for {symbol}: {raw}")
                        continue

                    tickers[symbol] = Ticker(
                        symbol=symbol,
                        bid=round(bid, 2),
                        ask=round(ask, 2),
                        last=round(last, 2),
                        volume_24h=raw.get("baseVolume") or 0.0,
                        price_change_24h_pct=raw.get("percentage") or 0.0,
                        timestamp=now,
                    )
                except Exception as e:
                    log.warning(f"Failed to fetch ticker for {symbol}: {e}")
        finally:
            await exchange.close()

        return tickers

    async def get_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 100,
        force_refresh: bool = False,
    ) -> list[Candle]:
        """
        Fetch OHLCV candles for a symbol, with caching.

        Returns cached data if available and fresh (within TTL). Set
        force_refresh=True to bypass the cache (e.g. on first startup).

        The returned list is oldest-first, which is what the indicator
        functions expect.

        Args:
            symbol: Market symbol, e.g. "BTC/GBP".
            timeframe: Candle interval — "1h", "4h", "1d", etc.
            limit: Number of candles to return (max ~720 for Kraken).
            force_refresh: Bypass cache and always fetch.
        """
        cache_key = f"{symbol}:{timeframe}"

        if not force_refresh:
            cached = self._candle_cache.get(cache_key)
            if cached is not None:
                candles, fetched_at = cached
                age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
                if age < _CANDLE_CACHE_TTL_SECONDS:
                    log.debug(
                        f"Candle cache hit: {symbol} {timeframe} "
                        f"({len(candles)} candles, {age:.0f}s old)"
                    )
                    return candles

        log.debug(f"Fetching {limit} {timeframe} candles for {symbol}")
        exchange = ccxt.kraken({"enableRateLimit": True})

        try:
            ccxt_symbol = _CCXT_SYMBOL_MAP.get(symbol, symbol)
            raw = await exchange.fetch_ohlcv(ccxt_symbol, timeframe, limit=limit)
        except Exception as e:
            log.error(f"Failed to fetch OHLCV for {symbol} {timeframe}: {e}")
            # Return cached data if we have it, even if stale — better than nothing
            cached = self._candle_cache.get(cache_key)
            if cached:
                log.warning(f"Returning stale candle cache for {symbol} {timeframe}")
                return cached[0]
            return []
        finally:
            await exchange.close()

        candles = [
            Candle(
                timestamp=datetime.fromtimestamp(row[0] / 1000, tz=timezone.utc),
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
            )
            for row in raw
        ]

        self._candle_cache[cache_key] = (candles, datetime.now(timezone.utc))
        log.debug(f"Fetched {len(candles)} {timeframe} candles for {symbol}")
        return candles

    def invalidate_cache(self, symbol: str | None = None) -> None:
        """
        Clear candle cache for a symbol, or all symbols if None.

        Useful when you need fresh data immediately (e.g. after a long pause).
        """
        if symbol is None:
            self._candle_cache.clear()
            log.debug("Candle cache cleared (all symbols)")
        else:
            for key in list(self._candle_cache.keys()):
                if key.startswith(f"{symbol}:"):
                    del self._candle_cache[key]
            log.debug(f"Candle cache cleared for {symbol}")
