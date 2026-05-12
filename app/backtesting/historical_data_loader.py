"""
Historical data loader — Phase 8.

Fetches OHLCV candles from Kraken via CCXT and caches them locally as CSV.
On subsequent runs, loads from CSV without hitting the API.

Kraken's 1h candle history goes back roughly 2 years. We fetch in batches
of 720 candles (30 days) and stitch them together, working backwards from
now until the API returns no more data.

CSV format: timestamp_ms,open,high,low,close,volume
  - timestamp_ms: Unix timestamp in milliseconds (matches CCXT output)
  - All prices in GBP

File naming: data/historical/{ASSET}-{QUOTE}-{TIMEFRAME}.csv
  e.g. data/historical/BTC-GBP-1h.csv
"""

from __future__ import annotations

import asyncio
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

from app.core.models import Candle

log = logging.getLogger(__name__)

_DATA_DIR = Path("data/historical")
_BATCH_SIZE = 720          # candles per CCXT fetch (Kraken max for 1h)
_MAX_BATCHES = 30          # safety cap: 30 * 720 = 21,600 candles ≈ 2.5 years


class HistoricalDataLoader:
    """
    Loads historical OHLCV candles, using a local CSV cache.

    On first call for a symbol+timeframe:
      1. Fetches all available history from Kraken in batches
      2. Saves to data/historical/{ASSET}-{QUOTE}-{TIMEFRAME}.csv

    On subsequent calls:
      - Loads from CSV (fast, no API call)
      - Optionally appends new candles since last fetch (force_refresh=True)

    Thread-safety: not thread-safe — designed for single-process use.
    """

    def __init__(self) -> None:
        _DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------------- #

    async def load(
        self,
        symbol: str,
        timeframe: str = "1h",
        force_refresh: bool = False,
    ) -> list[Candle]:
        """
        Load historical candles for a symbol, using CSV cache if available.

        Load priority:
          1. Cached CSV in our format (data/historical/BTC-GBP-1h.csv) — fastest
          2. Kraken official OHLCVT file (data/historical/XBTGBP_60.csv) — import
          3. API fetch (only 720 candles — not suitable for backtesting)

        For proper backtesting, download the Kraken OHLCVT zip from:
        https://support.kraken.com/articles/360047124832
        Extract XBTGBP_60.csv to data/historical/ and re-run.

        Args:
            symbol: e.g. "BTC/GBP"
            timeframe: e.g. "1h", "4h"
            force_refresh: Re-fetch from API even if CSV exists.

        Returns:
            List of Candle objects, oldest first.
        """
        csv_path = self._csv_path(symbol, timeframe)

        # 1. Check our cached format
        if csv_path.exists() and not force_refresh:
            log.info(f"Loading cached candles: {csv_path}")
            candles = self._load_csv(csv_path)
            log.info(
                f"Loaded {len(candles)} candles from CSV "
                f"({candles[0].timestamp.date()} → {candles[-1].timestamp.date()})"
            )
            return candles

        # 2. Check for a Kraken official OHLCVT file
        kraken_file = self._find_kraken_ohlcvt(symbol, timeframe)
        if kraken_file and not force_refresh:
            log.info(f"Found Kraken OHLCVT file: {kraken_file} — importing...")
            candles = self._import_kraken_ohlcvt(kraken_file)
            if candles:
                self._save_csv(csv_path, candles)
                log.info(
                    f"Imported and cached {len(candles)} candles "
                    f"({candles[0].timestamp.date()} → {candles[-1].timestamp.date()})"
                )
                return candles

        # 3. API fallback — note the 720 candle limit
        log.warning(
            f"No local data found for {symbol} {timeframe}. "
            f"Falling back to API — NOTE: Kraken API only returns ~720 candles (~30 days). "
            f"For proper backtesting, download OHLCVT data from: "
            f"https://support.kraken.com/articles/360047124832"
        )
        candles = await self._fetch_all(symbol, timeframe)

        if candles:
            self._save_csv(csv_path, candles)
            log.info(
                f"Saved {len(candles)} candles to {csv_path} "
                f"({candles[0].timestamp.date()} → {candles[-1].timestamp.date()})"
            )
        else:
            log.warning(f"No candles returned for {symbol} {timeframe}")

        return candles

    def _find_kraken_ohlcvt(self, symbol: str, timeframe: str) -> Path | None:
        """
        Look for a Kraken official OHLCVT CSV file in data/historical/.

        Kraken names files like XBTGBP_60.csv (pair + interval in minutes).
        We also accept XBTGBP_60.csv dropped directly from the zip.
        """
        kraken_pair = {
            "BTC/GBP": "XBTGBP",
            "ETH/GBP": "ETHGBP",
            "SOL/GBP": "SOLGBP",
        }.get(symbol)

        interval_min = {
            "1h": 60, "4h": 240, "1d": 1440,
        }.get(timeframe, 60)

        if not kraken_pair:
            return None

        candidate = _DATA_DIR / f"{kraken_pair}_{interval_min}.csv"
        return candidate if candidate.exists() else None

    def _import_kraken_ohlcvt(self, path: Path) -> list[Candle]:
        """
        Import a Kraken official OHLCVT CSV file.

        Kraken OHLCVT format (no header row):
          timestamp, open, high, low, close, vwap, volume, count
        Where timestamp is Unix seconds.
        """
        candles = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                # Skip header row if present
                if not row[0].replace(".", "").isdigit():
                    continue
                try:
                    ts = datetime.fromtimestamp(float(row[0]), tz=timezone.utc)
                    candles.append(Candle(
                        timestamp=ts,
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        # row[5] = vwap, row[6] = volume, row[7] = count
                        volume=float(row[6]) if len(row) > 6 else 0.0,
                    ))
                except (ValueError, IndexError) as e:
                    log.debug(f"Skipping malformed OHLCVT row: {row} ({e})")

        candles.sort(key=lambda c: c.timestamp)
        log.info(f"Parsed {len(candles)} candles from Kraken OHLCVT file")
        return candles

    def csv_exists(self, symbol: str, timeframe: str = "1h") -> bool:
        """Return True if a CSV cache exists for this symbol+timeframe."""
        return self._csv_path(symbol, timeframe).exists()

    def get_csv_info(self, symbol: str, timeframe: str = "1h") -> dict | None:
        """
        Return metadata about the cached CSV if it exists.

        Returns dict with keys: path, candle_count, start_date, end_date
        """
        path = self._csv_path(symbol, timeframe)
        if not path.exists():
            return None
        candles = self._load_csv(path)
        if not candles:
            return None
        return {
            "path": str(path),
            "candle_count": len(candles),
            "start_date": candles[0].timestamp.date().isoformat(),
            "end_date": candles[-1].timestamp.date().isoformat(),
        }

    # ---------------------------------------------------------------------- #
    # CSV read/write
    # ---------------------------------------------------------------------- #

    def _csv_path(self, symbol: str, timeframe: str) -> Path:
        """Convert "BTC/GBP" + "1h" → data/historical/BTC-GBP-1h.csv"""
        safe = symbol.replace("/", "-")
        return _DATA_DIR / f"{safe}-{timeframe}.csv"

    def _save_csv(self, path: Path, candles: list[Candle]) -> None:
        """Write candles to CSV, oldest first."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp_ms", "open", "high", "low", "close", "volume"])
            for c in candles:
                writer.writerow([
                    int(c.timestamp.timestamp() * 1000),
                    c.open, c.high, c.low, c.close, c.volume,
                ])

    def _load_csv(self, path: Path) -> list[Candle]:
        """Read candles from CSV, returning oldest first."""
        candles = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts_ms = int(row["timestamp_ms"])
                ts = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
                candles.append(Candle(
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                ))
        # Sort oldest first (should already be, but be defensive)
        candles.sort(key=lambda c: c.timestamp)
        return candles

    # ---------------------------------------------------------------------- #
    # Kraken CCXT fetch
    # ---------------------------------------------------------------------- #

    # Kraken native pair names for OHLC endpoint (no CCXT needed)
    _KRAKEN_PAIR_MAP = {
        "BTC/GBP": "XBTGBP",
        "ETH/GBP": "ETHGBP",
        "SOL/GBP": "SOLGBP",
    }

    # Kraken interval in minutes for OHLC endpoint
    _KRAKEN_INTERVAL_MAP = {
        "1m": 1, "5m": 5, "15m": 15, "30m": 30,
        "1h": 60, "4h": 240, "1d": 1440,
    }

    async def _fetch_all(self, symbol: str, timeframe: str) -> list[Candle]:
        """
        Fetch all available historical candles from Kraken's REST API directly.

        Calls https://api.kraken.com/0/public/OHLC directly via aiohttp,
        bypassing CCXT entirely to avoid the load_markets()/Assets endpoint
        issue. Kraken returns up to 720 candles per call starting from `since`
        (a Unix timestamp in seconds).

        We walk backwards from now in batches of 720 candles until we get
        no new data or hit _MAX_BATCHES.
        """
        kraken_pair = self._KRAKEN_PAIR_MAP.get(symbol)
        if not kraken_pair:
            log.error(f"No Kraken pair mapping for {symbol}")
            return []

        interval_min = self._KRAKEN_INTERVAL_MAP.get(timeframe, 60)
        interval_s = interval_min * 60
        all_rows: dict[int, list] = {}   # ts_seconds → row, deduplicates naturally

        # Start from now, walk backwards
        now_s = int(datetime.now(timezone.utc).timestamp())
        since_s = now_s - (_BATCH_SIZE * interval_s)

        url = "https://api.kraken.com/0/public/OHLC"

        # Use Python's built-in resolver instead of aiodns (aiodns fails on
        # Windows due to c-ares not finding system DNS config).
        resolver = aiohttp.ThreadedResolver()
        connector = aiohttp.TCPConnector(resolver=resolver)
        async with aiohttp.ClientSession(connector=connector) as session:
            for batch_num in range(1, _MAX_BATCHES + 1):
                params = {
                    "pair": kraken_pair,
                    "interval": interval_min,
                    "since": since_s,
                }
                try:
                    async with session.get(
                        url, params=params,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        if resp.status != 200:
                            log.error(f"Kraken OHLC HTTP {resp.status} on batch {batch_num}")
                            break
                        data = await resp.json()
                except Exception as e:
                    log.error(f"Kraken OHLC fetch error on batch {batch_num}: {e}")
                    break

                if data.get("error"):
                    log.error(f"Kraken OHLC API error: {data['error']}")
                    break

                result = data.get("result", {})
                # Kraken returns data under the pair key (may differ from request)
                rows = None
                for key in result:
                    if key != "last":
                        rows = result[key]
                        break

                if not rows:
                    log.debug(f"No rows in batch {batch_num} — stopping")
                    break

                new_count = 0
                for row in rows:
                    ts = int(row[0])   # Kraken returns seconds
                    if ts not in all_rows:
                        all_rows[ts] = row
                        new_count += 1

                if new_count == 0:
                    log.debug(f"No new candles in batch {batch_num} — history exhausted")
                    break

                oldest_ts = min(all_rows.keys())
                log.debug(
                    f"Batch {batch_num}: +{new_count} candles "
                    f"(oldest={datetime.fromtimestamp(oldest_ts, tz=timezone.utc).date()}, "
                    f"total={len(all_rows)})"
                )

                # Step backwards
                since_s -= _BATCH_SIZE * interval_s

                await asyncio.sleep(0.3)

        if not all_rows:
            return []

        # Sort oldest first
        sorted_rows = sorted(all_rows.values(), key=lambda r: r[0])

        return [
            Candle(
                timestamp=datetime.fromtimestamp(int(r[0]), tz=timezone.utc),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                # r[5] is VWAP, r[6] is volume on Kraken OHLC
                volume=float(r[6]) if len(r) > 6 else float(r[5]),
            )
            for r in sorted_rows
        ]

    @staticmethod
    def _timeframe_to_ms(timeframe: str) -> int:
        """Convert a timeframe string to milliseconds per candle."""
        mapping = {
            "1m": 60_000,
            "5m": 300_000,
            "15m": 900_000,
            "30m": 1_800_000,
            "1h": 3_600_000,
            "4h": 14_400_000,
            "1d": 86_400_000,
        }
        return mapping.get(timeframe, 3_600_000)
