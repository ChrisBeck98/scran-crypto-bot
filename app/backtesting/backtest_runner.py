"""
Backtest runner — Phase 8.

Orchestrates a full backtest: loads data, filters to date range,
runs replay, computes metrics, generates report.

Entry point for both CLI single runs and the optimiser.
The BacktestConfig dataclass carries all run parameters so the
future dashboard can trigger runs without knowing CLI arg names.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.backtesting.backtest_reporter import BacktestReporter
from app.backtesting.historical_data_loader import HistoricalDataLoader
from app.backtesting.replay_engine import ReplayEngine, ReplayResults
from app.config import BotConfig
from app.core.models import Candle

log = logging.getLogger(__name__)


def _parse_date(date_str: str) -> datetime:
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(
        f"Cannot parse date '{date_str}'. Use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS."
    )


def _filter_candles(
    candles: list[Candle],
    start: datetime | None,
    end: datetime | None,
) -> list[Candle]:
    result = candles
    if start:
        result = [c for c in result if c.timestamp >= start]
    if end:
        result = [c for c in result if c.timestamp <= end]
    return result


def _build_config(overrides: dict, symbol: str) -> BotConfig:
    """
    Build a BotConfig with overrides applied safely via model_copy.

    Uses Pydantic's model_copy(update=...) rather than setattr, which
    silently fails on Pydantic v2 models. Falls back to SIGNAL_SOURCE
    env var if signal_source not in overrides.
    """
    base = BotConfig()
    merged = {}

    # Resolve signal source: explicit override > env var > default "technical"
    env_source = os.environ.get("SIGNAL_SOURCE", "")
    if env_source in ("technical", "bollinger"):
        merged["signal_source"] = env_source
    if base.signal_source not in ("technical", "bollinger"):
        merged["signal_source"] = "technical"

    # Apply caller overrides (these take highest priority)
    for k, v in overrides.items():
        if hasattr(base, k):
            merged[k] = v
        else:
            log.warning(f"Unknown config param: {k} — skipped")

    merged["core_allowed_symbols"] = [symbol]
    return base.model_copy(update=merged)


@dataclass
class BacktestConfig:
    symbol: str = "BTC/GBP"
    timeframe: str = "1h"
    start_date: str | None = None
    end_date: str | None = None
    force_refresh: bool = False
    print_report: bool = True
    save_report: bool = True
    optimise: bool = False
    optimise_top_n: int = 20
    optimise_grid: dict | None = None


class BacktestRunner:
    """
    Runs a single backtest: load → filter → replay → report.

    For optimiser runs, call run_with_params() which accepts config overrides.
    Both run() and run_with_params() accept optional start/end dates.
    """

    def __init__(self) -> None:
        self._loader = HistoricalDataLoader()
        self._engine = ReplayEngine()
        self._reporter = BacktestReporter()

    async def run(
        self,
        symbol: str = "BTC/GBP",
        timeframe: str = "1h",
        start_date: str | None = None,
        end_date: str | None = None,
        force_refresh: bool = False,
        print_report: bool = True,
        save_report: bool = True,
    ) -> ReplayResults:
        config = _build_config({}, symbol)
        return await self._run_with_config(
            config=config,
            symbol=symbol,
            timeframe=timeframe,
            start_date=start_date,
            end_date=end_date,
            force_refresh=force_refresh,
            print_report=print_report,
            save_report=save_report,
        )

    async def run_from_config(self, cfg: BacktestConfig) -> ReplayResults:
        return await self.run(
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            start_date=cfg.start_date,
            end_date=cfg.end_date,
            force_refresh=cfg.force_refresh,
            print_report=cfg.print_report,
            save_report=cfg.save_report,
        )

    async def run_with_params(
        self,
        params: dict,
        symbol: str = "BTC/GBP",
        timeframe: str = "1h",
        start_date: str | None = None,
        end_date: str | None = None,
        candles: list[Candle] | None = None,
    ) -> ReplayResults:
        config = _build_config(params, symbol)

        if candles is None:
            candles = await self._loader.load(symbol, timeframe)

        start_dt = _parse_date(start_date) if start_date else None
        end_dt = _parse_date(end_date) if end_date else None
        candles = _filter_candles(candles, start_dt, end_dt)

        results = await self._engine.run(candles, config, symbol)
        self._reporter._compute_metrics(results)
        return results

    async def _run_with_config(
        self,
        config: BotConfig,
        symbol: str,
        timeframe: str,
        start_date: str | None,
        end_date: str | None,
        force_refresh: bool,
        print_report: bool,
        save_report: bool,
    ) -> ReplayResults:
        start_dt = _parse_date(start_date) if start_date else None
        end_dt = _parse_date(end_date) if end_date else None

        all_candles = await self._loader.load(symbol, timeframe, force_refresh)
        if not all_candles:
            raise RuntimeError(f"No candles loaded for {symbol} {timeframe}")

        candles = _filter_candles(all_candles, start_dt, end_dt)
        if not candles:
            raise RuntimeError(
                f"No candles in date range {start_date or 'start'} → "
                f"{end_date or 'end'} for {symbol}"
            )

        if len(candles) < len(all_candles):
            log.info(
                f"Date filter applied: {len(candles):,} of {len(all_candles):,} candles "
                f"({candles[0].timestamp.date()} → {candles[-1].timestamp.date()})"
            )

        bah_return = round(
            (candles[-1].close - candles[0].close) / candles[0].close * 100, 2
        )
        log.info(f"Buy & hold return for comparison: {bah_return:+.2f}%")

        results = await self._engine.run(candles, config, symbol)
        report = self._reporter.generate(
            results,
            buy_and_hold_return_pct=bah_return,
            save_to_file=save_report,
        )

        if print_report:
            print("\n" + report)

        return results