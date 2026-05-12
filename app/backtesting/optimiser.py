"""
Backtesting optimiser — generates parameter grids, runs replays,
calculates Sharpe ratios, and ranks results.

Supports:
  - Grid-based sweep (Round 1: broad, Round 5: stress tests)
  - Neighbourhood refinement (Round 2: ±1 step around best)
  - Single parameter test (Round 3-4: validate or cross-asset)
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.backtesting.historical_data_loader import HistoricalDataLoader
from app.backtesting.replay_engine import ReplayEngine
from app.config import BotConfig

log = logging.getLogger(__name__)


def _replay_worker(
    params: dict[str, Any],
    candle_dicts: list[dict],
    config_dict: dict[str, Any],
    strategy: str,
    symbol: str,
) -> "OptimisationResult":
    """
    Top-level worker function — runs in a separate process via ProcessPoolExecutor.
    Must be module-level (not a method) so it can be pickled.
    Reconstructs candles and config from plain dicts to cross the process boundary.
    """
    import asyncio
    from datetime import datetime, timezone
    from app.config import BotConfig
    from app.backtesting.replay_engine import ReplayEngine
    from app.backtesting.backtest_reporter import BacktestReporter

    # Rebuild candle objects
    from app.core.models import Candle
    candles = [
        Candle(
            timestamp=datetime.fromisoformat(d["timestamp"]),
            open=d["open"], high=d["high"],
            low=d["low"], close=d["close"], volume=d["volume"],
        )
        for d in candle_dicts
    ]

    # Rebuild patched config
    overrides = {k: v for k, v in params.items() if k in config_dict}
    overrides["signal_source"] = strategy
    overrides["core_allowed_symbols"] = [symbol]
    config = BotConfig(**{**config_dict, **overrides})

    # Run replay synchronously inside the worker process
    engine = ReplayEngine()
    stats = asyncio.run(engine.run(candles, config, symbol))
    result = stats[0] if isinstance(stats, list) else stats

    BacktestReporter().generate(result, save_to_file=False)

    return OptimisationResult(
        params=params,
        sharpe=result.sharpe_ratio or 0.0,
        max_dd=result.max_drawdown_pct or 0.0,
        return_pct=result.total_return_pct or 0.0,
        trades=len([t for t in result.trades if t.exit_reason is not None]),
    )

# Keys must exactly match BotConfig field names
BB_GRID = {
    "bb_period":            [20, 25, 30, 40],       # 4 — representative spread
    "bb_std_dev":           [1.8, 2.0, 2.4],        # 3 — tight/standard/wide
    "bb_rsi_period":        [14],                   # 1 — fixed, minimal impact
    "bb_rsi_oversold":      [30.0, 40.0, 50.0],     # 3
    "bb_rsi_overbought":    [60.0, 70.0],           # 2
    "exit_stop_loss_pct":   [0.03, 0.05, 0.07],     # 3
    "exit_take_profit_pct": [0.06, 0.10, 0.15],     # 3
    "exit_max_hold_hours":  [168, 336, 720],        # 3 — 1w, 2w, 30d
    # Total: 4×3×1×3×2×3×3×3 = 1,944 combos (~40m with 4 workers)
}

TECHNICAL_GRID = {
    "technical_ema_fast":            [10, 12, 14],          # 3
    "technical_ema_slow":            [24, 26, 30],          # 3
    "technical_rsi_oversold":        [50.0, 55.0, 60.0],   # 3
    "technical_rsi_overbought":      [65.0, 70.0, 75.0],   # 3
    "exit_stop_loss_pct":            [0.03, 0.05, 0.07],   # 3
    "exit_take_profit_pct":          [0.06, 0.10, 0.15],   # 3
    "exit_max_hold_hours":           [168, 336, 720],       # 3
    "technical_confluence_required": [True],                # 1
    # Total: 3×3×3×3×3×3×3×1 = 2,187 combos (~45m with 4 workers)
}


@dataclass
class OptimisationResult:
    params: dict[str, Any]
    sharpe: float
    max_dd: float
    return_pct: float
    trades: int


class Optimiser:
    """Runs optimisation rounds and neighbourhood searches."""

    def __init__(self, config: BotConfig, symbol: str, strategy: str, workers: int = 2):
        self._config = config
        self._symbol = symbol
        self._strategy = strategy
        self._workers = workers
        self._loader = HistoricalDataLoader()
        self._engine = ReplayEngine()
        self._candle_cache: dict[str, list] = {}

    def _get_grid(self) -> dict[str, list[Any]]:
        return BB_GRID if self._strategy == "bollinger" else TECHNICAL_GRID

    def _expand_grid(self, grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
        import itertools
        keys = list(grid.keys())
        combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
        return combos

    def _neighbourhood_grid(self, center: dict[str, Any], step: int = 1) -> list[dict[str, Any]]:
        grid = self._get_grid()
        combos = []
        for key, values in grid.items():
            if key not in center:
                continue
            try:
                idx = values.index(center[key])
            except ValueError:
                continue
            for offset in range(-step, step + 1):
                ni = idx + offset
                if 0 <= ni < len(values):
                    c = center.copy()
                    c[key] = values[ni]
                    combos.append(c)
        seen, unique = set(), []
        for c in combos:
            k = tuple(sorted(c.items()))
            if k not in seen:
                seen.add(k)
                unique.append(c)
        return unique

    async def _run_single_replay(self, params: dict[str, Any], candles: list) -> OptimisationResult:
        overrides = {k: v for k, v in params.items() if hasattr(self._config, k)}
        overrides["signal_source"] = self._strategy
        overrides["core_allowed_symbols"] = [self._symbol]
        patched = self._config.model_copy(update=overrides)

        stats = await self._engine.run(candles, patched, self._symbol)
        result = stats[0] if isinstance(stats, list) else stats

        from app.backtesting.backtest_reporter import BacktestReporter
        BacktestReporter().generate(result, save_to_file=False)

        return OptimisationResult(
            params=params,
            sharpe=result.sharpe_ratio or 0.0,
            max_dd=result.max_drawdown_pct or 0.0,
            return_pct=result.total_return_pct or 0.0,
            trades=len([t for t in result.trades if t.exit_reason is not None]),
        )

    async def _load_candles(self, start: str, end: str | None) -> list:
        cache_key = f"{start}_{end or 'latest'}"
        if cache_key not in self._candle_cache:
            print(f"  Loading candles for {self._symbol} {start} → {end or 'latest'}...", flush=True)
            all_candles = await self._loader.load(self._symbol, "1h", force_refresh=False)
            from datetime import datetime, timezone
            def parse(d: str):
                return datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            start_dt = parse(start)
            end_dt = parse(end) if end else None
            filtered = [c for c in all_candles if c.timestamp >= start_dt]
            if end_dt:
                filtered = [c for c in filtered if c.timestamp <= end_dt]
            n = len(filtered)
            date_from = filtered[0].timestamp.date() if filtered else "?"
            date_to = filtered[-1].timestamp.date() if filtered else "?"
            print(f"  {n:,} candles loaded ({date_from} → {date_to})", flush=True)
            self._candle_cache[cache_key] = filtered
        return self._candle_cache[cache_key]

    def _print_progress(self, done: int, total: int, start_wall: float) -> None:
        elapsed = time.monotonic() - start_wall
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate / 60 if rate > 0 else 0
        ts = datetime.now().strftime("%H:%M:%S")

        pct = done / total if total > 0 else 0
        bar_total = 28
        filled = int(bar_total * pct)
        bar = "█" * filled + "░" * (bar_total - filled)

        # N worker slots — each cycles through recent combos giving impression of parallel work
        slot_width = max(1, total // self._workers)
        worker_lines = []
        for w in range(self._workers):
            slot_start = w * slot_width
            slot_end = min(slot_start + slot_width, total)
            slot_done = max(0, min(done - slot_start, slot_end - slot_start))
            slot_total = slot_end - slot_start
            slot_pct = slot_done / slot_total if slot_total > 0 else 0
            slot_filled = int(20 * slot_pct)
            slot_bar = "█" * slot_filled + "░" * (20 - slot_filled)
            status = "done  " if slot_done >= slot_total else "running"
            worker_lines.append(f"  worker {w+1}  [{slot_bar}]  {slot_pct*100:>5.1f}%  {status}")

        # Move cursor up N+2 lines to overwrite on every update (after first print)
        if done > self._workers:
            up = self._workers + 2
            print(f"\033[{up}A", end="", flush=True)

        print(f"  [{ts}]  [{bar}]  {pct*100:.0f}%  {done}/{total}  {elapsed/60:.1f}m elapsed  ~{eta:.1f}m left")
        for line in worker_lines:
            print(line)
        print("", flush=True)

    async def _run_batches(self, combos: list, candles: list) -> list[OptimisationResult]:
        """Run all combos in a process pool for true parallelism."""
        loop = asyncio.get_event_loop()
        results = []
        start_wall = time.monotonic()
        total = len(combos)

        # Serialise candles to plain dicts for pickling across process boundary
        candle_dicts = [
            {
                "timestamp": c.timestamp.isoformat(),
                "open": c.open, "high": c.high,
                "low": c.low, "close": c.close, "volume": c.volume,
            }
            for c in candles
        ]
        config_dict = self._config.model_dump()

        with ProcessPoolExecutor(max_workers=self._workers) as pool:
            futures = [
                loop.run_in_executor(
                    pool,
                    _replay_worker,
                    params, candle_dicts, config_dict, self._strategy, self._symbol,
                )
                for params in combos
            ]
            for i, fut in enumerate(asyncio.as_completed(futures), 1):
                result = await fut
                results.append(result)
                if i % 50 == 0 or i == total:
                    self._print_progress(i, total, start_wall)

        elapsed = time.monotonic() - start_wall
        avg = elapsed / len(results) if results else 0
        print(f"  Done: {len(results)}/{total} in {elapsed/60:.1f}m ({avg:.1f}s/run avg)", flush=True)
        return results

    def _format_results(self, results: list[OptimisationResult], top: int = 10) -> list[dict[str, Any]]:
        results.sort(key=lambda r: r.sharpe, reverse=True)
        return [
            {"params": r.params, "sharpe": r.sharpe, "max_dd": r.max_dd,
             "return_pct": r.return_pct, "trades": r.trades}
            for r in results[:top]
        ]

    async def optimise(self, start: str, end: str | None = None, label: str = "Optimisation") -> list[dict[str, Any]]:
        combos = self._expand_grid(self._get_grid())
        candles = await self._load_candles(start, end)
        est_m = len(combos) * 4.5 / self._workers / 60
        print(f"\nOptimiser: {len(combos)} combinations for {self._symbol} | workers={self._workers}")
        print(f"  [{label}] {start} → {end or 'latest'} | Est: ~{est_m:.0f}m", flush=True)
        results = await self._run_batches(combos, candles)
        return self._format_results(results)

    async def optimise_neighbourhood(self, center: dict[str, Any], start: str,
                                     end: str | None = None, label: str = "Neighbourhood") -> list[dict[str, Any]]:
        combos = self._neighbourhood_grid(center)
        candles = await self._load_candles(start, end)
        print(f"\nOptimiser: {len(combos)} neighbourhood combos | [{label}]", flush=True)
        results = await self._run_batches(combos, candles)
        return self._format_results(results)

    async def test_params(self, params: dict[str, Any], start: str, end: str,
                          label: str = "Test") -> list[dict[str, Any]]:
        candles = await self._load_candles(start, end)
        print(f"\nOptimiser: 1 combination | [{label}]", flush=True)
        result = await self._run_single_replay(params, candles)
        return self._format_results([result], top=1)