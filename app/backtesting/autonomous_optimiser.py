"""
Backtesting CLI entry point.

Usage:
    python -m app.backtesting.run
    python -m app.backtesting.run --start 2023-01-01
    python -m app.backtesting.run --start 2023-01-01 --end 2024-01-01
    python -m app.backtesting.run --optimise --strategy bollinger
    python -m app.backtesting.run --optimise --symbol ETH/GBP --workers 8
    python -m app.backtesting.run --refresh
    python -m app.backtesting.run --info
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from app.logging_config import setup_logging

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crypto bot backtesting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--symbol", default="BTC/GBP", help="Symbol to backtest (default: BTC/GBP)")
    parser.add_argument("--strategy", default=None, choices=["technical", "bollinger"],
                        help="Signal strategy (default: from .env SIGNAL_SOURCE)")
    parser.add_argument("--start", default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--end", default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch candles from Kraken")
    parser.add_argument("--optimise", action="store_true", help="Run parameter grid search")
    parser.add_argument("--top", type=int, default=20, help="Top N results to show (default: 20)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers (default: 4)")
    parser.add_argument("--info", action="store_true", help="Show cached candle info and exit")
    args = parser.parse_args()

    log_level = "ERROR" if args.optimise else "INFO"
    setup_logging(log_level)
    log = logging.getLogger(__name__)

    # ------------------------------------------------------------------ #
    # --info
    # ------------------------------------------------------------------ #
    if args.info:
        from app.backtesting.historical_data_loader import HistoricalDataLoader
        loader = HistoricalDataLoader()
        info = loader.get_csv_info(args.symbol)
        if info:
            print(f"\nCached data for {args.symbol}:")
            print(f"  File:    {info['path']}")
            print(f"  Candles: {info['candle_count']:,}")
            print(f"  Range:   {info['start_date']} → {info['end_date']}")
        else:
            print(f"No cached data for {args.symbol}.")
        return

    # ------------------------------------------------------------------ #
    # --optimise
    # ------------------------------------------------------------------ #
    if args.optimise:
        from app.backtesting.optimiser import Optimiser, BB_GRID, TECHNICAL_GRID
        from app.config import BotConfig

        strategy = args.strategy or "bollinger"
        start = args.start or "2022-01-01"
        config = BotConfig()

        print(f"\nStarting {strategy} optimiser for {args.symbol} "
              f"({start} → {args.end or 'latest'}) | workers={args.workers}")

        opt = Optimiser(config=config, symbol=args.symbol, strategy=strategy, workers=args.workers)
        results = await opt.optimise(start=start, end=args.end, label="Grid sweep")

        print(f"\n{'='*60}")
        print(f"  Top {min(args.top, len(results))} results")
        print(f"{'='*60}")
        for i, r in enumerate(results[:args.top], 1):
            print(f"  #{i:>2}  Sharpe={r['sharpe']:>6.2f}  "
                  f"Return={r['return_pct']:>+7.2f}%  "
                  f"DD={r['max_dd']:>5.2f}%  "
                  f"Trades={r['trades']:>4}  "
                  f"Params={r['params']}")
        print(f"{'='*60}\n")
        return

    # ------------------------------------------------------------------ #
    # Default: single backtest
    # ------------------------------------------------------------------ #
    from app.backtesting.backtest_runner import BacktestRunner
    strategy = args.strategy or "technical"
    log.info(f"Starting {strategy} backtest for {args.symbol}...")

    import os
    os.environ["SIGNAL_SOURCE"] = strategy
    runner = BacktestRunner()
    await runner.run(
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        force_refresh=args.refresh,
    )


if __name__ == "__main__":
    asyncio.run(main())