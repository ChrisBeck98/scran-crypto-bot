"""
Autonomous optimiser CLI entry point.

Usage:
    python -m app.backtesting.run_autonomous

    # Custom windows:
    python -m app.backtesting.run_autonomous --strategy bollinger --primary-start 2022-01-01 --oos-start 2019-01-01 --oos-end 2021-12-31

    # Include cross-asset testing:
    python -m app.backtesting.run_autonomous --symbols BTC/GBP ETH/GBP SOL/GBP

    # Resume an interrupted campaign:
    python -m app.backtesting.run_autonomous --resume

    # Start fresh (ignore saved state):
    python -m app.backtesting.run_autonomous --fresh
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from app.logging_config import setup_logging


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous multi-round optimisation campaign",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Runs 5 rounds of self-directed optimisation with Discord notifications:
  Round 1 — Broad grid sweep on primary window
  Round 2 — Neighbourhood refinement around best params
  Round 3 — Out-of-sample validation on different window
  Round 4 — Cross-asset test (if multiple symbols specified)
  Round 5 — Regime stress tests (2022 bear, 2020 crash, 2024 bull)

State is saved after each round — safe to interrupt and resume.
        """,
    )
    parser.add_argument(
        "--strategy", default="bollinger",
        choices=["technical", "bollinger"],
        help="Signal strategy to optimise (default: bollinger)",
    )
    parser.add_argument(
        "--primary-start", default="2022-01-01", metavar="YYYY-MM-DD",
        help="Start of primary optimisation window (default: 2022-01-01)",
    )
    parser.add_argument(
        "--primary-end", default=None, metavar="YYYY-MM-DD",
        help="End of primary window (default: latest available candle)",
    )
    parser.add_argument(
        "--oos-start", default="2019-01-01", metavar="YYYY-MM-DD",
        help="Start of out-of-sample validation window (default: 2019-01-01)",
    )
    parser.add_argument(
        "--oos-end", default="2021-12-31", metavar="YYYY-MM-DD",
        help="End of OOS validation window (default: 2021-12-31)",
    )
    parser.add_argument(
        "--symbols", nargs="+", default=["BTC/GBP"],
        metavar="SYMBOL",
        help="Symbols to test (first = primary, rest = cross-asset). Default: BTC/GBP",
    )
    parser.add_argument(
        "--workers", type=int, default=2,
        help="Concurrent workers per optimiser run (default: 2)",
    )
    parser.add_argument(
        "--resume", action="store_true", default=True,
        help="Resume from saved state if available (default: true)",
    )
    parser.add_argument(
        "--fresh", action="store_true", default=False,
        help="Start a fresh campaign, ignoring any saved state",
    )
    args = parser.parse_args()

    # ERROR level — suppress noise during long optimiser runs
    setup_logging("ERROR")
    log = logging.getLogger(__name__)

    # Silence noisy loggers
    for name in [
        "app.signals.technical_signal_source",
        "app.signals.bollinger_signal_source",
        "app.backtesting.replay_engine",
        "app.risk.risk_manager",
        "app.portfolio.portfolio_manager",
        "app.exchanges.paper_exchange",
        "app.portfolio.position_tracker",
        "app.portfolio.cgt_tracker",
        "app.backtesting.optimiser",
    ]:
        logging.getLogger(name).setLevel(logging.CRITICAL)

    from app.config import BotConfig
    from app.backtesting.autonomous_optimiser import AutonomousOptimiser

    config = BotConfig()
    resume = args.resume and not args.fresh

    print(f"\n{'='*60}")
    print(f"  Autonomous Optimiser")
    print(f"{'='*60}")
    print(f"  Strategy:       {args.strategy}")
    print(f"  Primary window: {args.primary_start} → {args.primary_end or 'latest'}")
    print(f"  OOS window:     {args.oos_start} → {args.oos_end}")
    print(f"  Symbols:        {', '.join(args.symbols)}")
    print(f"  Workers:        {args.workers}")
    print(f"  Resume:         {resume}")
    print(f"  Discord:        {'enabled' if config.discord_webhook_url else 'disabled (set DISCORD_WEBHOOK_URL)'}")
    print(f"{'='*60}\n")

    campaign = AutonomousOptimiser(
        config=config,
        strategy=args.strategy,
        primary_start=args.primary_start,
        primary_end=args.primary_end,
        oos_start=args.oos_start,
        oos_end=args.oos_end,
        symbols=args.symbols,
        workers=args.workers,
        resume=resume,
    )

    state = await campaign.run()

    print(f"\n{'='*60}")
    print(f"  Campaign complete")
    print(f"{'='*60}")
    print(state.conclusion)
    print(f"{'='*60}\n")


if __name__ == "__main__":
    asyncio.run(main())
