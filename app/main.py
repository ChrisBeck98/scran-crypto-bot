"""
Crypto trading bot — entry point.

Usage:
    python -m app.main

The bot reads all config from .env. See .env.example for all options.
Paper trading mode is the default — no API keys required.
"""

from __future__ import annotations

import asyncio
import sys

# Windows: use SelectorEventLoop so aiodns/aiohttp DNS resolution works.
# ProactorEventLoop (Windows default) is incompatible with c-ares DNS.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def main() -> None:
    """Start the bot."""
    try:
        from app.core.bot_runner import run
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nBot stopped by user.")
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
