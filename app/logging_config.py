"""
Logging configuration for the bot.

Sets up:
  - Console handler with human-readable coloured output (works on Windows via
    ANSI codes; falls back gracefully if the terminal doesn't support them)
  - File handler writing to logs/bot.log with daily rotation, 30-day retention
  - Log level driven by config

All modules use logging.getLogger(__name__) — never configure logging in
individual modules.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path


# ANSI colour codes — used only when stdout is a real TTY or on Windows with
# ANSI support enabled.
_RESET = "\033[0m"
_COLOURS = {
    logging.DEBUG: "\033[36m",     # cyan
    logging.INFO: "\033[32m",      # green
    logging.WARNING: "\033[33m",   # yellow
    logging.ERROR: "\033[31m",     # red
    logging.CRITICAL: "\033[35m",  # magenta
}


class _ColouredFormatter(logging.Formatter):
    """
    Logging formatter that adds ANSI colour codes to the level name.

    Falls back to plain text if the stream is not a TTY or colour is disabled.
    """

    def __init__(self, fmt: str, use_colour: bool = True) -> None:
        super().__init__(fmt)
        self._use_colour = use_colour

    def format(self, record: logging.LogRecord) -> str:
        if self._use_colour:
            colour = _COLOURS.get(record.levelno, _RESET)
            record.levelname = f"{colour}{record.levelname:<8}{_RESET}"
        else:
            record.levelname = f"{record.levelname:<8}"
        return super().format(record)


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure logging for the entire application.

    Call this once at startup from bot_runner / main. Subsequent calls are
    no-ops if the root logger already has handlers (prevents duplicate output
    in tests that call setup multiple times).

    Args:
        log_level: String log level, e.g. "DEBUG", "INFO", "WARNING".
    """
    root = logging.getLogger()

    if root.handlers:
        # Already configured — don't add duplicate handlers
        return

    level = getattr(logging, log_level.upper(), logging.INFO)
    root.setLevel(level)

    # ------------------------------------------------------------------ #
    # Console handler
    # ------------------------------------------------------------------ #
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    # Enable colour on Windows if ANSI is available (Windows 10+)
    use_colour = False
    if sys.stdout.isatty():
        if sys.platform == "win32":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                # Enable VIRTUAL_TERMINAL_PROCESSING
                kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
                use_colour = True
            except Exception:
                pass
        else:
            use_colour = True

    console_fmt = "[%(asctime)s] %(levelname)s %(name)s — %(message)s"
    console_handler.setFormatter(_ColouredFormatter(console_fmt, use_colour=use_colour))
    root.addHandler(console_handler)

    # ------------------------------------------------------------------ #
    # File handler
    # ------------------------------------------------------------------ #
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    file_handler = logging.handlers.TimedRotatingFileHandler(
        filename=log_dir / "bot.log",
        when="midnight",
        backupCount=30,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_fmt = "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s"
    file_handler.setFormatter(logging.Formatter(file_fmt))
    root.addHandler(file_handler)

    # Quieten noisy third-party loggers
    logging.getLogger("ccxt").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("aiohttp").setLevel(logging.WARNING)
