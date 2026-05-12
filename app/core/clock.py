"""
Clock abstraction for the entire bot.

Every module that needs the current time uses a Clock instance — never
datetime.now() directly. This makes backtesting possible without rewriting
any strategy or portfolio code: swap RealClock for SimulationClock and the
whole system replays on historical time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone


class Clock(ABC):
    """Abstract base class for time providers."""

    @abstractmethod
    def now(self) -> datetime:
        """Return the current time as a UTC timezone-aware datetime."""
        ...


class RealClock(Clock):
    """
    Live clock backed by the system clock.

    Used in production. Returns datetime.now(timezone.utc) on every call.
    """

    def now(self) -> datetime:
        """Return the real current UTC time."""
        return datetime.now(timezone.utc)


class SimulationClock(Clock):
    """
    Deterministic clock for backtesting and unit tests.

    Time is controlled externally via set() and advance(). The clock never
    moves on its own. Use in tests to pin time and in the replay engine to
    step through historical candles.
    """

    def __init__(self, start: datetime) -> None:
        """
        Initialise the simulation clock.

        Args:
            start: The starting datetime. Must be timezone-aware. If a naive
                   datetime is passed it will be treated as UTC.
        """
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        self._current: datetime = start

    def now(self) -> datetime:
        """Return the current simulated time."""
        return self._current

    def set(self, dt: datetime) -> None:
        """
        Jump the clock to an exact datetime.

        Args:
            dt: Target datetime. Must be timezone-aware.
        """
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        self._current = dt

    def advance(self, seconds: float) -> None:
        """
        Advance the clock by a number of seconds.

        Args:
            seconds: Number of seconds to advance. Can be fractional.
                     Must be non-negative (clocks don't go backwards).
        """
        if seconds < 0:
            raise ValueError(f"Cannot advance clock backwards ({seconds}s)")
        self._current += timedelta(seconds=seconds)
