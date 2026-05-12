"""Abstract base class for trading engines."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEngine(ABC):
    """
    Trading engine interface.

    Each engine manages signals → risk → orders for a specific strategy.
    The bot_runner calls tick() on each registered engine every loop.
    """

    @abstractmethod
    async def tick(self) -> None:
        """Execute one loop iteration: process signals, check exits, manage orders."""
        ...
