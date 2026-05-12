"""Abstract base class for all signal sources."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.core.models import TradeSignal


class BaseSignalSource(ABC):
    """
    Signal source interface.

    All signal sources — manual, technical, on-chain — implement this interface.
    The bot_runner only depends on BaseSignalSource; switching sources is a
    single config change.
    """

    @abstractmethod
    async def get_signals(self) -> list[TradeSignal]:
        """
        Return pending signals for this loop iteration.

        Implementations must ensure signals are not returned twice —
        once a signal is returned it must be consumed or marked as processed.

        Returns:
            List of TradeSignal objects, possibly empty.
        """
        ...
