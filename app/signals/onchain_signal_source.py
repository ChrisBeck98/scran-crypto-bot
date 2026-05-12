"""
On-chain signal source — reads from the wallet scanner process via shared SQLite.

Phase 7 implementation stub.
"""

from __future__ import annotations

import logging

from app.core.models import TradeSignal
from app.signals.base_signal_source import BaseSignalSource

log = logging.getLogger(__name__)

_MAX_SIGNAL_AGE_SECONDS = 300   # Signals older than 5 minutes are ignored


class OnchainSignalSource(BaseSignalSource):
    """
    Reads pending signals written by the wallet scanner process from
    shared/scanner.db signals table.

    The scanner is a separate process that monitors on-chain wallets
    on Ethereum and Solana. When a tracked wallet makes a significant
    trade, the scanner writes a row to the shared signals table.

    This source reads those rows and surfaces them as TradeSignals for
    ETH/GBP and SOL/GBP. Only signals younger than MAX_SIGNAL_AGE_SECONDS
    are returned — stale signals are discarded.

    Implemented in Phase 7. Currently raises NotImplementedError.
    """

    async def get_signals(self) -> list[TradeSignal]:
        """Read and return on-chain signals from shared/scanner.db. Phase 7."""
        raise NotImplementedError("OnchainSignalSource not implemented until Phase 7")
