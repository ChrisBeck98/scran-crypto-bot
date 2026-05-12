"""
Core crypto trading engine — Phase 3.

Manages signal generation for BTC/GBP (technical), ETH/GBP and SOL/GBP
(on-chain, Phase 7). In Phase 3, only the BTC technical path is active.

Note: CoreCryptoEngine is available as a structured class for Phase 5+,
but in Phases 3/4 the bot_runner directly calls TechnicalSignalSource —
the engine's tick() is wired in when the dashboard and notification layers
are added in Phase 5.
"""

from __future__ import annotations

import logging

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import TradeSignal
from app.data.market_data import MarketDataFetcher
from app.engines.base_engine import BaseEngine
from app.signals.technical_signal_source import TechnicalSignalSource

log = logging.getLogger(__name__)

# BTC uses technical signals; ETH/SOL use on-chain (Phase 7)
_TECHNICAL_SYMBOLS = {"BTC/GBP"}
_ONCHAIN_SYMBOLS = {"ETH/GBP", "SOL/GBP"}


class CoreCryptoEngine(BaseEngine):
    """
    Unified engine for BTC, ETH, and SOL trading.

    Phase 3:
      BTC/GBP — TechnicalSignalSource (EMA 12/26 + RSI 14 on 1h candles)
      ETH/GBP — stub (on-chain, Phase 7)
      SOL/GBP — stub (on-chain, Phase 7)

    tick() generates signals from all active sources. Returns a list of
    TradeSignal objects for the bot_runner to process through risk → exchange.
    """

    def __init__(self, config: BotConfig, clock: Clock, fetcher: MarketDataFetcher) -> None:
        self._config = config
        self._clock = clock
        self._fetcher = fetcher
        self._technical = TechnicalSignalSource(config, clock, fetcher)

    async def tick(self) -> list[TradeSignal]:
        """
        Generate signals for all active symbols this loop iteration.

        Returns:
            List of TradeSignal objects (may be empty).
        """
        signals: list[TradeSignal] = []

        if self._config.core_enabled:
            # BTC: technical signals
            try:
                btc_signals = await self._technical.get_signals()
                # Filter to BTC only — ETH/SOL handled separately in Phase 7
                signals.extend(
                    s for s in btc_signals if s.symbol in _TECHNICAL_SYMBOLS
                )
            except Exception as e:
                log.error(f"CoreCryptoEngine: error getting technical signals: {e}")

            # ETH/SOL: on-chain (Phase 7 — log and skip for now)
            for symbol in _ONCHAIN_SYMBOLS:
                if symbol in self._config.core_allowed_symbols:
                    log.debug(
                        f"CoreCryptoEngine: {symbol} on-chain signals not yet active "
                        f"(Phase 7)"
                    )

        return signals
