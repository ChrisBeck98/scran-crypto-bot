"""
Technical signal source — EMA crossover + RSI on 1h OHLCV candles.

Phase 3 implementation.

Signal logic (from spec):
  Buy  — EMA12 crosses above EMA26 AND RSI(14) < oversold  (confluence required)
  Sell — EMA12 crosses below EMA26 OR  RSI(14) > overbought (either sufficient)

Tier 1 enhancements (each independently toggleable via config):
  Trend filter   — suppresses buy signals when price < 200-period EMA
  Volume filter  — suppresses signals when volume is below average
  ATR stops      — passes current ATR via signal metadata so bot_runner
                   can set dynamic stops sized to actual volatility

Confidence is derived from RSI distance from threshold.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import Candle, TradeSignal
from app.data.indicators import (
    atr,
    ema,
    ema_crossover,
    rsi,
    rsi_confidence,
    trend_filter,
    volume_filter,
)
from app.data.market_data import MarketDataFetcher
from app.signals.base_signal_source import BaseSignalSource

log = logging.getLogger(__name__)

_MIN_CANDLES = 50


class TechnicalSignalSource(BaseSignalSource):
    """
    Generates buy/sell signals from EMA crossover (12/26) and RSI (14)
    on 1h OHLCV candles fetched from Kraken via CCXT.

    Tier 1 enhancements controlled by config flags:
      TECHNICAL_TREND_FILTER_ENABLED  — trend filter (200 EMA)
      TECHNICAL_VOLUME_FILTER_ENABLED — volume confirmation
      TECHNICAL_ATR_STOP_ENABLED      — ATR-based dynamic stops
    """

    def __init__(self, config: BotConfig, clock: Clock, fetcher: MarketDataFetcher) -> None:
        self._config = config
        self._clock = clock
        self._fetcher = fetcher

    async def get_signals(self) -> list[TradeSignal]:
        """Fetch candles for all configured symbols, run indicators, return signals."""
        signals: list[TradeSignal] = []
        for symbol in self._config.core_allowed_symbols:
            try:
                signal = await self._evaluate_symbol(symbol)
                if signal:
                    signals.append(signal)
            except Exception as e:
                log.error(f"Error evaluating {symbol}: {e}")
        return signals

    async def _evaluate_symbol(self, symbol: str) -> TradeSignal | None:
        """
        Evaluate one symbol and return a signal or None.

        Applies filters in order:
          1. Trend filter (if enabled) — skip buy if price < trend EMA
          2. Volume filter (if enabled) — skip if volume below average
          3. EMA crossover + RSI logic
          4. ATR calculation (if enabled) — attached to signal metadata
        """
        cfg = self._config

        # Request enough candles for all indicators, including trend filter
        min_limit = max(
            100,
            cfg.technical_ema_slow + cfg.technical_rsi_period + 10,
            cfg.technical_trend_filter_period + 10 if cfg.technical_trend_filter_enabled else 0,
            cfg.technical_atr_period + 10 if cfg.technical_atr_stop_enabled else 0,
        )

        candles = await self._fetcher.get_ohlcv(
            symbol,
            timeframe=cfg.technical_candle_interval,
            limit=min_limit,
        )

        if len(candles) < _MIN_CANDLES:
            log.warning(f"Insufficient candles for {symbol}: got {len(candles)}, need {_MIN_CANDLES}")
            return None

        closes  = [c.close  for c in candles]
        highs   = [c.high   for c in candles]
        lows    = [c.low    for c in candles]
        volumes = [c.volume for c in candles]

        # ------------------------------------------------------------------ #
        # Core indicators
        # ------------------------------------------------------------------ #
        fast_ema   = ema(closes, cfg.technical_ema_fast)
        slow_ema   = ema(closes, cfg.technical_ema_slow)
        rsi_values = rsi(closes, cfg.technical_rsi_period)

        current_rsi  = rsi_values[-1]
        current_fast = fast_ema[-1]
        current_slow = slow_ema[-1]

        if any(v is None for v in [current_rsi, current_fast, current_slow]):
            log.debug(f"Insufficient indicator data for {symbol}")
            return None

        crossover     = ema_crossover(fast_ema, slow_ema)
        current_price = closes[-1]

        # ------------------------------------------------------------------ #
        # ATR calculation (always computed when enabled, used by both sides)
        # ------------------------------------------------------------------ #
        current_atr: float | None = None
        if cfg.technical_atr_stop_enabled:
            atr_values = atr(highs, lows, closes, cfg.technical_atr_period)
            current_atr = atr_values[-1]

        # ------------------------------------------------------------------ #
        # Trend filter — checked for buy signals only
        # ------------------------------------------------------------------ #
        trend_is_up: bool | None = None
        if cfg.technical_trend_filter_enabled:
            trend_is_up = trend_filter(closes, cfg.technical_trend_filter_period)

        # ------------------------------------------------------------------ #
        # Volume filter
        # ------------------------------------------------------------------ #
        volume_confirms: bool | None = None
        if cfg.technical_volume_filter_enabled:
            volume_confirms = volume_filter(
                volumes,
                cfg.technical_volume_filter_period,
                cfg.technical_volume_filter_multiplier,
            )

        log.debug(
            f"{symbol} EMA{cfg.technical_ema_fast}={current_fast:.2f} "
            f"EMA{cfg.technical_ema_slow}={current_slow:.2f} "
            f"RSI={current_rsi:.1f} crossover={crossover}"
            + (f" trend={'up' if trend_is_up else 'down' if trend_is_up is False else 'n/a'}"
               if cfg.technical_trend_filter_enabled else "")
            + (f" vol={'ok' if volume_confirms else 'low' if volume_confirms is False else 'n/a'}"
               if cfg.technical_volume_filter_enabled else "")
            + (f" ATR={current_atr:.2f}" if current_atr else "")
        )

        # ------------------------------------------------------------------ #
        # Sell logic — either condition is sufficient
        # (filters not applied to sells — don't suppress exits)
        # ------------------------------------------------------------------ #
        rsi_overbought = current_rsi > cfg.technical_rsi_overbought
        bearish_cross  = crossover == "bearish"

        if rsi_overbought or bearish_cross:
            reasons = []
            if bearish_cross:
                reasons.append(f"EMA{cfg.technical_ema_fast} crossed below EMA{cfg.technical_ema_slow}")
            if rsi_overbought:
                reasons.append(f"RSI {current_rsi:.1f} > {cfg.technical_rsi_overbought}")

            confidence = rsi_confidence(current_rsi, cfg.technical_rsi_oversold, cfg.technical_rsi_overbought)
            metadata   = self._build_metadata(current_atr, trend_is_up, volume_confirms)
            return self._make_signal(symbol, "sell", confidence, " | ".join(reasons), current_price, metadata)

        # ------------------------------------------------------------------ #
        # Buy logic
        # ------------------------------------------------------------------ #
        rsi_oversold   = current_rsi < cfg.technical_rsi_oversold
        bullish_cross  = crossover == "bullish"

        if cfg.technical_confluence_required:
            buy_triggered = bullish_cross and rsi_oversold
        else:
            buy_triggered = bullish_cross or rsi_oversold

        if not buy_triggered:
            return None

        # Apply trend filter to buys
        if cfg.technical_trend_filter_enabled and trend_is_up is False:
            log.debug(f"{symbol} buy signal suppressed — price below {cfg.technical_trend_filter_period}-period trend EMA")
            return None

        # Apply volume filter
        if cfg.technical_volume_filter_enabled and volume_confirms is False:
            log.debug(f"{symbol} buy signal suppressed — volume below {cfg.technical_volume_filter_multiplier}x average")
            return None

        reasons = []
        if bullish_cross:
            reasons.append(f"EMA{cfg.technical_ema_fast} crossed above EMA{cfg.technical_ema_slow}")
        if rsi_oversold:
            reasons.append(f"RSI {current_rsi:.1f} < {cfg.technical_rsi_oversold}")
        if cfg.technical_trend_filter_enabled and trend_is_up:
            reasons.append(f"above {cfg.technical_trend_filter_period}EMA (trend up)")
        if cfg.technical_volume_filter_enabled and volume_confirms:
            reasons.append("volume confirmed")

        confidence = rsi_confidence(current_rsi, cfg.technical_rsi_oversold, cfg.technical_rsi_overbought)
        metadata   = self._build_metadata(current_atr, trend_is_up, volume_confirms)
        return self._make_signal(symbol, "buy", confidence, " | ".join(reasons), current_price, metadata)

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    def _build_metadata(
        self,
        current_atr: float | None,
        trend_is_up: bool | None,
        volume_confirms: bool | None,
    ) -> dict:
        """Build signal metadata dict carrying indicator values for downstream use."""
        meta = {}
        if current_atr is not None:
            meta["atr"] = round(current_atr, 4)
        if trend_is_up is not None:
            meta["trend_up"] = trend_is_up
        if volume_confirms is not None:
            meta["volume_ok"] = volume_confirms
        return meta

    def _make_signal(
        self,
        symbol: str,
        side: str,
        confidence: float,
        reason: str,
        price: float,
        metadata: dict | None = None,
    ) -> TradeSignal:
        asset  = symbol.split("/")[0]
        signal = TradeSignal(
            source="technical",
            symbol=symbol,
            asset=asset,
            side=side,
            confidence=confidence,
            timestamp=self._clock.now(),
            reason=reason,
            observed_price=price,
            metadata=metadata or {},
        )
        log.info(f"Technical signal: {symbol} {side.upper()} confidence={confidence:.2f} — {reason}")
        return signal
