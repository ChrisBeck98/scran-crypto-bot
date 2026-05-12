"""
Bollinger Band signal source — mean reversion strategy.

Strategy logic:
  Buy  — price closes BELOW the lower band (%B < 0) AND RSI < oversold threshold
  Sell — price closes ABOVE the upper band (%B > 1) OR RSI > overbought threshold
          OR price returns to middle band (mean reversion complete)

This is structurally different from the EMA/RSI momentum strategy:
  - EMA/RSI chases breakouts (buy when price starts rising)
  - Bollinger Bands fades extremes (buy when price is statistically depressed,
    sell when it returns to the mean)

On BTC, mean reversion is more reliable than momentum in choppy/ranging markets,
which characterises most of the 2022-25 period.

Tier 1 enhancements (shared with TechnicalSignalSource):
  Trend filter   — only buy when price > N-period EMA (avoid buying in downtrends)
  Volume filter  — only trade when volume > N-period average × multiplier
  ATR stops      — dynamic stops sized to actual volatility via signal metadata

Exit modes (bb_exit_mode):
  "band"   — exit when price touches upper band (purist mean reversion)
  "rsi"    — exit on RSI overbought only
  "either" — whichever fires first (recommended)
"""

from __future__ import annotations

import logging

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import TradeSignal
from app.data.indicators import (
    atr,
    bb_confidence,
    bollinger_bands,
    ema,
    rsi,
    trend_filter,
    volume_filter,
)
from app.data.market_data import MarketDataFetcher
from app.signals.base_signal_source import BaseSignalSource

log = logging.getLogger(__name__)

_MIN_CANDLES = 50


class BollingerSignalSource(BaseSignalSource):
    """
    Generates buy/sell signals from Bollinger Bands (20, 2σ) with RSI
    confirmation and optional Tier 1 filters.

    Buy conditions:
      - Price below lower band (%B < 0) — statistically oversold
      - RSI < bb_rsi_oversold — momentum confirms weakness
      - (With confluence required: both must be true)
      - Trend filter passes (if enabled)
      - Volume filter passes (if enabled)

    Sell conditions (any of):
      - Price above upper band (%B > 1) — band exit mode
      - RSI > bb_rsi_overbought — RSI exit mode
      - Price crosses above middle band from below — mean reversion complete
    """

    def __init__(self, config: BotConfig, clock: Clock, fetcher: MarketDataFetcher) -> None:
        self._config = config
        self._clock = clock
        self._fetcher = fetcher

    async def get_signals(self) -> list[TradeSignal]:
        """Evaluate all configured symbols and return signals."""
        signals: list[TradeSignal] = []
        for symbol in self._config.core_allowed_symbols:
            try:
                signal = await self._evaluate_symbol(symbol)
                if signal:
                    signals.append(signal)
            except Exception as e:
                log.error(f"BollingerSignalSource error evaluating {symbol}: {e}")
        return signals

    async def _evaluate_symbol(self, symbol: str) -> TradeSignal | None:
        cfg = self._config

        # Request enough candles for all indicators
        min_limit = max(
            _MIN_CANDLES,
            cfg.bb_period + 10,
            cfg.bb_rsi_period + 10,
            cfg.technical_trend_filter_period + 10 if cfg.technical_trend_filter_enabled else 0,
            cfg.technical_atr_period + 10 if cfg.technical_atr_stop_enabled else 0,
        )

        candles = await self._fetcher.get_ohlcv(
            symbol,
            timeframe=cfg.bb_candle_interval,
            limit=min_limit,
        )

        if len(candles) < _MIN_CANDLES:
            log.warning(f"Insufficient candles for {symbol}: {len(candles)}")
            return None

        closes  = [c.close  for c in candles]
        highs   = [c.high   for c in candles]
        lows    = [c.low    for c in candles]
        volumes = [c.volume for c in candles]

        # ------------------------------------------------------------------ #
        # Core indicators
        # ------------------------------------------------------------------ #
        bands      = bollinger_bands(closes, cfg.bb_period, cfg.bb_std_dev)
        rsi_values = rsi(closes, cfg.bb_rsi_period)

        current_pct_b  = bands["pct_b"][-1]
        current_upper  = bands["upper"][-1]
        current_middle = bands["middle"][-1]
        current_lower  = bands["lower"][-1]
        current_rsi    = rsi_values[-1]
        current_price  = closes[-1]
        prev_price     = closes[-2] if len(closes) > 1 else closes[-1]
        prev_middle    = bands["middle"][-2] if len(closes) > 1 else bands["middle"][-1]

        if any(v is None for v in [current_pct_b, current_rsi, current_upper, current_middle, current_lower]):
            log.debug(f"Insufficient indicator data for {symbol}")
            return None

        # ------------------------------------------------------------------ #
        # Tier 1 filters
        # ------------------------------------------------------------------ #
        current_atr: float | None = None
        if cfg.technical_atr_stop_enabled:
            atr_values = atr(highs, lows, closes, cfg.technical_atr_period)
            current_atr = atr_values[-1]

        trend_is_up: bool | None = None
        if cfg.technical_trend_filter_enabled:
            trend_is_up = trend_filter(closes, cfg.technical_trend_filter_period)

        volume_confirms: bool | None = None
        if cfg.technical_volume_filter_enabled:
            volume_confirms = volume_filter(
                volumes,
                cfg.technical_volume_filter_period,
                cfg.technical_volume_filter_multiplier,
            )

        log.debug(
            f"{symbol} BB %B={current_pct_b:.3f} "
            f"upper={current_upper:.2f} mid={current_middle:.2f} lower={current_lower:.2f} "
            f"RSI={current_rsi:.1f}"
            + (f" trend={'up' if trend_is_up else 'down'}"
               if cfg.technical_trend_filter_enabled else "")
            + (f" vol={'ok' if volume_confirms else 'low'}"
               if cfg.technical_volume_filter_enabled else "")
        )

        # ------------------------------------------------------------------ #
        # Sell logic — checked before buy (don't re-enter immediately after sell)
        # Filters NOT applied to sells — never suppress exit signals
        # ------------------------------------------------------------------ #
        rsi_overbought   = current_rsi    > cfg.bb_rsi_overbought
        above_upper_band = current_pct_b  > 1.0

        # Middle band cross: price was below middle, now at or above it
        # Only trigger if we were below middle (mean reversion complete)
        middle_cross = (
            prev_price is not None
            and prev_middle is not None
            and prev_price < prev_middle
            and current_price >= current_middle
        )

        sell_triggered = False
        sell_reasons: list[str] = []

        if cfg.bb_exit_mode in ("band", "either") and above_upper_band:
            sell_triggered = True
            sell_reasons.append(f"%B {current_pct_b:.2f} > 1.0 (above upper band)")

        if cfg.bb_exit_mode in ("rsi", "either") and rsi_overbought:
            sell_triggered = True
            sell_reasons.append(f"RSI {current_rsi:.1f} > {cfg.bb_rsi_overbought}")

        if middle_cross:
            sell_triggered = True
            sell_reasons.append(f"price crossed above middle band £{current_middle:.2f}")

        if sell_triggered:
            confidence = bb_confidence(current_pct_b)
            metadata   = self._build_metadata(current_atr, trend_is_up, volume_confirms, current_pct_b)
            return self._make_signal(
                symbol, "sell", confidence,
                " | ".join(sell_reasons), current_price, metadata
            )

        # ------------------------------------------------------------------ #
        # Buy logic
        # ------------------------------------------------------------------ #
        below_lower_band = current_pct_b < 0.0
        rsi_oversold     = current_rsi   < cfg.bb_rsi_oversold

        if cfg.bb_confluence_required:
            buy_triggered = below_lower_band and rsi_oversold
        else:
            buy_triggered = below_lower_band or rsi_oversold

        if not buy_triggered:
            return None

        # Apply trend filter — only suppress buys
        if cfg.technical_trend_filter_enabled and trend_is_up is False:
            log.debug(
                f"{symbol} BB buy suppressed — price below "
                f"{cfg.technical_trend_filter_period}-period trend EMA"
            )
            return None

        # Apply volume filter
        if cfg.technical_volume_filter_enabled and volume_confirms is False:
            log.debug(f"{symbol} BB buy suppressed — volume below threshold")
            return None

        buy_reasons: list[str] = []
        if below_lower_band:
            buy_reasons.append(
                f"%B {current_pct_b:.3f} < 0 (below lower band £{current_lower:.2f})"
            )
        if rsi_oversold:
            buy_reasons.append(f"RSI {current_rsi:.1f} < {cfg.bb_rsi_oversold}")
        if cfg.technical_trend_filter_enabled and trend_is_up:
            buy_reasons.append(f"above {cfg.technical_trend_filter_period}EMA (trend up)")
        if cfg.technical_volume_filter_enabled and volume_confirms:
            buy_reasons.append("volume confirmed")

        confidence = bb_confidence(current_pct_b)
        metadata   = self._build_metadata(current_atr, trend_is_up, volume_confirms, current_pct_b)
        return self._make_signal(
            symbol, "buy", confidence,
            " | ".join(buy_reasons), current_price, metadata
        )

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    def _build_metadata(
        self,
        current_atr: float | None,
        trend_is_up: bool | None,
        volume_confirms: bool | None,
        pct_b: float | None,
    ) -> dict:
        meta: dict = {}
        if current_atr is not None:
            meta["atr"] = round(current_atr, 4)
        if trend_is_up is not None:
            meta["trend_up"] = trend_is_up
        if volume_confirms is not None:
            meta["volume_ok"] = volume_confirms
        if pct_b is not None:
            meta["pct_b"] = round(pct_b, 4)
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
        signal = TradeSignal(
            source="bollinger",
            symbol=symbol,
            asset=symbol.split("/")[0],
            side=side,
            confidence=confidence,
            timestamp=self._clock.now(),
            reason=reason,
            observed_price=price,
            metadata=metadata or {},
        )
        log.info(
            f"Bollinger signal: {symbol} {side.upper()} "
            f"confidence={confidence:.2f} — {reason}"
        )
        return signal
