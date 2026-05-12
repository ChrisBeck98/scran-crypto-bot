"""
Technical indicator calculations — pure functions.

No state, no I/O, no dependencies beyond stdlib. Every function takes a
plain list of floats and returns floats or a list of floats. This makes
them trivially unit-testable with hand-crafted price series.

Indicators implemented:
  - EMA (Exponential Moving Average)
  - RSI (Relative Strength Index, Wilder smoothing)
  - EMA crossover signal detection
"""

from __future__ import annotations


def ema(prices: list[float], period: int) -> list[float]:
    """
    Calculate Exponential Moving Average for a price series.

    Uses the standard EMA smoothing factor: k = 2 / (period + 1).
    The first value is seeded with the SMA of the first `period` prices.
    Returns a list the same length as prices; the first (period - 1)
    values are None (insufficient data).

    Args:
        prices: List of closing prices, oldest first.
        period: EMA period (e.g. 12 or 26).

    Returns:
        List of EMA values, same length as prices. First (period-1)
        entries are None.
    """
    if len(prices) < period:
        return [None] * len(prices)

    k = 2.0 / (period + 1)
    result: list[float | None] = [None] * (period - 1)

    # Seed with SMA of first `period` values
    seed = sum(prices[:period]) / period
    result.append(seed)

    for price in prices[period:]:
        prev = result[-1]
        result.append(price * k + prev * (1 - k))

    return result


def rsi(prices: list[float], period: int = 14) -> list[float | None]:
    """
    Calculate RSI (Relative Strength Index) using Wilder's smoothing.

    Wilder smoothing uses a smoothing factor of 1/period rather than
    the standard EMA factor, giving a slower, smoother RSI. This matches
    the default used by TradingView and most trading platforms.

    Returns a list the same length as prices; the first `period` values
    are None (insufficient data for the initial average).

    Args:
        prices: List of closing prices, oldest first.
        period: RSI period (default 14, Wilder standard).

    Returns:
        List of RSI values (0–100 scale). First `period` entries are None.
    """
    if len(prices) < period + 1:
        return [None] * len(prices)

    result: list[float | None] = [None] * period

    # Calculate initial gains and losses over first `period` changes
    gains = []
    losses = []
    for i in range(1, period + 1):
        change = prices[i] - prices[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))

    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    # First RSI value
    if avg_loss == 0:
        result.append(100.0)
    else:
        rs = avg_gain / avg_loss
        result.append(100.0 - (100.0 / (1.0 + rs)))

    # Wilder smoothing for remaining values
    for i in range(period + 1, len(prices)):
        change = prices[i] - prices[i - 1]
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

        if avg_loss == 0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100.0 - (100.0 / (1.0 + rs)))

    return result


def ema_crossover(
    fast_ema: list[float | None],
    slow_ema: list[float | None],
) -> str | None:
    """
    Detect an EMA crossover on the two most recent candles.

    A crossover is only valid when:
      - Both the previous and current values are not None
      - The relationship between fast and slow changed between candles

    Args:
        fast_ema: Series of fast EMA values (e.g. EMA 12), oldest first.
        slow_ema: Series of slow EMA values (e.g. EMA 26), oldest first.

    Returns:
        "bullish"  — fast crossed above slow (buy signal)
        "bearish"  — fast crossed below slow (sell signal)
        None       — no crossover on this candle, or insufficient data
    """
    if len(fast_ema) < 2 or len(slow_ema) < 2:
        return None

    prev_fast = fast_ema[-2]
    prev_slow = slow_ema[-2]
    curr_fast = fast_ema[-1]
    curr_slow = slow_ema[-1]

    if any(v is None for v in [prev_fast, prev_slow, curr_fast, curr_slow]):
        return None

    was_below = prev_fast < prev_slow
    is_above = curr_fast > curr_slow

    was_above = prev_fast > prev_slow
    is_below = curr_fast < curr_slow

    if was_below and is_above:
        return "bullish"
    if was_above and is_below:
        return "bearish"
    return None


def rsi_confidence(
    rsi_value: float,
    oversold: float,
    overbought: float,
) -> float:
    """
    Convert an RSI value into a signal confidence score (0.5–1.0).

    For buy signals (RSI below oversold threshold):
      The further RSI is below the oversold level, the stronger the signal.
      RSI exactly at threshold → confidence 0.5
      RSI at 0 → confidence 1.0

    For sell signals (RSI above overbought threshold):
      The further RSI is above overbought, the stronger the signal.
      RSI exactly at threshold → confidence 0.5
      RSI at 100 → confidence 1.0

    Args:
        rsi_value: Current RSI value (0–100).
        oversold: Oversold threshold (e.g. 35.0).
        overbought: Overbought threshold (e.g. 65.0).

    Returns:
        Confidence float between 0.5 and 1.0.
    """
    if rsi_value <= oversold:
        # Buy confidence: scales from 0.5 (at threshold) to 1.0 (at RSI=0)
        distance = oversold - rsi_value      # 0 at threshold, oversold at RSI=0
        max_distance = oversold              # maximum possible distance
        confidence = 0.5 + 0.5 * (distance / max_distance) if max_distance > 0 else 0.5
    else:
        # Sell confidence: scales from 0.5 (at threshold) to 1.0 (at RSI=100)
        distance = rsi_value - overbought    # 0 at threshold, (100-overbought) at RSI=100
        max_distance = 100.0 - overbought
        confidence = 0.5 + 0.5 * (distance / max_distance) if max_distance > 0 else 0.5

    return round(min(1.0, max(0.5, confidence)), 4)


def sma(prices: list[float], period: int) -> list[float | None]:
    """
    Calculate Simple Moving Average for a price series.

    Returns a list the same length as prices. The first (period-1) values
    are None (insufficient data).

    Args:
        prices: List of values, oldest first.
        period: SMA period.
    """
    if len(prices) < period:
        return [None] * len(prices)

    result: list[float | None] = [None] * (period - 1)
    for i in range(period - 1, len(prices)):
        result.append(sum(prices[i - period + 1:i + 1]) / period)
    return result


def atr(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 14,
) -> list[float | None]:
    """
    Calculate Average True Range (ATR) using Wilder's smoothing.

    True Range is the greatest of:
      - Current high minus current low
      - Absolute value of current high minus previous close
      - Absolute value of current low minus previous close

    ATR is the Wilder-smoothed average of True Range, matching the
    calculation used by TradingView and most trading platforms.

    Args:
        highs:  List of high prices, oldest first.
        lows:   List of low prices, oldest first.
        closes: List of close prices, oldest first.
        period: ATR smoothing period (default 14).

    Returns:
        List of ATR values, same length as input. First `period` values
        are None (insufficient data).
    """
    n = len(closes)
    if n < period + 1 or len(highs) != n or len(lows) != n:
        return [None] * n

    # Calculate True Range for each candle (starting at index 1)
    true_ranges: list[float] = []
    for i in range(1, n):
        tr = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        true_ranges.append(tr)

    # Seed ATR with SMA of first `period` true ranges
    result: list[float | None] = [None] * period   # index 0 has no TR, indices 1..period-1 are None

    if len(true_ranges) < period:
        return [None] * n

    seed = sum(true_ranges[:period]) / period
    result.append(seed)   # ATR value at candle index `period`

    # Wilder smoothing: ATR[i] = (ATR[i-1] * (period-1) + TR[i]) / period
    for i in range(period, len(true_ranges)):
        prev_atr = result[-1]
        result.append((prev_atr * (period - 1) + true_ranges[i]) / period)

    return result


def trend_filter(
    closes: list[float],
    period: int = 200,
) -> bool | None:
    """
    Determine whether price is in an uptrend using a long-period EMA.

    Returns True if the most recent close is above the trend EMA (bullish),
    False if below (bearish), or None if there is insufficient data.

    Args:
        closes: List of close prices, oldest first.
        period: Trend EMA period (default 200).

    Returns:
        True  — price above trend EMA (uptrend, buy signals allowed)
        False — price below trend EMA (downtrend, buy signals suppressed)
        None  — insufficient data
    """
    if len(closes) < period:
        return None

    trend_ema = ema(closes, period)
    current_trend = trend_ema[-1]
    current_price = closes[-1]

    if current_trend is None:
        return None

    return current_price > current_trend


def volume_filter(
    volumes: list[float],
    period: int = 20,
    min_multiplier: float = 1.0,
) -> bool | None:
    """
    Determine whether current volume confirms the signal.

    Returns True if the most recent volume is above the average of the
    last `period` candles multiplied by `min_multiplier`.

    A multiplier of 1.0 means "above average". 1.5 means "50% above average"
    — a stronger confirmation filter.

    Args:
        volumes:        List of volume values, oldest first.
        period:         Lookback period for volume average (default 20).
        min_multiplier: Minimum volume ratio required (default 1.0).

    Returns:
        True  — volume confirms signal
        False — volume below threshold (weak signal, skip)
        None  — insufficient data
    """
    if len(volumes) < period + 1:
        return None

    recent_volumes = volumes[-(period + 1):-1]  # last `period` volumes, excluding current
    avg_volume = sum(recent_volumes) / len(recent_volumes)

    if avg_volume == 0:
        return None

    current_volume = volumes[-1]
    return current_volume >= avg_volume * min_multiplier


def bollinger_bands(
    prices: list[float],
    period: int = 20,
    std_dev: float = 2.0,
) -> dict[str, list[float | None]]:
    """
    Calculate Bollinger Bands for a price series.

    Bollinger Bands consist of:
      - Middle band: SMA(period)
      - Upper band:  SMA + (std_dev × rolling standard deviation)
      - Lower band:  SMA - (std_dev × rolling standard deviation)
      - %B:          (price - lower) / (upper - lower)
                     0.0 = at lower band, 1.0 = at upper band, <0 = below, >1 = above

    %B is the key metric for signal generation:
      %B < 0.0  — price below lower band (oversold)
      %B > 1.0  — price above upper band (overbought)
      %B = 0.5  — price at middle band (mean)

    Args:
        prices:  List of closing prices, oldest first.
        period:  Lookback period for SMA and std dev (default 20).
        std_dev: Number of standard deviations for band width (default 2.0).

    Returns:
        Dict with keys "upper", "middle", "lower", "pct_b" — each a list
        the same length as prices. First (period-1) values in each list
        are None (insufficient data).
    """
    n = len(prices)
    if n < period:
        nones = [None] * n
        return {"upper": nones, "middle": nones, "lower": nones, "pct_b": nones}

    upper:  list[float | None] = [None] * (period - 1)
    middle: list[float | None] = [None] * (period - 1)
    lower:  list[float | None] = [None] * (period - 1)
    pct_b:  list[float | None] = [None] * (period - 1)

    for i in range(period - 1, n):
        window = prices[i - period + 1:i + 1]
        mean = sum(window) / period

        # Population standard deviation over the window
        variance = sum((p - mean) ** 2 for p in window) / period
        std = variance ** 0.5

        band_width = std_dev * std
        ub = mean + band_width
        lb = mean - band_width

        upper.append(ub)
        middle.append(mean)
        lower.append(lb)

        # %B: position within the bands. Guard against zero-width bands
        # (flat price series). Return 0.5 (middle) in that case.
        if ub - lb > 0:
            pct_b.append((prices[i] - lb) / (ub - lb))
        else:
            pct_b.append(0.5)

    return {"upper": upper, "middle": middle, "lower": lower, "pct_b": pct_b}


def bb_confidence(pct_b: float) -> float:
    """
    Convert a %B value into a signal confidence score (0.5–1.0).

    Confidence is only meaningful at the extremes (outside the bands):
      %B < 0  — price below lower band (buy zone)
      %B > 1  — price above upper band (sell zone)
      0 ≤ %B ≤ 1 — price inside bands (neutral) → always returns 0.5

    For buy signals (%B < 0):
      %B = 0.0  (at lower band)          → confidence 0.5
      %B = -1.0 (one bandwidth below)    → confidence 1.0

    For sell signals (%B > 1):
      %B = 1.0  (at upper band)          → confidence 0.5
      %B = 2.0  (one bandwidth above)    → confidence 1.0

    Args:
        pct_b: Current %B value.

    Returns:
        Confidence float between 0.5 and 1.0.
    """
    if pct_b <= 0.0:
        # Buy signal: further below band = stronger signal
        distance = abs(pct_b)  # 0 at band, increases as price falls further
        return round(min(1.0, max(0.5, 0.5 + 0.5 * distance)), 4)
    elif pct_b >= 1.0:
        # Sell signal: further above band = stronger signal
        distance = pct_b - 1.0  # 0 at band, increases as price rises further
        return round(min(1.0, max(0.5, 0.5 + 0.5 * distance)), 4)
    else:
        # Inside the bands (0 < %B < 1) — neutral, no signal
        return 0.5
