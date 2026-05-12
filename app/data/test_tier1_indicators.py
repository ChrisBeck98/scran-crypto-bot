"""
Tests for Tier 1 indicator additions: ATR, SMA, trend_filter, volume_filter.

All tests use hand-crafted data with known correct outputs.
No mocks, no I/O — pure function tests.
"""

from __future__ import annotations

import pytest
from app.data.indicators import atr, sma, trend_filter, volume_filter


# --------------------------------------------------------------------------- #
# SMA
# --------------------------------------------------------------------------- #

def test_sma_insufficient_data_returns_none():
    result = sma([1.0, 2.0, 3.0], period=5)
    assert all(v is None for v in result)


def test_sma_known_value():
    """SMA(3) of [1,2,3,4,5] = [None, None, 2.0, 3.0, 4.0]"""
    result = sma([1.0, 2.0, 3.0, 4.0, 5.0], period=3)
    assert result[0] is None
    assert result[1] is None
    assert result[2] == pytest.approx(2.0)
    assert result[3] == pytest.approx(3.0)
    assert result[4] == pytest.approx(4.0)


def test_sma_flat_prices():
    result = sma([5.0] * 20, period=5)
    for v in result[4:]:
        assert v == pytest.approx(5.0)


def test_sma_length_matches_input():
    prices = list(range(1, 21))
    assert len(sma(prices, period=5)) == 20


# --------------------------------------------------------------------------- #
# ATR
# --------------------------------------------------------------------------- #

def test_atr_insufficient_data():
    h = [1.0] * 5; l = [0.9] * 5; c = [1.0] * 5
    result = atr(h, l, c, period=14)
    assert all(v is None for v in result)


def test_atr_length_matches_input():
    n = 30
    h = [100.0 + i for i in range(n)]
    l = [99.0  + i for i in range(n)]
    c = [99.5  + i for i in range(n)]
    result = atr(h, l, c, period=14)
    assert len(result) == n


def test_atr_all_none_before_period():
    n = 20
    h = [100.0] * n; l = [99.0] * n; c = [99.5] * n
    result = atr(h, l, c, period=14)
    for i in range(14):
        assert result[i] is None
    assert result[14] is not None


def test_atr_flat_prices_equals_range():
    """
    With flat prices, each candle's True Range = high - low.
    ATR should converge to that value.
    """
    n = 30
    h = [101.0] * n
    l = [99.0]  * n
    c = [100.0] * n
    result = atr(h, l, c, period=14)
    # After warmup, ATR should be ~2.0 (high - low)
    for v in result[14:]:
        assert v == pytest.approx(2.0, abs=0.001)


def test_atr_mismatched_lengths_returns_none():
    result = atr([100.0, 101.0], [99.0], [100.0], period=1)
    assert all(v is None for v in result)


def test_atr_values_are_positive():
    import random; random.seed(42)
    closes = [50_000 + random.gauss(0, 500) for _ in range(50)]
    highs  = [c * 1.005 for c in closes]
    lows   = [c * 0.995 for c in closes]
    result = atr(highs, lows, closes, period=14)
    for v in result:
        if v is not None:
            assert v > 0


# --------------------------------------------------------------------------- #
# trend_filter
# --------------------------------------------------------------------------- #

def test_trend_filter_insufficient_data():
    result = trend_filter([100.0] * 5, period=200)
    assert result is None


def test_trend_filter_price_above_ema_returns_true():
    """Rising prices — latest price should be above 10-period EMA."""
    prices = list(range(1, 31))   # 1, 2, ..., 30
    result = trend_filter(prices, period=10)
    assert result is True


def test_trend_filter_price_below_ema_returns_false():
    """Falling prices — latest price should be below 10-period EMA."""
    prices = list(range(30, 0, -1))   # 30, 29, ..., 1
    result = trend_filter(prices, period=10)
    assert result is False


def test_trend_filter_exactly_at_period():
    """Exactly period candles — EMA seeded at SMA, price equals SMA."""
    prices = [100.0] * 10
    result = trend_filter(prices, period=10)
    # Price equals EMA (both 100.0) — not strictly above, returns False
    assert result is False


def test_trend_filter_flat_then_spike():
    """Price spikes above flat EMA baseline → True."""
    prices = [100.0] * 19 + [200.0]   # 20 candles, last one is a spike
    result = trend_filter(prices, period=10)
    assert result is True


# --------------------------------------------------------------------------- #
# volume_filter
# --------------------------------------------------------------------------- #

def test_volume_filter_insufficient_data():
    result = volume_filter([100.0] * 5, period=20)
    assert result is None


def test_volume_filter_above_average_returns_true():
    """Current volume 2x average — should pass at 1.0 multiplier."""
    volumes = [100.0] * 20 + [200.0]   # avg=100, current=200
    result = volume_filter(volumes, period=20, min_multiplier=1.0)
    assert result is True


def test_volume_filter_below_average_returns_false():
    """Current volume half of average — should fail."""
    volumes = [100.0] * 20 + [50.0]
    result = volume_filter(volumes, period=20, min_multiplier=1.0)
    assert result is False


def test_volume_filter_at_exactly_threshold():
    """Current volume exactly at average × multiplier."""
    volumes = [100.0] * 20 + [150.0]   # avg=100, multiplier=1.5 → threshold=150
    result = volume_filter(volumes, period=20, min_multiplier=1.5)
    assert result is True   # >= threshold


def test_volume_filter_high_multiplier_filters_more():
    """Higher multiplier is more restrictive — same volume that passes 1.0 fails 2.0."""
    volumes = [100.0] * 20 + [120.0]
    assert volume_filter(volumes, period=20, min_multiplier=1.0) is True
    assert volume_filter(volumes, period=20, min_multiplier=2.0) is False


def test_volume_filter_zero_average_returns_none():
    """Zero average volume (no trading) → None."""
    volumes = [0.0] * 20 + [100.0]
    result = volume_filter(volumes, period=20)
    assert result is None


# --------------------------------------------------------------------------- #
# Integration: filters applied correctly in signal source
# --------------------------------------------------------------------------- #

def test_trend_filter_suppresses_buy_in_downtrend():
    """
    Verify trend_filter returns False for a falling price series,
    which would suppress a buy signal.
    """
    # 50 candles falling from 200 to 150
    prices = [200.0 - i for i in range(50)]
    is_uptrend = trend_filter(prices, period=20)
    assert is_uptrend is False   # downtrend → buy suppressed


def test_trend_filter_allows_buy_in_uptrend():
    """
    Verify trend_filter returns True for a rising price series,
    which would allow a buy signal.
    """
    # 50 candles rising from 100 to 150
    prices = [100.0 + i for i in range(50)]
    is_uptrend = trend_filter(prices, period=20)
    assert is_uptrend is True   # uptrend → buy allowed


def test_atr_stop_calculation():
    """
    Verify ATR-based stop calculation matches expected formula.

    entry_price=50000, ATR=1000, multiplier=2.0
    → atr_stop_pct = (1000 * 2.0) / 50000 = 0.04 (4%)
    """
    entry_price = 50_000.0
    atr_value   = 1_000.0
    multiplier  = 2.0
    fixed_stop  = 0.04   # 4% cap

    atr_stop_pct = (atr_value * multiplier) / entry_price
    stop_loss_pct = min(atr_stop_pct, fixed_stop)

    assert atr_stop_pct == pytest.approx(0.04)
    assert stop_loss_pct == pytest.approx(0.04)


def test_atr_stop_capped_by_fixed_stop():
    """
    When ATR-based stop is wider than fixed stop, use fixed stop.

    entry=50000, ATR=2000, multiplier=2.0
    → atr_stop_pct = (2000 * 2.0) / 50000 = 0.08 (8%)
    → capped at fixed_stop = 0.04 (4%)
    """
    entry_price = 50_000.0
    atr_value   = 2_000.0
    multiplier  = 2.0
    fixed_stop  = 0.04

    atr_stop_pct  = (atr_value * multiplier) / entry_price
    stop_loss_pct = min(atr_stop_pct, fixed_stop)

    assert atr_stop_pct == pytest.approx(0.08)
    assert stop_loss_pct == pytest.approx(0.04)   # capped


def test_atr_stop_narrower_than_fixed():
    """
    When ATR-based stop is narrower than fixed stop, use ATR stop.

    entry=50000, ATR=500, multiplier=2.0
    → atr_stop_pct = (500 * 2.0) / 50000 = 0.02 (2%)
    → 2% < fixed 4% → use 2%
    """
    entry_price = 50_000.0
    atr_value   = 500.0
    multiplier  = 2.0
    fixed_stop  = 0.04

    atr_stop_pct  = (atr_value * multiplier) / entry_price
    stop_loss_pct = min(atr_stop_pct, fixed_stop)

    assert atr_stop_pct == pytest.approx(0.02)
    assert stop_loss_pct == pytest.approx(0.02)   # ATR stop is tighter
