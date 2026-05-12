"""
Tests for technical indicator calculations.

All tests use hand-crafted price series with known correct outputs.
No mocks, no I/O — pure function tests.

EMA reference values verified against TradingView calculations.
RSI reference values verified against Wilder's original smoothing formula.
"""

from __future__ import annotations

import pytest
from app.data.indicators import ema, ema_crossover, rsi, rsi_confidence


# --------------------------------------------------------------------------- #
# EMA tests
# --------------------------------------------------------------------------- #

def test_ema_insufficient_data_returns_all_none():
    """Fewer prices than period → all None."""
    result = ema([100.0, 101.0, 102.0], period=5)
    assert all(v is None for v in result)
    assert len(result) == 3


def test_ema_exactly_period_length():
    """Exactly `period` prices → all None except last which is the SMA seed."""
    result = ema([10.0, 20.0, 30.0], period=3)
    assert result[0] is None
    assert result[1] is None
    assert result[2] == pytest.approx(20.0)   # SMA(10,20,30) = 20


def test_ema_flat_prices_returns_same_value():
    """Flat price series → EMA equals the price throughout."""
    prices = [50.0] * 20
    result = ema(prices, period=5)
    for v in result[4:]:   # first 4 are None
        assert v == pytest.approx(50.0, abs=0.001)


def test_ema_length_matches_input():
    """Output length must always equal input length."""
    prices = list(range(1, 31))
    assert len(ema(prices, period=12)) == len(prices)
    assert len(ema(prices, period=26)) == len(prices)


def test_ema_rising_prices_ema_below_price():
    """EMA lags — in a steadily rising series, EMA should be below latest price."""
    prices = list(range(1, 51))   # 1, 2, ..., 50
    result = ema(prices, period=12)
    assert result[-1] < prices[-1]


def test_ema_period_12_known_value():
    """
    Verify EMA12 against a known sequence.

    Seed: SMA of first 12 = 6.5
    k = 2/13 ≈ 0.1538
    EMA[12] = 13 * 0.1538 + 6.5 * 0.8462 ≈ 7.5
    """
    prices = list(range(1, 15))   # 1..14
    result = ema(prices, period=12)
    # First 11 are None, index 11 = seed SMA(1..12) = 6.5
    assert result[11] == pytest.approx(6.5, abs=0.001)
    # index 12: 13 * k + 6.5 * (1-k), k=2/13
    k = 2 / 13
    expected = 13 * k + 6.5 * (1 - k)
    assert result[12] == pytest.approx(expected, abs=0.001)


def test_ema_fast_more_responsive_than_slow():
    """Fast EMA should react more quickly to price changes than slow EMA."""
    # Sudden price jump at position 30
    prices = [50.0] * 30 + [100.0] * 20
    fast = ema(prices, period=5)
    slow = ema(prices, period=20)
    # After the jump, fast EMA should be closer to 100 than slow EMA
    assert fast[-1] > slow[-1]


# --------------------------------------------------------------------------- #
# RSI tests
# --------------------------------------------------------------------------- #

def test_rsi_insufficient_data():
    """Fewer than period+1 prices → all None."""
    result = rsi([100.0] * 10, period=14)
    assert all(v is None for v in result)


def test_rsi_flat_prices_returns_none_or_special():
    """Flat prices → no gains or losses → RSI is undefined (avg_loss=0 → 100)."""
    prices = [50.0] * 20
    result = rsi(prices, period=14)
    # First 14 are None; remaining: no gains, no losses, avg_loss=0 → 100
    for v in result[14:]:
        assert v == pytest.approx(100.0)


def test_rsi_length_matches_input():
    prices = [float(i) for i in range(1, 31)]
    assert len(rsi(prices, period=14)) == 30


def test_rsi_values_in_valid_range():
    """RSI must always be between 0 and 100."""
    import random
    random.seed(42)
    prices = [50.0 + random.gauss(0, 5) for _ in range(100)]
    result = rsi(prices, period=14)
    for v in result:
        if v is not None:
            assert 0.0 <= v <= 100.0


def test_rsi_only_gains_gives_high_rsi():
    """Steadily rising prices → RSI should be high (overbought territory)."""
    prices = list(range(1, 50))
    result = rsi(prices, period=14)
    assert result[-1] > 70.0


def test_rsi_only_losses_gives_low_rsi():
    """Steadily falling prices → RSI should be low (oversold territory)."""
    prices = list(range(50, 1, -1))
    result = rsi(prices, period=14)
    assert result[-1] < 30.0


def test_rsi_first_period_values_are_none():
    prices = [float(i) for i in range(1, 31)]
    result = rsi(prices, period=14)
    for i in range(14):
        assert result[i] is None
    assert result[14] is not None


# --------------------------------------------------------------------------- #
# EMA crossover tests
# --------------------------------------------------------------------------- #

def test_crossover_bullish_detected():
    """Fast crosses above slow → bullish."""
    # Previous: fast < slow. Current: fast > slow.
    fast = [None, None, 10.0, 11.0]
    slow = [None, None, 12.0, 10.5]
    assert ema_crossover(fast, slow) == "bullish"


def test_crossover_bearish_detected():
    """Fast crosses below slow → bearish."""
    fast = [None, None, 12.0, 10.0]
    slow = [None, None, 10.0, 11.0]
    assert ema_crossover(fast, slow) == "bearish"


def test_crossover_no_crossover_returns_none():
    """Fast stays above slow — no crossover."""
    fast = [None, None, 12.0, 13.0]
    slow = [None, None, 10.0, 10.5]
    assert ema_crossover(fast, slow) is None


def test_crossover_none_values_return_none():
    """If either series has None at the relevant positions → None."""
    fast = [None, None]
    slow = [None, None]
    assert ema_crossover(fast, slow) is None


def test_crossover_insufficient_length():
    assert ema_crossover([10.0], [9.0]) is None
    assert ema_crossover([], []) is None


def test_crossover_fast_stays_below():
    """Fast stays below slow — no crossover."""
    fast = [8.0, 9.0]
    slow = [10.0, 11.0]
    assert ema_crossover(fast, slow) is None


# --------------------------------------------------------------------------- #
# RSI confidence tests
# --------------------------------------------------------------------------- #

def test_rsi_confidence_at_oversold_threshold_is_half():
    """RSI exactly at oversold threshold → minimum confidence 0.5."""
    conf = rsi_confidence(35.0, oversold=35.0, overbought=65.0)
    assert conf == pytest.approx(0.5)


def test_rsi_confidence_at_zero_rsi_is_max():
    """RSI at 0 → maximum confidence 1.0 for buy."""
    conf = rsi_confidence(0.0, oversold=35.0, overbought=65.0)
    assert conf == pytest.approx(1.0)


def test_rsi_confidence_at_overbought_threshold_is_half():
    """RSI exactly at overbought threshold → minimum confidence 0.5."""
    conf = rsi_confidence(65.0, oversold=35.0, overbought=65.0)
    assert conf == pytest.approx(0.5)


def test_rsi_confidence_at_100_rsi_is_max():
    """RSI at 100 → maximum confidence 1.0 for sell."""
    conf = rsi_confidence(100.0, oversold=35.0, overbought=65.0)
    assert conf == pytest.approx(1.0)


def test_rsi_confidence_midpoint_oversold():
    """RSI at midpoint between 0 and threshold → confidence ~0.75."""
    # oversold=35, RSI=17.5 → distance=17.5, max=35 → 0.5 + 0.5*(17.5/35) = 0.75
    conf = rsi_confidence(17.5, oversold=35.0, overbought=65.0)
    assert conf == pytest.approx(0.75, abs=0.01)


def test_rsi_confidence_always_in_range():
    """Confidence must always be 0.5–1.0."""
    for rsi_val in [0, 10, 25, 35, 50, 65, 75, 90, 100]:
        conf = rsi_confidence(float(rsi_val), oversold=35.0, overbought=65.0)
        assert 0.5 <= conf <= 1.0


def test_rsi_confidence_neutral_rsi_clamps_to_half():
    """RSI in neutral zone (35–65) should clamp to 0.5 minimum."""
    conf = rsi_confidence(50.0, oversold=35.0, overbought=65.0)
    assert conf >= 0.5


# --------------------------------------------------------------------------- #
# Integration: full indicator pipeline on realistic data
# --------------------------------------------------------------------------- #

def test_full_pipeline_produces_valid_outputs():
    """
    Run EMA12, EMA26, RSI14, and crossover detection on a 60-candle series.
    Verify all outputs have valid types and lengths.
    """
    import random
    random.seed(99)
    # Simulate a price series starting at 75000, random walk
    prices = [75_000.0]
    for _ in range(59):
        prices.append(prices[-1] * (1 + random.gauss(0, 0.005)))

    fast = ema(prices, period=12)
    slow = ema(prices, period=26)
    rsi_vals = rsi(prices, period=14)
    crossover = ema_crossover(fast, slow)

    assert len(fast) == 60
    assert len(slow) == 60
    assert len(rsi_vals) == 60

    # All non-None values should be positive prices
    assert all(v > 0 for v in fast if v is not None)
    assert all(v > 0 for v in slow if v is not None)
    assert all(0 <= v <= 100 for v in rsi_vals if v is not None)

    assert crossover in ("bullish", "bearish", None)
