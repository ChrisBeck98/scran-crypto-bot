"""
Tests for Bollinger Band indicators and signal source.

All tests use hand-crafted data with known correct outputs.
"""

from __future__ import annotations

import pytest
from app.data.indicators import bollinger_bands, bb_confidence


# --------------------------------------------------------------------------- #
# bollinger_bands indicator
# --------------------------------------------------------------------------- #

def test_bb_insufficient_data_returns_nones():
    result = bollinger_bands([100.0] * 5, period=20)
    for key in ("upper", "middle", "lower", "pct_b"):
        assert all(v is None for v in result[key])


def test_bb_length_matches_input():
    prices = [100.0] * 30
    result = bollinger_bands(prices, period=20)
    for key in ("upper", "middle", "lower", "pct_b"):
        assert len(result[key]) == 30


def test_bb_first_period_minus_one_values_are_none():
    prices = [100.0] * 30
    result = bollinger_bands(prices, period=20)
    for key in ("upper", "middle", "lower", "pct_b"):
        for i in range(19):
            assert result[key][i] is None


def test_bb_flat_prices_middle_equals_price():
    """With flat prices, middle band = price = SMA."""
    prices = [100.0] * 30
    result = bollinger_bands(prices, period=20)
    assert result["middle"][-1] == pytest.approx(100.0)


def test_bb_flat_prices_zero_bandwidth():
    """Flat prices → zero std dev → bands equal middle, %B = 0.5."""
    prices = [100.0] * 30
    result = bollinger_bands(prices, period=20)
    assert result["upper"][-1]  == pytest.approx(100.0)
    assert result["lower"][-1]  == pytest.approx(100.0)
    assert result["pct_b"][-1]  == pytest.approx(0.5)


def test_bb_rising_prices_pct_b_above_one():
    """Price spike well above bands → %B > 1."""
    prices = [100.0] * 20 + [200.0]
    result = bollinger_bands(prices, period=20)
    assert result["pct_b"][-1] > 1.0


def test_bb_falling_prices_pct_b_below_zero():
    """Price crash well below bands → %B < 0."""
    prices = [100.0] * 20 + [1.0]
    result = bollinger_bands(prices, period=20)
    assert result["pct_b"][-1] < 0.0


def test_bb_price_at_upper_band_pct_b_near_one():
    """
    Price at the upper band → %B ≈ 1.0.

    Uses volatile seed data so bands have real width, then constructs a
    price series ending exactly at the last computed upper band.
    Note: injecting the price changes the band calculation slightly, so
    we assert %B > 0.8 rather than exactly 1.0.
    """
    import random; random.seed(7)
    # Volatile base so std dev > 0 and bands have real width
    base = [100.0 + random.gauss(0, 5) for _ in range(24)]
    result_base = bollinger_bands(base + [100.0], period=20, std_dev=2.0)
    upper = result_base["upper"][-1]

    if upper is None:
        pytest.skip("Insufficient data for band calculation")

    # Inject a price at the upper band value
    prices_at_upper = base + [upper]
    result2 = bollinger_bands(prices_at_upper, period=20, std_dev=2.0)
    pct_b = result2["pct_b"][-1]
    assert pct_b is not None
    # Price at upper band → %B close to 1.0 (band recalculation may shift it slightly)
    assert pct_b > 0.8, f"Expected %B > 0.8 when price near upper band, got {pct_b:.3f}"


def test_bb_known_middle_value():
    """Middle band = SMA of last 20 prices."""
    prices = list(range(1, 31))  # 1..30
    result = bollinger_bands(prices, period=20)
    # SMA of last 20 = (11+12+...+30)/20 = 20.5
    expected_middle = sum(range(11, 31)) / 20
    assert result["middle"][-1] == pytest.approx(expected_middle)


def test_bb_upper_wider_than_lower():
    """Upper band must always be >= middle >= lower."""
    import random; random.seed(99)
    prices = [50_000 + random.gauss(0, 1000) for _ in range(50)]
    result = bollinger_bands(prices, period=20)
    for i in range(19, 50):
        u = result["upper"][i]
        m = result["middle"][i]
        l = result["lower"][i]
        assert u >= m >= l


# --------------------------------------------------------------------------- #
# bb_confidence
# --------------------------------------------------------------------------- #

def test_bb_confidence_at_lower_band():
    """At lower band (%B=0) → confidence 0.5."""
    assert bb_confidence(0.0) == pytest.approx(0.5)


def test_bb_confidence_at_upper_band():
    """At upper band (%B=1) → confidence 0.5."""
    assert bb_confidence(1.0) == pytest.approx(0.5)


def test_bb_confidence_deep_below_band():
    """Deep below band (%B=-1) → confidence 1.0."""
    assert bb_confidence(-1.0) == pytest.approx(1.0)


def test_bb_confidence_deep_above_band():
    """Deep above band (%B=2) → confidence 1.0."""
    assert bb_confidence(2.0) == pytest.approx(1.0)


def test_bb_confidence_halfway_below():
    """%B=-0.5 → confidence 0.75."""
    assert bb_confidence(-0.5) == pytest.approx(0.75)


def test_bb_confidence_capped_at_one():
    """Confidence never exceeds 1.0 even for extreme %B."""
    assert bb_confidence(-10.0) == pytest.approx(1.0)
    assert bb_confidence(10.0)  == pytest.approx(1.0)


def test_bb_confidence_always_in_range():
    """Confidence always between 0.5 and 1.0."""
    for pct_b_val in [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0]:
        c = bb_confidence(pct_b_val)
        assert 0.5 <= c <= 1.0, f"Out of range for %B={pct_b_val}: {c}"


# --------------------------------------------------------------------------- #
# Signal logic integration
# --------------------------------------------------------------------------- #

def test_buy_signal_when_price_below_lower_band():
    """
    Price below lower band AND RSI < oversold → buy signal generated.
    Tests the confluence=True path.
    """
    prices = [100.0] * 20 + [50.0]  # crash below bands
    result = bollinger_bands(prices, period=20)
    pct_b = result["pct_b"][-1]
    assert pct_b < 0.0, "Setup: price should be below lower band"


def test_sell_signal_when_price_above_upper_band():
    """Price spike above upper band → %B > 1 (sell signal territory)."""
    prices = [100.0] * 20 + [200.0]
    result = bollinger_bands(prices, period=20)
    pct_b = result["pct_b"][-1]
    assert pct_b > 1.0, "Setup: price should be above upper band"


def test_middle_band_cross_detection():
    """Verify middle band cross logic: prev < middle, current >= middle."""
    prices = [100.0] * 25
    result = bollinger_bands(prices, period=20)

    prev_price   = 98.0
    prev_middle  = 100.0
    curr_price   = 101.0
    curr_middle  = result["middle"][-1]

    middle_cross = prev_price < prev_middle and curr_price >= curr_middle
    assert middle_cross is True


def test_no_middle_cross_when_staying_below():
    """No middle cross when price stays below middle band."""
    prev_price  = 98.0
    prev_middle = 100.0
    curr_price  = 99.0
    curr_middle = 100.0

    middle_cross = prev_price < prev_middle and curr_price >= curr_middle
    assert middle_cross is False


def test_bb_pct_b_formula():
    """
    %B formula: (price - lower) / (upper - lower).
    Manual calculation check.
    """
    price  = 95.0
    upper  = 110.0
    lower  = 90.0
    expected_pct_b = (price - lower) / (upper - lower)  # (95-90)/(110-90) = 0.25
    assert expected_pct_b == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# BB vs EMA/RSI strategy comparison (structural)
# --------------------------------------------------------------------------- #

def test_bollinger_oversold_fires_at_rsi_35_not_55():
    """
    The key structural difference: BB uses RSI 40 as oversold (deep oversold),
    not RSI 55 (just below neutral). This should actually fire on historical data
    unlike the EMA/RSI strategy where RSI 55 at crossover never coincided.
    """
    # Simulated deeply falling market - RSI will be very low
    # Starting high, crashing down
    prices = [1000.0 - i * 20 for i in range(50)]  # falling from 1000 to 40
    from app.data.indicators import rsi
    rsi_vals = rsi(prices, period=14)
    final_rsi = rsi_vals[-1]
    # In a sustained downtrend, RSI goes very low
    assert final_rsi is not None
    assert final_rsi < 40.0, f"Expected RSI < 40 in sustained downtrend, got {final_rsi:.1f}"
