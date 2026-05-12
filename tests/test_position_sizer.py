"""
Tests for PositionSizer.

Verifies:
  - Size scales linearly with confidence
  - Size is capped at max_trade_gbp regardless of confidence
  - Size is floored at min_trade_gbp for low confidence
  - Size is floored at min_trade_gbp when available balance is small
"""

from __future__ import annotations

import pytest

from app.risk.position_sizer import PositionSizer

# Standard test parameters matching the default config
AVAILABLE = 350.0      # core bucket available
MAX_PCT = 0.08         # core_max_trade_pct
MIN_GBP = 10.0         # core_min_trade_gbp
MAX_GBP = 50.0         # core_max_trade_gbp


@pytest.fixture
def sizer():
    return PositionSizer()


# --------------------------------------------------------------------------- #
# Confidence scaling
# --------------------------------------------------------------------------- #

def test_full_confidence_uses_max_pct(sizer):
    """Confidence=1.0 → raw = available * max_pct → within min/max."""
    size = sizer.calculate_size_gbp(AVAILABLE, 1.0, MAX_PCT, MIN_GBP, MAX_GBP)
    expected_raw = AVAILABLE * MAX_PCT  # £28.00
    assert size == round(expected_raw, 2)


def test_half_confidence_halves_raw_size(sizer):
    """Confidence=0.5 → half the size of confidence=1.0."""
    size_full = sizer.calculate_size_gbp(AVAILABLE, 1.0, MAX_PCT, MIN_GBP, MAX_GBP)
    size_half = sizer.calculate_size_gbp(AVAILABLE, 0.5, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size_half == round(size_full * 0.5, 2)


def test_three_quarter_confidence(sizer):
    """Confidence=0.75 → £21.00 with standard parameters."""
    size = sizer.calculate_size_gbp(AVAILABLE, 0.75, MAX_PCT, MIN_GBP, MAX_GBP)
    expected = round(AVAILABLE * MAX_PCT * 0.75, 2)   # £21.00
    assert size == expected


def test_size_is_proportional_to_confidence(sizer):
    """Size should scale linearly: double confidence → double size (within clamps).
    
    Uses confidence=0.50 (→£14) and confidence=1.00 (→£28) — both above the
    £10 floor and below the £50 cap, so pure linear scaling applies.
    confidence=0.25 would give £7 raw which gets floored to £10, breaking linearity.
    """
    size_50 = sizer.calculate_size_gbp(AVAILABLE, 0.50, MAX_PCT, MIN_GBP, MAX_GBP)
    size_100 = sizer.calculate_size_gbp(AVAILABLE, 1.00, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size_100 == pytest.approx(size_50 * 2, abs=0.01)


# --------------------------------------------------------------------------- #
# Cap at max_trade_gbp
# --------------------------------------------------------------------------- #

def test_size_capped_at_max_trade_gbp(sizer):
    """Large available balance + high confidence → capped at max_trade_gbp."""
    # available=£10,000, max_pct=0.08, confidence=1.0 → raw=£800 → cap at £50
    size = sizer.calculate_size_gbp(10_000.0, 1.0, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size == MAX_GBP


def test_size_not_capped_below_max(sizer):
    """Size below the cap is returned as-is."""
    size = sizer.calculate_size_gbp(AVAILABLE, 0.75, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size < MAX_GBP


# --------------------------------------------------------------------------- #
# Floor at min_trade_gbp
# --------------------------------------------------------------------------- #

def test_size_floored_at_min_for_very_low_confidence(sizer):
    """Confidence so low that raw < min → return min_trade_gbp."""
    # raw = 350 * 0.08 * 0.01 = £0.28 → floor at £10
    size = sizer.calculate_size_gbp(AVAILABLE, 0.01, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size == MIN_GBP


def test_size_floored_when_available_balance_is_small(sizer):
    """Very small available balance → floor at min_trade_gbp."""
    # raw = 50 * 0.08 * 0.5 = £2.00 → floor at £10
    size = sizer.calculate_size_gbp(50.0, 0.5, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size == MIN_GBP


def test_size_floored_even_at_full_confidence_with_tiny_balance(sizer):
    """If available is so small that max_pct * available < min, return min."""
    # raw = 10 * 0.08 * 1.0 = £0.80 → floor at £10
    size = sizer.calculate_size_gbp(10.0, 1.0, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size == MIN_GBP


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #

def test_result_is_rounded_to_2dp(sizer):
    """Result should always be rounded to 2 decimal places."""
    size = sizer.calculate_size_gbp(333.33, 0.77, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size == round(size, 2)
    assert isinstance(size, float)


def test_zero_confidence_returns_min(sizer):
    """Confidence=0.0 → raw=0 → floor at min."""
    size = sizer.calculate_size_gbp(AVAILABLE, 0.0, MAX_PCT, MIN_GBP, MAX_GBP)
    assert size == MIN_GBP
