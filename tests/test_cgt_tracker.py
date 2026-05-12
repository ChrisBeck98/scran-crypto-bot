"""
Tests for CGTTracker — UK Section 104 pool and disposal calculations.

Verifies:
  - Section 104 pool updates correctly on acquisition
  - Simple disposal calculates correct gain/loss
  - Average cost recalculates after multiple buys at different prices
  - CGT event written with correct matching_rule="section_104"
  - Disposal from empty pool is handled safely
  - Same-day matching stub is documented (not fully tested)
  - 30-day matching stub is documented (not fully tested)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.portfolio.cgt_tracker import CGTTracker, Section104Pool


NOW = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
TRADE_ID_1 = "trade-001"
TRADE_ID_2 = "trade-002"
TRADE_ID_3 = "trade-003"


@pytest.fixture
def tracker(db, clock):
    return CGTTracker(db, clock)


# --------------------------------------------------------------------------- #
# Section 104 pool — acquisition
# --------------------------------------------------------------------------- #

def test_pool_empty_on_init(tracker):
    """Pool for an unseen asset starts at zero."""
    pool = tracker.get_pool("BTC")
    assert pool.quantity == 0.0
    assert pool.total_cost_gbp == 0.0


def test_single_acquisition_updates_pool(tracker):
    """One buy → pool quantity and cost set correctly."""
    tracker.record_acquisition("BTC", 0.001, 75.50, TRADE_ID_1, NOW)
    pool = tracker.get_pool("BTC")

    assert pool.quantity == 0.001
    assert pool.total_cost_gbp == 75.50
    assert pool.average_cost_gbp == pytest.approx(75_500.0, rel=1e-4)


def test_two_acquisitions_at_same_price(tracker):
    """Two buys at same price → double quantity, double cost."""
    tracker.record_acquisition("BTC", 0.001, 75.50, TRADE_ID_1, NOW)
    tracker.record_acquisition("BTC", 0.001, 75.50, TRADE_ID_2, NOW)
    pool = tracker.get_pool("BTC")

    assert pool.quantity == pytest.approx(0.002, abs=1e-8)
    assert pool.total_cost_gbp == pytest.approx(151.00, abs=1e-4)


def test_average_cost_recalculates_after_different_prices(tracker):
    """
    Two buys at different prices → average cost is weighted correctly.

    Buy 1: 0.001 BTC @ £75,000 → cost = £75.00
    Buy 2: 0.001 BTC @ £80,000 → cost = £80.00
    Pool: 0.002 BTC, total cost £155.00, avg = £77,500/BTC
    """
    tracker.record_acquisition("BTC", 0.001, 75.00, TRADE_ID_1, NOW)
    tracker.record_acquisition("BTC", 0.001, 80.00, TRADE_ID_2, NOW)
    pool = tracker.get_pool("BTC")

    assert pool.quantity == pytest.approx(0.002, abs=1e-8)
    assert pool.total_cost_gbp == pytest.approx(155.00, abs=1e-4)
    assert pool.average_cost_gbp == pytest.approx(77_500.0, rel=1e-4)


def test_three_acquisitions_average_cost(tracker):
    """
    Three buys at different prices → weighted average.

    Buy 1: 0.001 BTC @ £70,000 → cost = £70.00
    Buy 2: 0.002 BTC @ £75,000 → cost = £150.00
    Buy 3: 0.001 BTC @ £80,000 → cost = £80.00
    Total: 0.004 BTC, £300.00, avg = £75,000/BTC
    """
    tracker.record_acquisition("BTC", 0.001, 70.00, TRADE_ID_1, NOW)
    tracker.record_acquisition("BTC", 0.002, 150.00, TRADE_ID_2, NOW)
    tracker.record_acquisition("BTC", 0.001, 80.00, TRADE_ID_3, NOW)
    pool = tracker.get_pool("BTC")

    assert pool.quantity == pytest.approx(0.004, abs=1e-8)
    assert pool.total_cost_gbp == pytest.approx(300.00, abs=1e-4)
    assert pool.average_cost_gbp == pytest.approx(75_000.0, rel=1e-4)


# --------------------------------------------------------------------------- #
# Section 104 pool — disposal
# --------------------------------------------------------------------------- #

def test_disposal_calculates_gain(tracker):
    """
    Buy 0.001 BTC @ £75,500 cost, sell @ £80,000 proceeds.
    Expected gain = £80.00 - £75.50 = £4.50
    """
    tracker.record_acquisition("BTC", 0.001, 75.50, TRADE_ID_1, NOW)
    event = tracker.record_disposal(
        "BTC", 0.001, 80.00, TRADE_ID_2, NOW + timedelta(days=10)
    )

    assert event.matching_rule == "section_104"
    assert event.allowable_cost_gbp == pytest.approx(75.50, abs=0.01)
    assert event.gain_loss_gbp == pytest.approx(4.50, abs=0.01)
    assert event.gain_loss_gbp > 0


def test_disposal_calculates_loss(tracker):
    """
    Buy 0.001 BTC @ £75,500 cost, sell @ £70,000 proceeds.
    Expected loss = £70.00 - £75.50 = -£5.50
    """
    tracker.record_acquisition("BTC", 0.001, 75.50, TRADE_ID_1, NOW)
    event = tracker.record_disposal(
        "BTC", 0.001, 70.00, TRADE_ID_2, NOW + timedelta(days=5)
    )

    assert event.gain_loss_gbp < 0
    assert event.matching_rule == "section_104"


def test_disposal_reduces_pool(tracker):
    """After disposal, pool quantity and cost should decrease proportionally."""
    tracker.record_acquisition("BTC", 0.002, 150.00, TRADE_ID_1, NOW)
    tracker.record_disposal("BTC", 0.001, 80.00, TRADE_ID_2, NOW + timedelta(days=5))

    pool = tracker.get_pool("BTC")
    assert pool.quantity == pytest.approx(0.001, abs=1e-8)
    assert pool.total_cost_gbp == pytest.approx(75.00, abs=0.01)


def test_partial_disposal_uses_proportionate_cost(tracker):
    """
    Pool: 0.004 BTC, cost £300 (avg £75,000/BTC).
    Dispose 0.001 BTC @ £80 proceeds.
    Allowable cost = 0.001/0.004 * £300 = £75.00
    Gain = £80.00 - £75.00 = £5.00
    """
    tracker.record_acquisition("BTC", 0.004, 300.00, TRADE_ID_1, NOW)
    event = tracker.record_disposal(
        "BTC", 0.001, 80.00, TRADE_ID_2, NOW + timedelta(days=5)
    )

    assert event.allowable_cost_gbp == pytest.approx(75.00, abs=0.01)
    assert event.gain_loss_gbp == pytest.approx(5.00, abs=0.01)


def test_disposal_event_stored_in_summary(tracker):
    """CGT summary includes the disposal event."""
    tracker.record_acquisition("BTC", 0.001, 75.50, TRADE_ID_1, NOW)
    tracker.record_disposal("BTC", 0.001, 80.00, TRADE_ID_2, NOW + timedelta(days=5))

    summary = tracker.get_cgt_summary()
    assert summary.disposal_count == 1
    assert summary.total_gains_gbp > 0
    assert summary.net_gain_gbp > 0


def test_multiple_disposals_tracked_in_summary(tracker):
    """Multiple disposals accumulate in the CGT summary."""
    tracker.record_acquisition("BTC", 0.005, 375.00, TRADE_ID_1, NOW)

    tracker.record_disposal("BTC", 0.001, 80.00, TRADE_ID_2, NOW + timedelta(days=5))
    tracker.record_disposal("BTC", 0.001, 70.00, TRADE_ID_3, NOW + timedelta(days=10))

    summary = tracker.get_cgt_summary()
    assert summary.disposal_count == 2


def test_separate_pools_per_asset(tracker):
    """BTC and ETH should have independent Section 104 pools."""
    tracker.record_acquisition("BTC", 0.001, 75.00, TRADE_ID_1, NOW)
    tracker.record_acquisition("ETH", 0.5, 1_400.00, TRADE_ID_2, NOW)

    btc_pool = tracker.get_pool("BTC")
    eth_pool = tracker.get_pool("ETH")

    assert btc_pool.quantity == 0.001
    assert eth_pool.quantity == 0.5
    assert btc_pool.total_cost_gbp == 75.00
    assert eth_pool.total_cost_gbp == 1_400.00


# --------------------------------------------------------------------------- #
# Matching rule stubs (documented, not fully tested in Phase 1)
# --------------------------------------------------------------------------- #

def test_same_day_matching_stub_detected(tracker):
    """
    Same-day acquisitions are detected by the stub.

    Full same-day matching (TCGA 1992 s.105) is implemented in Phase 2.
    In Phase 1 the disposal falls through to Section 104 but the stub
    logs the detection. This test confirms the stub doesn't crash.
    """
    # Buy and sell on same day
    tracker.record_acquisition("BTC", 0.001, 75.00, TRADE_ID_1, NOW)
    # Disposal on same day — stub detects it, falls through to s.104
    event = tracker.record_disposal("BTC", 0.001, 80.00, TRADE_ID_2, NOW)

    # In Phase 1, still uses section_104 (stub detected but didn't override)
    assert event.matching_rule == "section_104"
    assert event is not None


def test_thirty_day_matching_stub_always_false(tracker):
    """
    30-day matching (Bed & Breakfast rule, TCGA 1992 s.106A) cannot be
    evaluated at disposal time because the future acquisition hasn't happened.

    The stub returns False and full retroactive correction is Phase 2.
    This test documents the Phase 1 behaviour.
    """
    tracker.record_acquisition("BTC", 0.001, 75.00, TRADE_ID_1, NOW)
    event = tracker.record_disposal(
        "BTC", 0.001, 80.00, TRADE_ID_2, NOW + timedelta(days=1)
    )
    # Phase 1: always section_104 because 30-day look-ahead is not implemented
    assert event.matching_rule == "section_104"
