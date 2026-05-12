"""
Claude AI review layer — Phase 9 stub.

Called after all deterministic risk checks pass. Falls back to approve
if Claude fails, times out, or returns malformed JSON.
"""

from __future__ import annotations

import logging

from app.core.models import AIReviewResult, TradeSignal

log = logging.getLogger(__name__)


class AIReviewer:
    """
    Optional Claude AI review layer for trade signals.

    Only called when AI_REVIEW_ENABLED=true and the trade size exceeds
    ai_review_min_size_gbp. Falls back to approve on any failure —
    the AI is a filter, not a gatekeeper.

    Implemented in Phase 9.
    """

    async def review(self, signal: TradeSignal, context: dict) -> AIReviewResult:
        """
        Ask Claude to review the trade signal and context.

        Context includes: portfolio state, recent trades, market conditions.

        Returns AIReviewResult(approved=True) as a safe default if AI is
        unavailable. Phase 9.
        """
        raise NotImplementedError("AIReviewer not implemented until Phase 9")
