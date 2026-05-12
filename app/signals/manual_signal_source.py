"""
Manual signal source — reads trading signals from a JSON file.

On each get_signals() call:
  1. Read data/signals/manual_signals.json
  2. Parse and return unprocessed signals
  3. Move processed signals to a "processed" array in the file so they
     don't fire again next loop

File format:
  {
    "pending": [
      {"symbol": "BTC/GBP", "side": "buy", "confidence": 0.75, "reason": "Test"}
    ],
    "processed": []
  }

Legacy flat array format (just a list of signals) is also accepted and
automatically migrated to the above structure.
"""

from __future__ import annotations

import json
import logging
from datetime import timezone
from pathlib import Path
from typing import Any

from app.config import BotConfig
from app.core.clock import Clock
from app.core.models import TradeSignal
from app.signals.base_signal_source import BaseSignalSource
from app.signals.signal_models import RawManualSignal

log = logging.getLogger(__name__)

_ALLOWED_ASSETS = {"BTC/GBP": "BTC", "ETH/GBP": "ETH", "SOL/GBP": "SOL"}


class ManualSignalSource(BaseSignalSource):
    """
    Signal source that reads from a local JSON file.

    Designed for Phase 0/1 testing and manual override. In production the
    signal_source config would be set to "technical" or "onchain".

    Signals are consumed on read — they move from the "pending" list to the
    "processed" list so they don't fire again. The file is safe to edit
    between loops; new entries in "pending" will be picked up next iteration.
    """

    def __init__(self, config: BotConfig, clock: Clock) -> None:
        """
        Initialise the manual signal source.

        Args:
            config: Bot configuration (signals file path).
            clock: Clock instance for signal timestamps.
        """
        self._path = Path(config.manual_signals_file)
        self._clock = clock

    async def get_signals(self) -> list[TradeSignal]:
        """
        Read and return all pending signals from the JSON file.

        Consumed signals are moved to the "processed" list immediately.
        Returns an empty list if the file is missing, empty, or malformed.
        """
        if not self._path.exists():
            log.debug(f"Manual signals file not found: {self._path}")
            return []

        try:
            with open(self._path, encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as e:
            log.error(f"Manual signals file is malformed JSON ({self._path}): {e}")
            return []
        except OSError as e:
            log.error(f"Could not read manual signals file ({self._path}): {e}")
            return []

        # Normalise: accept both flat list and {"pending": [...]} formats
        if isinstance(raw, list):
            pending = raw
            processed = []
        elif isinstance(raw, dict):
            pending = raw.get("pending", [])
            processed = raw.get("processed", [])
        else:
            log.warning(f"Unexpected format in manual signals file: {type(raw)}")
            return []

        if not pending:
            return []

        signals: list[TradeSignal] = []
        now = self._clock.now()

        for raw_signal in pending:
            try:
                parsed = RawManualSignal.model_validate(raw_signal)
                signal = self._to_trade_signal(parsed, now)
                signals.append(signal)
                log.info(
                    f"Manual signal: {signal.symbol} {signal.side.upper()} "
                    f"confidence={signal.confidence:.2f} reason='{signal.reason}'"
                )
            except Exception as e:
                log.warning(f"Skipping invalid manual signal {raw_signal}: {e}")

        # Mark all pending signals as processed
        if signals:
            processed.extend(
                {**s, "_processed_at": now.isoformat()} if isinstance(s, dict) else s
                for s in pending
            )
            self._write_file(pending=[], processed=processed)

        return signals

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    def _to_trade_signal(self, raw: RawManualSignal, now) -> TradeSignal:
        """Convert a RawManualSignal to a full TradeSignal."""
        asset = _ALLOWED_ASSETS.get(raw.symbol, raw.symbol.split("/")[0])
        return TradeSignal(
            source="manual",
            symbol=raw.symbol,
            asset=asset,
            side=raw.side,  # type: ignore[arg-type]
            confidence=raw.confidence,
            timestamp=now,
            reason=raw.reason,
            observed_price=raw.observed_price,
        )

    def _write_file(self, pending: list[Any], processed: list[Any]) -> None:
        """Write updated pending/processed lists back to the JSON file."""
        tmp_path = self._path.with_suffix(".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"pending": pending, "processed": processed}, f, indent=2)
            tmp_path.replace(self._path)
        except OSError as e:
            log.error(f"Failed to update manual signals file ({self._path}): {e}")
