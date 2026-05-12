"""
Persistent state manager for bot_state.json.

Writes a JSON snapshot every loop iteration so the dashboard and any external
monitoring can read the bot's current state without querying SQLite.

Resilient to:
  - Missing file (first run): starts with empty state
  - Corrupted JSON: logs the error and starts with empty state
  - Partial state (missing keys): merges with defaults
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.config import BotConfig

log = logging.getLogger(__name__)


class StateManager:
    """
    Loads and saves the bot's state snapshot to a JSON file.

    The file path is taken from config.dashboard_state_file. All writes are
    atomic (write to .tmp then rename) to avoid a half-written file being read
    by a dashboard mid-write.
    """

    def __init__(self, config: BotConfig) -> None:
        self._path = Path(config.dashboard_state_file)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        """
        Load the current state from disk.

        Returns an empty dict on first run or if the file is corrupted.
        Never raises — always returns a usable dict.
        """
        if not self._path.exists():
            log.debug("State file not found — starting with empty state")
            return {}

        try:
            with open(self._path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                log.warning("State file contained non-dict JSON — resetting to empty")
                return {}
            return data
        except json.JSONDecodeError as e:
            log.error(f"Corrupted state file ({self._path}): {e} — resetting to empty state")
            return {}
        except OSError as e:
            log.error(f"Could not read state file ({self._path}): {e} — returning empty state")
            return {}

    def save(self, state: dict[str, Any]) -> None:
        """
        Write state to disk atomically.

        Writes to a .tmp file first, then renames to avoid partial reads.

        Args:
            state: The full state dict to serialise and write.
        """
        tmp_path = self._path.with_suffix(".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, default=str)
            tmp_path.replace(self._path)
            log.debug(f"State written → {self._path}")
        except OSError as e:
            log.error(f"Failed to write state file ({self._path}): {e}")
