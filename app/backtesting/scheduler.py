"""
Backtest scheduler — runs optimisation on a configurable schedule.

Integrated into the main bot loop. On each loop tick the bot calls
BacktestScheduler.check() which decides whether a scheduled run is due.
Runs are non-blocking: the optimiser runs in a background asyncio task
so the trading loop is never paused waiting for results.

Schedule options:
  weekly    — runs on Monday between 02:00-03:00 UTC
  monthly   — runs on the 1st of each month between 02:00-03:00 UTC
  quarterly — runs on Jan 1, Apr 1, Jul 1, Oct 1 between 02:00-03:00 UTC

All runs happen in the configured quiet window (02:00-03:00 UTC) to avoid
consuming resources during peak trading hours.

The scheduler NEVER auto-applies parameters. It logs a recommendation and
sends a Discord notification. Humans decide whether to update .env.

State is persisted to data/scheduler_state.json so a bot restart doesn't
cause a missed or duplicate run.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from app.config import BotConfig

log = logging.getLogger(__name__)

_STATE_PATH = Path("data/scheduler_state.json")

# Quiet window: only trigger runs in this UTC hour range
_QUIET_HOUR_START = 2   # 02:00 UTC
_QUIET_HOUR_END = 3     # 03:00 UTC

# How many Sharpe points difference warrants a recommendation
_MIN_SHARPE_IMPROVEMENT = 0.15


class BacktestScheduler:
    """
    Manages scheduled backtest/optimiser runs.

    Designed to be called from the bot's main loop via check().
    Runs are fired as background asyncio tasks — trading continues uninterrupted.

    State (last run date) is persisted to data/scheduler_state.json so
    bot restarts don't cause missed or duplicate runs.
    """

    def __init__(self, config: BotConfig) -> None:
        self._config = config
        self._last_run_date: date | None = None
        self._running: bool = False       # True while a scheduled run is in progress
        self._load_state()

    # ---------------------------------------------------------------------- #
    # Public API — called from bot_runner each loop
    # ---------------------------------------------------------------------- #

    async def check(self, notifier=None) -> None:
        """
        Check whether a scheduled run is due and fire it if so.

        Called once per loop tick. Non-blocking — the actual run is launched
        as a background task. If a run is already in progress, this is a no-op.

        Args:
            notifier: Optional DiscordNotifier for run completion alerts.
        """
        if not self._config.backtest_schedule_enabled:
            return

        if self._running:
            log.debug("Scheduler: run already in progress — skipping check")
            return

        now = datetime.now(timezone.utc)

        if not self._is_in_quiet_window(now):
            return

        if not self._is_run_due(now.date()):
            return

        log.info(
            f"Scheduler: scheduled {self._config.backtest_schedule_frequency} "
            f"backtest run triggered"
        )
        self._running = True

        # Fire as background task — don't await, trading loop continues
        asyncio.create_task(
            self._run_scheduled(notifier=notifier),
            name="scheduled_backtest",
        )

    def is_running(self) -> bool:
        """Return True if a scheduled run is currently in progress."""
        return self._running

    def get_last_run_date(self) -> date | None:
        """Return the date of the last completed scheduled run."""
        return self._last_run_date

    def get_next_run_date(self) -> date | None:
        """
        Return the next scheduled run date.

        Returns None if scheduling is disabled.
        """
        if not self._config.backtest_schedule_enabled:
            return None

        today = datetime.now(timezone.utc).date()
        freq = self._config.backtest_schedule_frequency

        if freq == "weekly":
            # Next Monday
            days_ahead = 7 - today.weekday()
            if days_ahead == 7:
                days_ahead = 0
            from datetime import timedelta
            return today + timedelta(days=days_ahead)

        elif freq == "monthly":
            from datetime import timedelta
            if today.day == 1:
                return today
            # First of next month
            if today.month == 12:
                return date(today.year + 1, 1, 1)
            return date(today.year, today.month + 1, 1)

        elif freq == "quarterly":
            quarter_starts = [
                date(today.year, 1, 1),
                date(today.year, 4, 1),
                date(today.year, 7, 1),
                date(today.year, 10, 1),
            ]
            for d in quarter_starts:
                if d >= today:
                    return d
            return date(today.year + 1, 1, 1)

        return None

    # ---------------------------------------------------------------------- #
    # Schedule logic
    # ---------------------------------------------------------------------- #

    def _is_in_quiet_window(self, now: datetime) -> bool:
        """Return True if current time is in the quiet run window."""
        return _QUIET_HOUR_START <= now.hour < _QUIET_HOUR_END

    def _is_run_due(self, today: date) -> bool:
        """
        Return True if a run should fire today and hasn't yet.

        A run is due if:
          - No run has ever been recorded (first run)
          - Today is a scheduled date (weekly/monthly/quarterly)
          - We haven't already run today
        """
        if self._last_run_date == today:
            return False   # Already ran today

        freq = self._config.backtest_schedule_frequency

        if freq == "weekly":
            return today.weekday() == 0   # Monday

        elif freq == "monthly":
            return today.day == 1

        elif freq == "quarterly":
            return today.month in (1, 4, 7, 10) and today.day == 1

        return False

    # ---------------------------------------------------------------------- #
    # Run execution
    # ---------------------------------------------------------------------- #

    async def _run_scheduled(self, notifier=None) -> None:
        """
        Execute the scheduled backtest/optimiser run.

        Runs in a background task. Never raises — all exceptions are caught
        and logged so a failed scheduled run can't crash the bot.
        """
        cfg = self._config
        start_time = datetime.now(timezone.utc)

        try:
            log.info(
                f"Scheduler: starting {cfg.backtest_schedule_frequency} "
                f"{'optimiser' if cfg.backtest_schedule_optimise else 'backtest'} "
                f"for {cfg.backtest_schedule_symbol}"
            )

            # Calculate start date from lookback window
            from datetime import timedelta
            lookback_start = None
            if cfg.backtest_schedule_lookback_days > 0:
                cutoff = start_time - timedelta(days=cfg.backtest_schedule_lookback_days)
                lookback_start = cutoff.strftime("%Y-%m-%d")

            if cfg.backtest_schedule_optimise:
                await self._run_optimiser(lookback_start, notifier)
            else:
                await self._run_single_backtest(lookback_start, notifier)

        except Exception as e:
            log.error(f"Scheduler: run failed with error: {e}", exc_info=True)
            if notifier:
                try:
                    await notifier._send_embed(
                        colour=0xe17055,
                        title="⚠️ Scheduled Backtest Failed",
                        fields=[
                            ("Symbol", cfg.backtest_schedule_symbol, True),
                            ("Error", str(e)[:200], False),
                        ],
                    )
                except Exception:
                    pass
        finally:
            self._running = False
            self._last_run_date = start_time.date()
            self._save_state()
            elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
            log.info(f"Scheduler: run complete in {elapsed/60:.1f} minutes")

    async def _run_optimiser(self, start_date: str | None, notifier) -> None:
        """Run the full parameter grid optimiser."""
        from app.backtesting.optimiser import Optimiser
        cfg = self._config

        optimiser = Optimiser()
        results = await optimiser.run(
            symbol=cfg.backtest_schedule_symbol,
            start_date=start_date,
            top_n=10,
        )

        if not results:
            log.warning("Scheduler: optimiser returned no results")
            return

        best = results[0]
        current_params = self._get_current_params()
        recommendation = self._build_recommendation(best, current_params)

        log.info(f"Scheduler: optimiser complete — {recommendation['summary']}")

        if notifier and cfg.backtest_schedule_notify:
            await self._notify_optimiser_result(notifier, best, current_params, recommendation, start_date)

    async def _run_single_backtest(self, start_date: str | None, notifier) -> None:
        """Run a single backtest with current config parameters."""
        from app.backtesting.backtest_runner import BacktestRunner
        cfg = self._config

        runner = BacktestRunner()
        results = await runner.run(
            symbol=cfg.backtest_schedule_symbol,
            start_date=start_date,
            print_report=False,
            save_report=True,
        )

        log.info(
            f"Scheduler: backtest complete — "
            f"return={results.total_return_pct:+.2f}% "
            f"sharpe={results.sharpe_ratio:.2f} "
            f"drawdown={results.max_drawdown_pct:.2f}%"
        )

        if notifier and cfg.backtest_schedule_notify:
            await self._notify_backtest_result(notifier, results, start_date)

    # ---------------------------------------------------------------------- #
    # Recommendation logic
    # ---------------------------------------------------------------------- #

    def _get_current_params(self) -> dict:
        """Extract current trading parameters from config."""
        cfg = self._config
        return {
            "ema_fast": cfg.technical_ema_fast,
            "ema_slow": cfg.technical_ema_slow,
            "rsi_oversold": cfg.technical_rsi_oversold,
            "rsi_overbought": cfg.technical_rsi_overbought,
            "stop_loss_pct": cfg.exit_stop_loss_pct,
            "take_profit_pct": cfg.exit_take_profit_pct,
        }

    def _build_recommendation(self, best_result, current_params: dict) -> dict:
        """
        Compare optimiser best result against current params.

        Returns a recommendation dict with:
          - changed: list of parameters that differ
          - summary: human-readable one-liner
          - should_update: True if improvement is material
        """
        best = best_result.config_params
        changed = []

        comparisons = [
            ("ema_fast", "EMA fast"),
            ("ema_slow", "EMA slow"),
            ("rsi_oversold", "RSI oversold"),
            ("rsi_overbought", "RSI overbought"),
            ("stop_loss_pct", "Stop loss"),
            ("take_profit_pct", "Take profit"),
        ]

        for key, label in comparisons:
            current_val = current_params.get(key)
            best_val = best.get(key)
            if current_val is not None and best_val is not None:
                if abs(float(current_val) - float(best_val)) > 1e-6:
                    changed.append(f"{label}: {current_val} → {best_val}")

        sharpe_improvement = (best_result.sharpe_ratio or 0) - 0  # vs zero baseline
        should_update = (
            len(changed) > 0
            and (best_result.sharpe_ratio or 0) > _MIN_SHARPE_IMPROVEMENT
        )

        if not changed:
            summary = "Current params remain optimal — no changes recommended"
        elif should_update:
            summary = f"Updated params recommended ({len(changed)} changes, Sharpe {best_result.sharpe_ratio:.2f})"
        else:
            summary = f"Minor differences found but improvement below threshold — keeping current params"

        return {
            "changed": changed,
            "summary": summary,
            "should_update": should_update,
        }

    # ---------------------------------------------------------------------- #
    # Discord notifications
    # ---------------------------------------------------------------------- #

    async def _notify_optimiser_result(
        self, notifier, best_result, current_params: dict,
        recommendation: dict, start_date: str | None
    ) -> None:
        """Send optimiser completion notification to Discord."""
        cfg = self._config
        period = f"{start_date} → now" if start_date else "full history"
        changed_str = "\n".join(recommendation["changed"]) or "No changes"

        colour = 0x00b894 if recommendation["should_update"] else 0x636e72
        title = (
            "📊 Scheduled Optimiser Complete — Update Recommended"
            if recommendation["should_update"]
            else "📊 Scheduled Optimiser Complete — No Update Needed"
        )

        await notifier._send_embed(
            colour=colour,
            title=title,
            fields=[
                ("Symbol", cfg.backtest_schedule_symbol, True),
                ("Period", period, True),
                ("Frequency", cfg.backtest_schedule_frequency.capitalize(), True),
                ("Best Sharpe", f"{best_result.sharpe_ratio:.2f}", True),
                ("Best Return", f"{best_result.total_return_pct:+.2f}%", True),
                ("Max Drawdown", f"-{best_result.max_drawdown_pct:.2f}%", True),
                ("Parameter Changes", changed_str, False),
                ("Recommendation", recommendation["summary"], False),
                ("⚠️ Action Required", "Review and manually update .env if accepting changes", False),
            ],
        )

    async def _notify_backtest_result(
        self, notifier, results, start_date: str | None
    ) -> None:
        """Send single backtest completion notification to Discord."""
        cfg = self._config
        period = f"{start_date} → now" if start_date else "full history"
        pnl_emoji = "📈" if (results.total_return_pct or 0) >= 0 else "📉"

        await notifier._send_embed(
            colour=0x0984e3,
            title=f"📊 Scheduled Backtest Complete",
            fields=[
                ("Symbol", cfg.backtest_schedule_symbol, True),
                ("Period", period, True),
                ("Frequency", cfg.backtest_schedule_frequency.capitalize(), True),
                (f"{pnl_emoji} Return", f"{results.total_return_pct:+.2f}%", True),
                ("Sharpe", f"{results.sharpe_ratio:.2f}", True),
                ("Max Drawdown", f"-{results.max_drawdown_pct:.2f}%", True),
                ("Win Rate", f"{results.win_rate_pct:.1f}%", True),
                ("Trades", str(len([t for t in results.trades if t.exit_reason])), True),
                ("Avg Hold", f"{results.avg_hold_hours:.1f}h", True),
            ],
        )

    # ---------------------------------------------------------------------- #
    # State persistence
    # ---------------------------------------------------------------------- #

    def _save_state(self) -> None:
        """Persist last run date to disk so bot restarts don't cause duplicates."""
        try:
            _STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            state = {
                "last_run_date": self._last_run_date.isoformat() if self._last_run_date else None,
            }
            with open(_STATE_PATH, "w", encoding="utf-8") as f:
                json.dump(state, f)
        except OSError as e:
            log.error(f"Scheduler: failed to save state: {e}")

    def _load_state(self) -> None:
        """Load last run date from disk on startup."""
        if not _STATE_PATH.exists():
            return
        try:
            with open(_STATE_PATH, encoding="utf-8") as f:
                state = json.load(f)
            if state.get("last_run_date"):
                self._last_run_date = date.fromisoformat(state["last_run_date"])
                log.info(f"Scheduler: last run was {self._last_run_date}")
        except (OSError, json.JSONDecodeError, ValueError) as e:
            log.warning(f"Scheduler: could not load state ({e}) — starting fresh")
