"""
Bot configuration loaded from .env via pydantic-settings.

All fields have explicit types. Missing required fields raise a clear
ValidationError on startup. Optional fields default to safe values.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class BotConfig(BaseSettings):
    """
    Central configuration for the crypto trading bot.

    Loaded from .env at startup. Every module that needs config receives
    this object — never reads os.environ directly.

    List fields (e.g. core_allowed_symbols) are read from .env as a
    comma-separated string: CORE_ALLOWED_SYMBOLS=BTC/GBP,ETH/GBP,SOL/GBP
    NoDecode disables pydantic-settings' default JSON-parse attempt on list
    fields, allowing the field_validator below to split on commas instead.
    """

    # ------------------------------------------------------------------ #
    # Runtime
    # ------------------------------------------------------------------ #
    bot_mode: Literal["paper", "live"] = "paper"
    poll_interval_seconds: int = 60
    log_level: str = "INFO"
    kill_switch: bool = False
    live_trading_enabled: bool = False  # explicit guard; must be True for live orders

    # ------------------------------------------------------------------ #
    # Exchange
    # ------------------------------------------------------------------ #
    exchange_id: str = "kraken"
    exchange_api_key: str = ""
    exchange_api_secret: str = ""

    # ------------------------------------------------------------------ #
    # Portfolio
    # ------------------------------------------------------------------ #
    base_currency: str = "GBP"
    paper_starting_balance_gbp: float = 500.0

    # ------------------------------------------------------------------ #
    # Core engine
    # ------------------------------------------------------------------ #
    core_enabled: bool = True
    core_allowed_symbols: Annotated[list[str], NoDecode] = ["BTC/GBP", "ETH/GBP", "SOL/GBP"]
    core_allocation_pct: float = 0.70      # fraction of total balance for core engine
    core_max_trade_pct: float = 0.08       # max trade as fraction of core allocated
    core_max_asset_exposure_pct: float = 0.40
    core_min_trade_gbp: float = 10.0
    core_max_trade_gbp: float = 50.0

    # ------------------------------------------------------------------ #
    # Exit rules
    # ------------------------------------------------------------------ #
    exit_stop_loss_pct: float = 0.04       # 4% below entry
    exit_take_profit_pct: float = 0.08     # 8% above entry
    exit_trailing_stop_pct: float = 0.03   # 3% below high-water mark
    exit_trailing_arm_pct: float = 0.03    # arm trailing stop after 3% gain
    exit_max_hold_hours: int = 72

    # ------------------------------------------------------------------ #
    # Risk
    # ------------------------------------------------------------------ #
    global_max_daily_loss_pct: float = 0.05
    core_max_daily_loss_pct: float = 0.03
    max_trades_per_day: int = 20
    price_staleness_seconds: int = 300
    max_24h_pump_pct: float = 15.0

    # ------------------------------------------------------------------ #
    # Paper trading assumptions
    # ------------------------------------------------------------------ #
    paper_fee_rate: float = 0.0026         # Kraken taker fee
    paper_slippage_bps: float = 15.0       # 0.15% — realistic for GBP pairs

    # ------------------------------------------------------------------ #
    # Signal source
    # ------------------------------------------------------------------ #
    signal_source: Literal["manual", "technical", "onchain", "bollinger"] = "manual"
    manual_signals_file: str = "data/signals/manual_signals.json"

    # ------------------------------------------------------------------ #
    # Technical signal parameters (Phase 3)
    # ------------------------------------------------------------------ #
    technical_ema_fast: int = 12
    technical_ema_slow: int = 26
    technical_rsi_period: int = 14
    technical_rsi_oversold: float = 55.0   # 35 never fires with confluence; 55 aligns with EMA crossover RSI range
    technical_rsi_overbought: float = 65.0
    technical_candle_interval: str = "1h"
    technical_confluence_required: bool = False  # True requires both EMA crossover AND RSI threshold simultaneously
                                                  # — on 1h BTC/GBP data these never coincide (RSI min at crossover = 50.3)

    # ------------------------------------------------------------------ #
    # Tier 1 strategy enhancements — all independently toggleable
    # ------------------------------------------------------------------ #

    # Trend filter: only buy when price > N-period EMA (trades with the trend)
    # Suppresses buy signals during bear markets. Strongly recommended.
    technical_trend_filter_enabled: bool = False
    technical_trend_filter_period: int = 200   # 200h EMA on 1h candles ≈ 8-day trend

    # Volume filter: only trade when current volume > N-period average * multiplier
    # Avoids low-conviction signals. 1.0 = above average, 1.5 = 50% above average.
    technical_volume_filter_enabled: bool = False
    technical_volume_filter_period: int = 20
    technical_volume_filter_multiplier: float = 1.0

    # ATR-based dynamic stops: replaces fixed EXIT_STOP_LOSS_PCT with
    # stop_loss = entry_price - (ATR * multiplier), sized to actual volatility.
    # When enabled, EXIT_STOP_LOSS_PCT is used as a maximum cap on the stop distance.
    technical_atr_stop_enabled: bool = False
    technical_atr_period: int = 14
    technical_atr_stop_multiplier: float = 2.0   # stop = entry - (ATR * 2.0)

    # ------------------------------------------------------------------ #
    # Bollinger Band signal parameters
    # ------------------------------------------------------------------ #
    bb_period: int = 20                      # SMA period for bands
    bb_std_dev: float = 2.0                  # band width in standard deviations
    bb_rsi_period: int = 14                  # RSI period for confluence
    bb_rsi_oversold: float = 40.0            # RSI must be below this to buy
    bb_rsi_overbought: float = 65.0          # RSI above this triggers sell
    bb_candle_interval: str = "1h"           # candle timeframe
    bb_confluence_required: bool = True      # require both %B < 0 AND RSI oversold to buy
    # Exit mode: "band" = exit at middle band, "rsi" = exit on RSI overbought,
    # "either" = whichever fires first. "band" is the classic mean-reversion exit.
    bb_exit_mode: str = "either"

    # ------------------------------------------------------------------ #
    # AI review (Phase 9)
    # ------------------------------------------------------------------ #
    ai_review_enabled: bool = False
    anthropic_api_key: str = ""
    ai_model: str = "claude-sonnet-4-20250514"
    ai_review_min_size_gbp: float = 15.0
    ai_timeout_seconds: int = 10

    # ------------------------------------------------------------------ #
    # Notifications (Phase 5)
    # ------------------------------------------------------------------ #
    discord_webhook_url: str = ""

    # ------------------------------------------------------------------ #
    # Backtest scheduler
    # ------------------------------------------------------------------ #
    backtest_schedule_enabled: bool = False
    # How often to run: "weekly", "monthly", "quarterly"
    backtest_schedule_frequency: Literal["weekly", "monthly", "quarterly"] = "quarterly"
    # How many days of history to use for scheduled optimisation runs
    # e.g. 730 = last 2 years. None = full available history
    backtest_schedule_lookback_days: int = 730
    # Symbol to backtest on schedule (defaults to first in core_allowed_symbols)
    backtest_schedule_symbol: str = "BTC/GBP"
    # Run full optimiser or just a single backtest with current params
    backtest_schedule_optimise: bool = True
    # Notify on Discord when a scheduled run completes
    backtest_schedule_notify: bool = True

    # ------------------------------------------------------------------ #
    # Dashboard
    # ------------------------------------------------------------------ #
    dashboard_state_file: str = "data/bot_state.json"

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    @field_validator("core_allowed_symbols", mode="before")
    @classmethod
    def parse_symbols_list(cls, v: object) -> list[str]:
        """
        Parse core_allowed_symbols from .env.

        Accepts comma-separated string: "BTC/GBP,ETH/GBP,SOL/GBP"
        or an already-parsed list (used when passing values directly in tests).
        NoDecode on the field annotation prevents pydantic-settings from
        attempting JSON-decode before this validator runs.
        """
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        raise ValueError(f"core_allowed_symbols must be a comma-separated string or list, got {type(v)}")

    @field_validator("core_allocation_pct", "core_max_trade_pct",
                     "core_max_asset_exposure_pct", mode="before")
    @classmethod
    def validate_pct(cls, v: float) -> float:
        """Ensure percentage values are in the 0.0–1.0 range."""
        v = float(v)
        if not 0.0 < v <= 1.0:
            raise ValueError(f"Percentage value must be between 0 and 1, got {v}")
        return v

    @field_validator("bot_mode", mode="before")
    @classmethod
    def validate_live_safety(cls, v: str) -> str:
        """Accept the value; live mode guard is enforced at order time."""
        return v
