"""
Bot runner — the main async loop.

Orchestrates signal acquisition → risk evaluation → order execution →
exit checking → P&L update → state persistence on every tick.

Phase 1: Paper exchange, manual signals, Section 104 CGT logging.
Phase 2: Full risk manager wired in (kill switch, limits, exposure, pump filter).
Phase 3: TechnicalSignalSource (EMA/RSI on live candles) via MarketDataFetcher.
Phase 4: MarketDataFetcher replaces the inline fetch_live_tickers stub.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt.async_support as ccxt

from app.config import BotConfig
from app.core.clock import RealClock
from app.core.db import init_db
from app.core.models import ExitConfig, OrderResult, Position, Ticker, TradeSignal
from app.core.state_manager import StateManager
from app.dashboard.state_writer import build_state_snapshot
from app.exchanges.paper_exchange import PaperExchange
from app.exchanges.ccxt_exchange import CCXTExchange
from app.logging_config import setup_logging
from app.portfolio.cgt_tracker import CGTTracker
from app.portfolio.pnl_calculator import PnLCalculator
from app.portfolio.portfolio_manager import PortfolioManager
from app.portfolio.position_tracker import PositionTracker
from app.risk.risk_manager import RiskManager
from app.signals.base_signal_source import BaseSignalSource
from app.data.market_data import MarketDataFetcher
from app.backtesting.scheduler import BacktestScheduler
from app.notifications.discord_notifier import DiscordNotifier
from app.signals.manual_signal_source import ManualSignalSource

log = logging.getLogger(__name__)

_TRADE_LOG_PATH = Path("data/trade_log.jsonl")
_RECENT_TRADES_WINDOW = 10
_RECENT_SIGNALS_WINDOW = 10

# Kraken uses XBT internally; CCXT normalises to BTC for most calls but
# the symbol string must match what Kraken's public API returns.
_CCXT_SYMBOL_MAP = {
    "BTC/GBP": "BTC/GBP",
    "ETH/GBP": "ETH/GBP",
    "SOL/GBP": "SOL/GBP",
}


def build_signal_source(config: BotConfig, clock, **kwargs) -> BaseSignalSource:
    """Instantiate the configured signal source."""
    if config.signal_source == "manual":
        return ManualSignalSource(config, clock)
    elif config.signal_source == "technical":
        from app.signals.technical_signal_source import TechnicalSignalSource
        fetcher = kwargs.get("fetcher") or MarketDataFetcher()
        return TechnicalSignalSource(config, clock, fetcher)
    elif config.signal_source == "bollinger":
        from app.signals.bollinger_signal_source import BollingerSignalSource
        fetcher = kwargs.get("fetcher") or MarketDataFetcher()
        return BollingerSignalSource(config, clock, fetcher)
    elif config.signal_source == "onchain":
        from app.signals.onchain_signal_source import OnchainSignalSource
        return OnchainSignalSource()
    else:
        raise ValueError(f"Unknown signal_source: {config.signal_source}")


def build_exchange(config: BotConfig, clock) -> "PaperExchange | CCXTExchange":
    """
    Instantiate the correct exchange for the configured mode.

    Paper mode (default):
      Returns PaperExchange — simulated fills, no API keys required.

    Live mode:
      Returns CCXTExchange — real Kraken orders.
      Both config.bot_mode == "live" AND config.live_trading_enabled == True
      must be set; CCXTExchange enforces this at order time.
    """
    if config.bot_mode == "live" and config.live_trading_enabled:
        log.info("Exchange: LIVE mode — using CCXTExchange (Kraken)")
        return CCXTExchange(config, clock)
    else:
        if config.bot_mode == "live" and not config.live_trading_enabled:
            log.warning(
                "BOT_MODE=live but LIVE_TRADING_ENABLED=false — "
                "falling back to PaperExchange for safety"
            )
        log.info("Exchange: PAPER mode — using PaperExchange (simulated)")
        return PaperExchange(config, clock)


def _exit_config_from(config: BotConfig, signal: "TradeSignal | None" = None) -> ExitConfig:
    """
    Snapshot exit parameters from BotConfig for a new position.

    If ATR stop is enabled and the signal carries an ATR value in metadata,
    the stop loss percentage is calculated dynamically:
      stop_pct = (ATR * multiplier) / entry_price

    The fixed EXIT_STOP_LOSS_PCT acts as a maximum cap — the ATR stop will
    never be wider than the configured fixed stop.

    Args:
        config: Bot configuration.
        signal: The signal that triggered this trade (for ATR metadata).
    """
    stop_loss_pct = config.exit_stop_loss_pct

    if (
        config.technical_atr_stop_enabled
        and signal is not None
        and signal.observed_price
        and signal.observed_price > 0
        and "atr" in signal.metadata
    ):
        atr_value = signal.metadata["atr"]
        atr_stop_pct = (atr_value * config.technical_atr_stop_multiplier) / signal.observed_price
        # Use ATR stop but cap at the configured fixed stop
        stop_loss_pct = min(atr_stop_pct, config.exit_stop_loss_pct)
        log.debug(
            f"ATR stop: ATR={atr_value:.2f} × {config.technical_atr_stop_multiplier} "
            f"= {atr_stop_pct*100:.2f}% → capped at {stop_loss_pct*100:.2f}%"
        )

    return ExitConfig(
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=config.exit_take_profit_pct,
        trailing_stop_pct=config.exit_trailing_stop_pct,
        trailing_arm_pct=config.exit_trailing_arm_pct,
        max_hold_hours=config.exit_max_hold_hours,
    )


async def fetch_live_tickers(symbols: list[str]) -> dict[str, Ticker]:
    """
    Fetch full tickers from Kraken's public API via CCXT.

    Returns Ticker objects (not just prices) so the risk manager has access
    to price_change_24h_pct for the pump filter and timestamp for staleness.
    No API keys required — uses public endpoints only.

    Phase 4 replaces this with the full MarketDataFetcher.

    Args:
        symbols: List of symbols to fetch, e.g. ["BTC/GBP", "ETH/GBP"].

    Returns:
        Dict of symbol → Ticker. Missing symbols are omitted (with a warning).
    """
    tickers: dict[str, Ticker] = {}
    kraken = ccxt.kraken({"enableRateLimit": True})
    now = datetime.now(timezone.utc)
    try:
        for symbol in symbols:
            ccxt_symbol = _CCXT_SYMBOL_MAP.get(symbol, symbol)
            try:
                raw = await kraken.fetch_ticker(ccxt_symbol)
                bid = raw.get("bid") or 0.0
                ask = raw.get("ask") or 0.0
                last = raw.get("last") or raw.get("close") or 0.0
                if not (bid and ask and last):
                    log.warning(f"Incomplete ticker for {symbol}: {raw}")
                    continue
                mid = round((bid + ask) / 2, 2)
                pct_change = raw.get("percentage") or 0.0  # ccxt field name
                volume = raw.get("baseVolume") or 0.0
                ticker = Ticker(
                    symbol=symbol,
                    bid=bid,
                    ask=ask,
                    last=last,
                    volume_24h=volume,
                    price_change_24h_pct=pct_change,
                    timestamp=now,
                )
                tickers[symbol] = ticker
                # Also seed the paper exchange with the mid price
                log.debug(f"Ticker: {symbol} bid={bid} ask={ask} mid={mid} 24h={pct_change:+.1f}%")
            except Exception as e:
                log.warning(f"Could not fetch ticker for {symbol}: {e}")
    finally:
        await kraken.close()
    return tickers


async def process_signal(
    signal: TradeSignal,
    exchange: PaperExchange,
    portfolio: PortfolioManager,
    position_tracker: PositionTracker,
    pnl_calc: PnLCalculator,
    cgt_tracker: CGTTracker,
    risk: RiskManager,
    config: BotConfig,
    clock,
    tickers: dict[str, Ticker],
    recent_trades: list[dict],
    recent_signals: list[dict],
    notifier: DiscordNotifier | None = None,
) -> None:
    """
    Process a single trade signal end-to-end.

    Sequence:
      1. Log signal
      2. Evaluate risk (with ticker for staleness + pump checks)
      3. Place order on exchange
      4. Record trade counter in risk manager
      5. Open position in tracker
      6. Record CGT acquisition
      7. Append to trade log JSONL
    """
    log.info(
        f"Signal received: {signal.symbol} {signal.side.upper()} "
        f"confidence={signal.confidence:.2f} source={signal.source}"
    )

    recent_signals.append({
        "signal_id": signal.signal_id,
        "symbol": signal.symbol,
        "side": signal.side,
        "confidence": signal.confidence,
        "source": signal.source,
        "timestamp": signal.timestamp.isoformat(),
        "reason": signal.reason,
    })
    if len(recent_signals) > _RECENT_SIGNALS_WINDOW:
        recent_signals.pop(0)

    # Sell signals are handled via exit conditions in check_exits
    if signal.side != "buy":
        log.debug(f"Sell signal for {signal.symbol} — handled via exit conditions")
        return

    # Risk evaluation — pass ticker so staleness and pump checks work
    ticker = tickers.get(signal.symbol)
    risk_decision = risk.evaluate(
        signal=signal,
        portfolio=portfolio,
        ticker=ticker,
        position_tracker=position_tracker,
    )

    if not risk_decision.allowed:
        log.warning(f"Trade blocked: {signal.symbol} — {risk_decision.reason}")
        if notifier:
            await notifier.send_risk_block(signal, risk_decision)
        return

    size_gbp = risk_decision.adjusted_size_gbp

    # Place buy order
    try:
        result = await exchange.place_market_buy(signal.symbol, size_gbp)
    except ValueError as e:
        log.error(f"Exchange error placing buy for {signal.symbol}: {e}")
        return

    if result.status != "filled":
        log.warning(f"Buy not filled: {signal.symbol} — {result.reason}")
        return

    log.info(
        f"Paper fill: {signal.symbol} BUY "
        f"qty={result.quantity:.6f} @ £{result.price_gbp:,.2f} "
        f"fee=£{result.fee_gbp:.4f} slippage=£{result.slippage_gbp:.4f}"
    )

    # Record trade against daily limit
    risk.record_trade()

    # Update portfolio deployed capital
    portfolio.on_trade_executed(result)

    # Open position
    exit_cfg = _exit_config_from(config, signal)
    position = position_tracker.open_position(result, signal, exit_cfg)

    # CGT: record acquisition (cost basis includes buy fee)
    cost_gbp = round(result.executed_size_gbp + result.fee_gbp, 4)
    cgt_tracker.record_acquisition(
        asset=signal.asset,
        quantity=result.quantity,
        cost_gbp=cost_gbp,
        trade_id=result.order_id,
        timestamp=clock.now(),
    )

    # Trade log
    trade_entry = {
        "order_id": result.order_id,
        "timestamp": result.timestamp.isoformat(),
        "symbol": result.symbol,
        "side": result.side,
        "quantity": result.quantity,
        "price_gbp": result.price_gbp,
        "executed_size_gbp": result.executed_size_gbp,
        "fee_gbp": result.fee_gbp,
        "slippage_gbp": result.slippage_gbp,
        "status": result.status,
        "mode": result.mode,
        "signal_id": signal.signal_id,
        "position_id": position.position_id,
    }
    _append_trade_log(trade_entry)
    recent_trades.append(trade_entry)
    if len(recent_trades) > _RECENT_TRADES_WINDOW:
        recent_trades.pop(0)

    log.info(f"Trade logged → {_TRADE_LOG_PATH}")

    if notifier:
        await notifier.send_trade_fill(result, signal, position.position_id)


async def execute_exit(
    position: Position,
    reason: str,
    exchange: PaperExchange,
    portfolio: PortfolioManager,
    position_tracker: PositionTracker,
    cgt_tracker: CGTTracker,
    clock,
    recent_trades: list[dict],
    notifier: DiscordNotifier | None = None,
) -> None:
    """Execute a position exit — sell and close."""
    log.info(
        f"Executing exit: {position.symbol} reason={reason} "
        f"qty={position.quantity:.6f}"
    )

    try:
        result = await exchange.place_market_sell(position.symbol, position.quantity)
    except ValueError as e:
        log.error(f"Exchange error placing sell for {position.symbol}: {e}")
        return

    if result.status != "filled":
        log.warning(f"Sell not filled: {position.symbol} — {result.reason}")
        return

    closed = position_tracker.close_position(
        position.position_id, result.price_gbp, reason
    )
    portfolio.on_position_closed(closed)

    net_proceeds = round(result.executed_size_gbp - result.fee_gbp, 4)
    cgt_tracker.record_disposal(
        asset=position.asset,
        quantity=position.quantity,
        proceeds_gbp=net_proceeds,
        trade_id=result.order_id,
        timestamp=clock.now(),
    )

    log.info(
        f"Position closed: {position.symbol} pnl=£{closed.realised_pnl_gbp:+.4f} "
        f"reason={reason}"
    )

    trade_entry = {
        "order_id": result.order_id,
        "timestamp": result.timestamp.isoformat(),
        "symbol": result.symbol,
        "side": result.side,
        "quantity": result.quantity,
        "price_gbp": result.price_gbp,
        "executed_size_gbp": result.executed_size_gbp,
        "fee_gbp": result.fee_gbp,
        "slippage_gbp": result.slippage_gbp,
        "status": result.status,
        "mode": result.mode,
        "position_id": position.position_id,
        "exit_reason": reason,
        "realised_pnl_gbp": closed.realised_pnl_gbp,
    }
    _append_trade_log(trade_entry)
    recent_trades.append(trade_entry)
    if len(recent_trades) > _RECENT_TRADES_WINDOW:
        recent_trades.pop(0)

    if notifier:
        await notifier.send_position_closed(closed, result)


async def get_current_prices(
    tickers: dict[str, Ticker],
    position_tracker: PositionTracker,
) -> dict[str, float]:
    """
    Extract mid prices from tickers for symbols with open positions.

    Uses tickers already fetched this loop — no second network call.
    """
    prices: dict[str, float] = {}
    symbols = {p.symbol for p in position_tracker.get_open_positions()}
    for symbol in symbols:
        ticker = tickers.get(symbol)
        if ticker:
            prices[symbol] = ticker.last
        else:
            log.warning(f"No ticker available for open position {symbol}")
    return prices


def _append_trade_log(entry: dict) -> None:
    """Append a trade entry to the JSONL trade log."""
    _TRADE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(_TRADE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except OSError as e:
        log.error(f"Failed to append to trade log: {e}")


async def run() -> None:
    """
    Main bot entry point — runs the trading loop indefinitely.

    Loop sequence each tick:
      1. Kill switch check
      2. Fetch live tickers from Kraken (public API)
      3. Seed paper exchange with live prices
      4. Get signals from the active source
      5. Process each signal through risk → exchange → CGT
      6. Check open positions for exit conditions
      7. Update P&L
      8. Write state snapshot
      9. Sleep
    """
    config = BotConfig()
    setup_logging(config.log_level)

    db = init_db()
    clock = RealClock()

    fetcher = MarketDataFetcher()

    exchange = build_exchange(config, clock)
    portfolio = PortfolioManager(config, clock)
    position_tracker = PositionTracker(db, clock)
    pnl_calc = PnLCalculator()
    cgt_tracker = CGTTracker(db, clock)
    risk = RiskManager(config)
    signal_source = build_signal_source(config, clock, fetcher=fetcher)
    state_manager = StateManager(config)
    notifier = DiscordNotifier(config)
    scheduler = BacktestScheduler(config)

    starting_balance = exchange.balance  # 0.0 for live (real balance fetched on first tick)
    log.info(f"Bot starting — mode={config.bot_mode} balance=£{starting_balance:.2f}")
    log.info(
        f"Core allocated: £{portfolio.get_core_allocated_gbp():.2f} | "
        f"Reserve: £{portfolio.get_reserve_gbp():.2f}"
    )
    await notifier.send_startup(starting_balance, config.bot_mode)
    if config.backtest_schedule_enabled:
        next_run = scheduler.get_next_run_date()
        log.info(
            f"Backtest scheduler: enabled — "
            f"{config.backtest_schedule_frequency} "
            f"({'optimiser' if config.backtest_schedule_optimise else 'backtest'}) "
            f"next run {next_run}"
        )
    else:
        log.info("Backtest scheduler: disabled (BACKTEST_SCHEDULE_ENABLED=false)")

    recent_trades: list[dict] = []
    recent_signals: list[dict] = []
    _last_summary_date = datetime.now(timezone.utc).date()

    while True:
        try:
            # 1. Kill switch
            if config.kill_switch:
                log.warning("Kill switch active — skipping loop")
                await asyncio.sleep(config.poll_interval_seconds)
                continue

            # 2. Fetch live tickers (bid/ask/last/24h change) from Kraken
            tickers = await fetcher.get_tickers(config.core_allowed_symbols)
            if tickers:
                price_summary = " | ".join(
                    f"{s}=£{t.last:,.2f} ({t.price_change_24h_pct:+.1f}%)"
                    for s, t in tickers.items()
                )
                log.info(f"Prices: {price_summary}")
                # Seed paper exchange with live mid prices
                # (CCXTExchange.set_mock_price is a no-op — prices come from Kraken directly)
                for symbol, ticker in tickers.items():
                    mid = round((ticker.bid + ticker.ask) / 2, 2)
                    exchange.set_mock_price(symbol, mid)
            else:
                log.warning("No live prices fetched — signals blocked by risk staleness check")

            # 3. Get signals
            signals = await signal_source.get_signals()

            # 4. Process each signal
            for signal in signals:
                await process_signal(
                    signal=signal,
                    exchange=exchange,
                    portfolio=portfolio,
                    position_tracker=position_tracker,
                    pnl_calc=pnl_calc,
                    cgt_tracker=cgt_tracker,
                    risk=risk,
                    config=config,
                    clock=clock,
                    tickers=tickers,
                    recent_trades=recent_trades,
                    recent_signals=recent_signals,
                    notifier=notifier,
                )

            # 5. Check exit conditions on open positions
            current_prices = await get_current_prices(tickers, position_tracker)
            position_tracker.update_prices(current_prices)
            exits = position_tracker.check_exits(current_prices, signals)

            for position, reason in exits:
                await execute_exit(
                    position=position,
                    reason=reason,
                    exchange=exchange,
                    portfolio=portfolio,
                    position_tracker=position_tracker,
                    cgt_tracker=cgt_tracker,
                    clock=clock,
                    recent_trades=recent_trades,
                    notifier=notifier,
                )

            # 6. Update P&L
            portfolio_pnl = pnl_calc.calculate_portfolio_pnl(
                position_tracker.get_open_positions(), current_prices
            )

            # 7. Write state snapshot
            state = build_state_snapshot(
                config=config,
                portfolio=portfolio,
                position_tracker=position_tracker,
                portfolio_pnl=portfolio_pnl,
                cgt_tracker=cgt_tracker,
                clock=clock,
                recent_trades=recent_trades,
                recent_signals=recent_signals,
            )
            state_manager.save(state)
            log.info(f"State written → {config.dashboard_state_file}")

            # Daily summary — send once at first loop after midnight
            today = datetime.now(timezone.utc).date()
            if today != _last_summary_date:
                await notifier.send_daily_summary(state)
                _last_summary_date = today

            # Scheduled backtest/optimiser check
            await scheduler.check(notifier=notifier)

        except Exception as e:
            log.exception(f"Loop error: {e}")

        log.info(f"Sleeping {config.poll_interval_seconds}s")
        await asyncio.sleep(config.poll_interval_seconds)

    # Clean up exchange connection on exit
    if hasattr(exchange, 'close'):
        await exchange.close()
