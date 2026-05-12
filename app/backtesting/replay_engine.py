"""
Replay engine — Phase 8.

Steps through historical candles one at a time, running the full bot logic
on each candle: signal generation → risk evaluation → order execution →
exit checking. Uses SimulationClock and PaperExchange throughout.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.config import BotConfig
from app.core.clock import SimulationClock
from app.core.db import init_db
from app.core.models import Candle, ExitConfig, Ticker, TradeSignal
from app.exchanges.paper_exchange import PaperExchange
from app.portfolio.cgt_tracker import CGTTracker
from app.portfolio.pnl_calculator import PnLCalculator
from app.portfolio.portfolio_manager import PortfolioManager
from app.portfolio.position_tracker import PositionTracker
from app.risk.risk_manager import RiskManager
from app.signals.bollinger_signal_source import BollingerSignalSource
from app.signals.technical_signal_source import TechnicalSignalSource

log = logging.getLogger(__name__)

_LOOKBACK = 100


@dataclass
class TradeRecord:
    symbol: str
    side: str
    entry_price: float
    exit_price: float | None
    quantity: float
    size_gbp: float
    entry_time: datetime
    exit_time: datetime | None
    exit_reason: str | None
    realised_pnl_gbp: float
    fee_gbp: float
    signal_confidence: float
    signal_reason: str


@dataclass
class ReplayResults:
    symbol: str
    timeframe: str
    start_date: datetime
    end_date: datetime
    candle_count: int
    starting_balance_gbp: float
    ending_balance_gbp: float
    trades: list[TradeRecord] = field(default_factory=list)

    total_return_pct: float | None = None
    annualised_return_pct: float | None = None
    sharpe_ratio: float | None = None
    max_drawdown_pct: float | None = None
    win_rate_pct: float | None = None
    avg_hold_hours: float | None = None
    total_fees_gbp: float | None = None
    profit_factor: float | None = None

    equity_curve: list[tuple[datetime, float]] = field(default_factory=list)

    cgt_gains_gbp: float = 0.0
    cgt_losses_gbp: float = 0.0
    cgt_net_gbp: float = 0.0
    cgt_disposals: int = 0

    config_params: dict = field(default_factory=dict)


class BacktestDataFetcher:
    def __init__(self, all_candles: list[Candle], symbol: str) -> None:
        self._candles = all_candles
        self._symbol = symbol
        self._position: int = _LOOKBACK

    def advance(self, position: int) -> None:
        self._position = position

    async def get_ohlcv(self, symbol: str, timeframe: str = "1h",
                        limit: int = 100, force_refresh: bool = False) -> list[Candle]:
        end = self._position
        start = max(0, end - limit)
        return self._candles[start:end]

    async def get_tickers(self, symbols: list[str]) -> dict[str, Ticker]:
        if self._position <= 0 or self._position > len(self._candles):
            return {}
        current = self._candles[self._position - 1]
        prev_24h_idx = max(0, self._position - 25)
        prev_24h = self._candles[prev_24h_idx]
        pct_change = (
            (current.close - prev_24h.close) / prev_24h.close * 100
            if prev_24h.close > 0 else 0.0
        )
        tickers = {}
        for symbol in symbols:
            if symbol == self._symbol:
                tickers[symbol] = Ticker(
                    symbol=symbol,
                    bid=round(current.close * 0.9995, 2),
                    ask=round(current.close * 1.0005, 2),
                    last=round(current.close, 2),
                    volume_24h=current.volume,
                    price_change_24h_pct=round(pct_change, 2),
                    timestamp=current.timestamp,
                )
        return tickers


def _build_signal_source(config: BotConfig, clock: SimulationClock,
                          fetcher: BacktestDataFetcher):
    """
    Instantiate the correct signal source based on config.signal_source.
    This is the single place where the strategy switch happens.
    """
    if config.signal_source == "bollinger":
        return BollingerSignalSource(config, clock, fetcher)
    return TechnicalSignalSource(config, clock, fetcher)


def _build_config_params_snapshot(config: BotConfig) -> dict:
    """
    Snapshot the relevant config params for the report.
    Includes both technical and BB params so the report shows
    whichever strategy is active.
    """
    if config.signal_source == "bollinger":
        return {
            "signal_source": "bollinger",
            "bb_period": config.bb_period,
            "bb_std_dev": config.bb_std_dev,
            "bb_rsi_period": config.bb_rsi_period,
            "bb_rsi_oversold": config.bb_rsi_oversold,
            "bb_rsi_overbought": config.bb_rsi_overbought,
            "stop_loss_pct": config.exit_stop_loss_pct,
            "take_profit_pct": config.exit_take_profit_pct,
            "max_hold_hours": config.exit_max_hold_hours,
            # Keep these keys so reporter doesn't crash on missing keys
            "ema_fast": None,
            "ema_slow": None,
            "rsi_period": config.bb_rsi_period,
            "rsi_oversold": config.bb_rsi_oversold,
            "rsi_overbought": config.bb_rsi_overbought,
            "confluence_required": config.bb_confluence_required,
        }
    return {
        "signal_source": "technical",
        "ema_fast": config.technical_ema_fast,
        "ema_slow": config.technical_ema_slow,
        "rsi_period": config.technical_rsi_period,
        "rsi_oversold": config.technical_rsi_oversold,
        "rsi_overbought": config.technical_rsi_overbought,
        "stop_loss_pct": config.exit_stop_loss_pct,
        "take_profit_pct": config.exit_take_profit_pct,
        "max_hold_hours": config.exit_max_hold_hours,
        "confluence_required": config.technical_confluence_required,
    }


class ReplayEngine:

    async def run(
        self,
        candles: list[Candle],
        config: BotConfig,
        symbol: str = "BTC/GBP",
    ) -> ReplayResults:
        if len(candles) < _LOOKBACK + 10:
            raise ValueError(
                f"Insufficient candles: need >{_LOOKBACK + 10}, got {len(candles)}"
            )

        clock = SimulationClock(candles[0].timestamp)
        db = init_db(db_path=Path(":memory:"))

        fetcher = BacktestDataFetcher(candles, symbol)
        exchange = PaperExchange(config, clock)
        portfolio = PortfolioManager(config, clock)
        position_tracker = PositionTracker(db, clock)
        pnl_calc = PnLCalculator()
        cgt_tracker = CGTTracker(db, clock)
        risk = RiskManager(config, clock=clock)

        # Build correct signal source based on config.signal_source
        signal_source = _build_signal_source(config, clock, fetcher)

        log.info(
            f"Replay: {symbol} {len(candles)} candles "
            f"({candles[0].timestamp.date()} → {candles[-1].timestamp.date()}) "
            f"strategy={config.signal_source}"
        )

        starting_balance = exchange.balance
        trades: list[TradeRecord] = []
        equity_curve: list[tuple[datetime, float]] = []
        signal_by_position: dict[str, TradeSignal] = {}

        for i in range(_LOOKBACK, len(candles)):
            candle = candles[i]
            clock.set(candle.timestamp)
            fetcher.advance(i + 1)

            exchange.set_mock_price(symbol, candle.close)
            tickers = await fetcher.get_tickers([symbol])
            ticker = tickers.get(symbol)
            position_tracker.update_prices({symbol: candle.close})

            exits = position_tracker.check_exits({symbol: candle.close}, [])
            for position, reason in exits:
                result = await exchange.place_market_sell(symbol, position.quantity)
                if result.status != "filled":
                    continue
                closed = position_tracker.close_position(
                    position.position_id, result.price_gbp, reason
                )
                portfolio.on_position_closed(closed)
                net_proceeds = round(result.executed_size_gbp - result.fee_gbp, 4)
                cgt_tracker.record_disposal(
                    asset=symbol.split("/")[0],
                    quantity=position.quantity,
                    proceeds_gbp=net_proceeds,
                    trade_id=result.order_id,
                    timestamp=candle.timestamp,
                )
                original_signal = signal_by_position.get(position.position_id)
                trades.append(TradeRecord(
                    symbol=symbol, side="sell",
                    entry_price=position.average_entry_gbp,
                    exit_price=result.price_gbp,
                    quantity=position.quantity,
                    size_gbp=result.executed_size_gbp,
                    entry_time=position.opened_at,
                    exit_time=candle.timestamp,
                    exit_reason=reason,
                    realised_pnl_gbp=closed.realised_pnl_gbp,
                    fee_gbp=result.fee_gbp,
                    signal_confidence=original_signal.confidence if original_signal else 0.0,
                    signal_reason=original_signal.reason if original_signal else "",
                ))

            signals = await signal_source.get_signals()

            for signal in signals:
                if signal.side != "buy":
                    continue
                risk_decision = risk.evaluate(
                    signal=signal, portfolio=portfolio,
                    ticker=ticker, position_tracker=position_tracker,
                )
                if not risk_decision.allowed:
                    continue
                result = await exchange.place_market_buy(
                    symbol, risk_decision.adjusted_size_gbp
                )
                if result.status != "filled":
                    continue
                risk.record_trade()
                portfolio.on_trade_executed(result)

                stop_loss_pct = config.exit_stop_loss_pct
                if (
                    config.technical_atr_stop_enabled
                    and signal.observed_price
                    and signal.observed_price > 0
                    and "atr" in signal.metadata
                ):
                    atr_val = signal.metadata["atr"]
                    atr_stop = (atr_val * config.technical_atr_stop_multiplier) / signal.observed_price
                    stop_loss_pct = min(atr_stop, config.exit_stop_loss_pct)

                exit_cfg = ExitConfig(
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=config.exit_take_profit_pct,
                    trailing_stop_pct=config.exit_trailing_stop_pct,
                    trailing_arm_pct=config.exit_trailing_arm_pct,
                    max_hold_hours=config.exit_max_hold_hours,
                )
                position = position_tracker.open_position(result, signal, exit_cfg)
                cost_gbp = round(result.executed_size_gbp + result.fee_gbp, 4)
                cgt_tracker.record_acquisition(
                    asset=symbol.split("/")[0],
                    quantity=result.quantity,
                    cost_gbp=cost_gbp,
                    trade_id=result.order_id,
                    timestamp=candle.timestamp,
                )
                signal_by_position[position.position_id] = signal

            open_positions = position_tracker.get_open_positions()
            open_value = sum(p.quantity * candle.close for p in open_positions)
            equity = round(exchange.balance + open_value, 2)
            equity_curve.append((candle.timestamp, equity))

        for position in position_tracker.get_open_positions():
            result = await exchange.place_market_sell(symbol, position.quantity)
            if result.status == "filled":
                closed = position_tracker.close_position(
                    position.position_id, result.price_gbp, "backtest_end"
                )
                portfolio.on_position_closed(closed)
                original_signal = signal_by_position.get(position.position_id)
                trades.append(TradeRecord(
                    symbol=symbol, side="sell",
                    entry_price=position.average_entry_gbp,
                    exit_price=result.price_gbp,
                    quantity=position.quantity,
                    size_gbp=result.executed_size_gbp,
                    entry_time=position.opened_at,
                    exit_time=candles[-1].timestamp,
                    exit_reason="backtest_end",
                    realised_pnl_gbp=closed.realised_pnl_gbp,
                    fee_gbp=result.fee_gbp,
                    signal_confidence=original_signal.confidence if original_signal else 0.0,
                    signal_reason=original_signal.reason if original_signal else "",
                ))

        cgt_summary = cgt_tracker.get_cgt_summary()

        results = ReplayResults(
            symbol=symbol,
            timeframe=config.technical_candle_interval,
            start_date=candles[_LOOKBACK].timestamp,
            end_date=candles[-1].timestamp,
            candle_count=len(candles) - _LOOKBACK,
            starting_balance_gbp=starting_balance,
            ending_balance_gbp=equity_curve[-1][1] if equity_curve else starting_balance,
            trades=trades,
            equity_curve=equity_curve,
            cgt_gains_gbp=cgt_summary.total_gains_gbp,
            cgt_losses_gbp=cgt_summary.total_losses_gbp,
            cgt_net_gbp=cgt_summary.net_gain_gbp,
            cgt_disposals=cgt_summary.disposal_count,
            config_params=_build_config_params_snapshot(config),
        )

        log.info(
            f"Replay complete: {len(trades)} trades, "
            f"final equity=£{results.ending_balance_gbp:.2f}"
        )
        db.close()
        return results