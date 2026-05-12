"""
Backtest reporter — Phase 8.

Takes a ReplayResults object and computes all metrics, then formats a
human-readable report for console output and file saving.
"""

from __future__ import annotations

import math
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.backtesting.replay_engine import ReplayResults, TradeRecord

log = logging.getLogger(__name__)

_RESULTS_DIR = Path("data/backtest_results")
_HOURS_PER_YEAR = 8_760.0
_RISK_FREE_RATE = 0.0


class BacktestReporter:

    def generate(
        self,
        results: ReplayResults,
        buy_and_hold_return_pct: float | None = None,
        save_to_file: bool = True,
    ) -> str:
        self._compute_metrics(results)
        report = self._format_report(results, buy_and_hold_return_pct)
        if save_to_file:
            self._save(report, results)
        return report

    # ---------------------------------------------------------------------- #
    # Metric computation
    # ---------------------------------------------------------------------- #

    def _compute_metrics(self, r: ReplayResults) -> None:
        closed = [t for t in r.trades if t.exit_reason is not None]

        r.total_return_pct = round(
            (r.ending_balance_gbp - r.starting_balance_gbp)
            / r.starting_balance_gbp * 100, 2,
        )

        duration_hours = (r.end_date - r.start_date).total_seconds() / 3600
        if duration_hours > 0:
            years = duration_hours / _HOURS_PER_YEAR
            ratio = r.ending_balance_gbp / r.starting_balance_gbp
            if ratio > 0 and years > 0:
                r.annualised_return_pct = round((ratio ** (1 / years) - 1) * 100, 2)
            else:
                r.annualised_return_pct = 0.0
        else:
            r.annualised_return_pct = 0.0

        wins = [t for t in closed if t.realised_pnl_gbp > 0]
        r.win_rate_pct = round(len(wins) / len(closed) * 100, 1) if closed else 0.0

        hold_times = []
        for t in closed:
            if t.entry_time and t.exit_time:
                hold_times.append((t.exit_time - t.entry_time).total_seconds() / 3600)
        r.avg_hold_hours = round(sum(hold_times) / len(hold_times), 1) if hold_times else 0.0

        r.total_fees_gbp = round(sum(t.fee_gbp for t in r.trades), 4)

        gross_wins = sum(t.realised_pnl_gbp for t in closed if t.realised_pnl_gbp > 0)
        gross_losses = abs(sum(t.realised_pnl_gbp for t in closed if t.realised_pnl_gbp < 0))
        r.profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 0 else float("inf")

        r.max_drawdown_pct = self._max_drawdown(r.equity_curve)
        r.sharpe_ratio = self._sharpe(r.equity_curve)

    def _max_drawdown(self, equity_curve: list[tuple[datetime, float]]) -> float:
        if len(equity_curve) < 2:
            return 0.0
        peak = equity_curve[0][1]
        max_dd = 0.0
        for _, equity in equity_curve:
            if equity > peak:
                peak = equity
            if peak > 0:
                dd = (peak - equity) / peak * 100
                max_dd = max(max_dd, dd)
        return round(max_dd, 2)

    def _sharpe(self, equity_curve: list[tuple[datetime, float]]) -> float:
        if len(equity_curve) < 2:
            return 0.0
        returns = []
        for i in range(1, len(equity_curve)):
            prev = equity_curve[i - 1][1]
            curr = equity_curve[i][1]
            if prev > 0:
                returns.append((curr - prev) / prev)
        if len(returns) < 2:
            return 0.0
        n = len(returns)
        mean_r = sum(returns) / n
        variance = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
        std_r = math.sqrt(variance) if variance > 0 else 0.0
        if std_r == 0:
            return 0.0
        sharpe = (mean_r - _RISK_FREE_RATE / _HOURS_PER_YEAR) / std_r
        return round(sharpe * math.sqrt(_HOURS_PER_YEAR), 2)

    # ---------------------------------------------------------------------- #
    # Report formatting
    # ---------------------------------------------------------------------- #

    def _format_params_section(self, p: dict) -> list[str]:
        """Format the PARAMETERS section based on which strategy was used."""
        strategy = p.get("signal_source", "technical")
        lines = []
        if strategy == "bollinger":
            lines += [
                "PARAMETERS",
                f"  Strategy:       Bollinger Bands",
                f"  BB period:      {p.get('bb_period')}",
                f"  BB std dev:     {p.get('bb_std_dev')}",
                f"  RSI period:     {p.get('rsi_period')}",
                f"  RSI oversold:   {p.get('rsi_oversold')}",
                f"  RSI overbought: {p.get('rsi_overbought')}",
                f"  Stop loss:      {p.get('stop_loss_pct', 0)*100:.1f}%",
                f"  Take profit:    {p.get('take_profit_pct', 0)*100:.1f}%",
                f"  Max hold:       {p.get('max_hold_hours')}h",
                f"  Confluence:     {p.get('confluence_required')}",
            ]
        else:
            lines += [
                "PARAMETERS",
                f"  Strategy:       Technical (EMA/RSI)",
                f"  EMA fast/slow:  {p.get('ema_fast')}/{p.get('ema_slow')}",
                f"  RSI period:     {p.get('rsi_period')}",
                f"  RSI oversold:   {p.get('rsi_oversold')}",
                f"  RSI overbought: {p.get('rsi_overbought')}",
                f"  Stop loss:      {p.get('stop_loss_pct', 0)*100:.1f}%",
                f"  Take profit:    {p.get('take_profit_pct', 0)*100:.1f}%",
                f"  Max hold:       {p.get('max_hold_hours')}h",
                f"  Confluence:     {p.get('confluence_required')}",
            ]
        return lines

    def _format_report(self, r: ReplayResults, bah_return_pct: float | None) -> str:
        closed = [t for t in r.trades if t.exit_reason is not None]
        wins = [t for t in closed if t.realised_pnl_gbp > 0]
        losses = [t for t in closed if t.realised_pnl_gbp <= 0]

        lines = [
            "=" * 65,
            f"  BACKTEST REPORT — {r.symbol}",
            "=" * 65,
            "",
            "PERIOD",
            f"  Start:          {r.start_date.strftime('%Y-%m-%d %H:%M UTC')}",
            f"  End:            {r.end_date.strftime('%Y-%m-%d %H:%M UTC')}",
            f"  Candles:        {r.candle_count:,} ({r.timeframe})",
            f"  Duration:       {(r.end_date - r.start_date).days} days",
            "",
        ]

        lines += self._format_params_section(r.config_params)
        lines += [
            "",
            "PERFORMANCE",
            f"  Starting balance:   £{r.starting_balance_gbp:,.2f}",
            f"  Ending balance:     £{r.ending_balance_gbp:,.2f}",
            f"  Total return:       {r.total_return_pct:+.2f}%",
            f"  Annualised return:  {r.annualised_return_pct:+.2f}%",
        ]

        if bah_return_pct is not None:
            outperformance = (r.total_return_pct or 0) - bah_return_pct
            lines.append(
                f"  Buy & hold:         {bah_return_pct:+.2f}%  "
                f"({'outperformed' if outperformance > 0 else 'underperformed'} "
                f"by {abs(outperformance):.2f}%)"
            )

        lines += [
            f"  Sharpe ratio:       {r.sharpe_ratio:.2f}",
            f"  Max drawdown:       -{r.max_drawdown_pct:.2f}%",
            f"  Profit factor:      {r.profit_factor:.2f}",
            "",
            "TRADES",
            f"  Total trades:       {len(closed)}",
            f"  Winning trades:     {len(wins)} ({r.win_rate_pct:.1f}%)",
            f"  Losing trades:      {len(losses)}",
            f"  Avg hold time:      {r.avg_hold_hours:.1f}h",
            f"  Total fees paid:    £{r.total_fees_gbp:.4f}",
        ]

        if wins:
            avg_win = sum(t.realised_pnl_gbp for t in wins) / len(wins)
            best = max(wins, key=lambda t: t.realised_pnl_gbp)
            lines += [
                f"  Avg winning trade:  £{avg_win:.4f}",
                f"  Best trade:         £{best.realised_pnl_gbp:.4f} "
                f"({best.symbol} {best.entry_time.strftime('%Y-%m-%d')})",
            ]

        if losses:
            avg_loss = sum(t.realised_pnl_gbp for t in losses) / len(losses)
            worst = min(losses, key=lambda t: t.realised_pnl_gbp)
            lines += [
                f"  Avg losing trade:   £{avg_loss:.4f}",
                f"  Worst trade:        £{worst.realised_pnl_gbp:.4f} "
                f"({worst.symbol} {worst.entry_time.strftime('%Y-%m-%d')})",
            ]

        if closed:
            reason_counts: dict[str, int] = {}
            for t in closed:
                k = t.exit_reason or "unknown"
                reason_counts[k] = reason_counts.get(k, 0) + 1
            lines += ["", "EXIT REASONS"]
            for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
                pct = count / len(closed) * 100
                lines.append(f"  {reason:<20} {count:>4} ({pct:.1f}%)")

        lines += [
            "",
            "CGT SUMMARY",
            f"  Total gains:        £{r.cgt_gains_gbp:.2f}",
            f"  Total losses:       £{r.cgt_losses_gbp:.2f}",
            f"  Net gain/loss:      £{r.cgt_net_gbp:+.2f}",
            f"  Disposals:          {r.cgt_disposals}",
            "",
            "=" * 65,
            f"  Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            "=" * 65,
        ]

        return "\n".join(lines)

    def _save(self, report: str, r: ReplayResults) -> None:
        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        p = r.config_params
        strategy = p.get("signal_source", "technical")

        if strategy == "bollinger":
            suffix = f"BB{p.get('bb_period')}-{p.get('bb_std_dev')}_RSI{p.get('rsi_oversold')}-{p.get('rsi_overbought')}"
        else:
            suffix = f"EMA{p.get('ema_fast')}-{p.get('ema_slow')}_RSI{p.get('rsi_oversold')}-{p.get('rsi_overbought')}"

        filename = (
            f"backtest_{r.symbol.replace('/', '-')}_"
            f"{r.start_date.strftime('%Y%m%d')}_"
            f"{r.end_date.strftime('%Y%m%d')}_"
            f"{suffix}.txt"
        )
        path = _RESULTS_DIR / filename
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        log.info(f"Report saved → {path}")