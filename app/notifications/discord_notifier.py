"""
Discord webhook notifier — Phase 5.

Sends rich embeds to a Discord channel via webhook on key bot events.
All methods are fire-and-forget with full error isolation — a notification
failure must never affect trading execution.

Embed colour scheme:
  Green  (0x00b894) — profitable trade, bot startup
  Red    (0xe17055) — losing trade, risk block, kill switch
  Orange (0xfdcb6e) — warning, position closed at break-even
  Blue   (0x0984e3) — daily summary, informational
  Purple (0x6c5ce7) — signal fired (informational, pre-trade)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import aiohttp

from app.config import BotConfig
from app.core.models import OrderResult, Position, RiskDecision, RiskEvent, TradeSignal

log = logging.getLogger(__name__)

# Discord embed colour constants
_GREEN  = 0x00b894
_RED    = 0xe17055
_ORANGE = 0xfdcb6e
_BLUE   = 0x0984e3
_PURPLE = 0x6c5ce7
_GREY   = 0x636e72

# Exit reason labels for human-readable messages
_EXIT_LABELS = {
    "stop_loss":      "🛑 Stop Loss",
    "take_profit":    "🎯 Take Profit",
    "trailing_stop":  "📉 Trailing Stop",
    "signal_reversal":"🔄 Signal Reversal",
    "max_hold_time":  "⏰ Max Hold Time",
}

# Side emoji
_SIDE_EMOJI = {"buy": "🟢", "sell": "🔴"}


class DiscordNotifier:
    """
    Sends rich embeds to Discord via webhook.

    Instantiate with BotConfig. All methods are async and swallow all
    exceptions — notifications are best-effort and must not block trading.

    If DISCORD_WEBHOOK_URL is empty, all methods are silent no-ops.
    """

    def __init__(self, config: BotConfig) -> None:
        self._url = config.discord_webhook_url.strip()
        self._mode = config.bot_mode
        self._enabled = bool(self._url)
        if not self._enabled:
            log.info("Discord notifications disabled (DISCORD_WEBHOOK_URL not set)")

    # ---------------------------------------------------------------------- #
    # Public notification methods
    # ---------------------------------------------------------------------- #

    async def send_startup(self, balance_gbp: float, mode: str) -> None:
        """Send a bot startup notification."""
        if not self._enabled:
            return
        mode_label = "📄 Paper" if mode == "paper" else "💰 Live"
        await self._send_embed(
            colour=_GREEN,
            title="🤖 Bot Started",
            description=f"Crypto trading bot is online in **{mode_label}** mode.",
            fields=[
                ("Starting Balance", f"£{balance_gbp:,.2f}", True),
                ("Mode", mode_label, True),
                ("Time", _utc_now_str(), True),
            ],
        )

    async def send_trade_fill(
        self,
        result: OrderResult,
        signal: TradeSignal,
        position_id: str,
    ) -> None:
        """
        Send a trade fill notification (buy side).

        Called immediately after a buy order is confirmed filled.
        """
        if not self._enabled:
            return

        emoji = _SIDE_EMOJI.get(result.side, "⚪")
        colour = _GREEN if result.side == "buy" else _RED
        title = f"{emoji} {result.side.upper()} Filled — {result.symbol}"

        await self._send_embed(
            colour=colour,
            title=title,
            fields=[
                ("Symbol", result.symbol, True),
                ("Side", result.side.upper(), True),
                ("Mode", result.mode.upper(), True),
                ("Quantity", f"{result.quantity:.6f}", True),
                ("Fill Price", f"£{result.price_gbp:,.2f}", True),
                ("Size", f"£{result.executed_size_gbp:.2f}", True),
                ("Fee", f"£{result.fee_gbp:.4f}", True),
                ("Slippage", f"£{result.slippage_gbp:.4f}", True),
                ("Signal", f"{signal.source} | conf={signal.confidence:.2f}", True),
                ("Reason", signal.reason[:100], False),
            ],
            footer=f"Position {position_id[:8]}",
        )

    async def send_position_closed(
        self,
        position: Position,
        result: OrderResult,
    ) -> None:
        """
        Send a position closed notification (sell side).

        Colour-coded by P&L: green = profit, red = loss, orange = break-even.
        """
        if not self._enabled:
            return

        pnl = position.realised_pnl_gbp
        if pnl > 0.01:
            colour = _GREEN
            pnl_str = f"✅ +£{pnl:.4f}"
        elif pnl < -0.01:
            colour = _RED
            pnl_str = f"❌ -£{abs(pnl):.4f}"
        else:
            colour = _ORANGE
            pnl_str = f"➖ £{pnl:.4f}"

        exit_label = _EXIT_LABELS.get(position.close_reason or "", position.close_reason or "Unknown")
        hold_hours = 0.0
        if position.closed_at and position.opened_at:
            hold_hours = (position.closed_at - position.opened_at).total_seconds() / 3600

        await self._send_embed(
            colour=colour,
            title=f"📤 Position Closed — {position.symbol}",
            fields=[
                ("Symbol", position.symbol, True),
                ("Exit Reason", exit_label, True),
                ("Mode", result.mode.upper(), True),
                ("Quantity", f"{position.quantity:.6f}", True),
                ("Entry Price", f"£{position.average_entry_gbp:,.2f}", True),
                ("Exit Price", f"£{result.price_gbp:,.2f}", True),
                ("Realised P&L", pnl_str, True),
                ("Hold Time", f"{hold_hours:.1f}h", True),
                ("Fee", f"£{result.fee_gbp:.4f}", True),
            ],
            footer=f"Position {position.position_id[:8]}",
        )

    async def send_risk_block(
        self,
        signal: TradeSignal,
        decision: RiskDecision,
    ) -> None:
        """
        Send a notification when the risk manager blocks a trade.

        Only sent for hard blocks (allowed=False), not size reductions.
        Throttled to avoid spam — only noteworthy blocks like kill switch,
        daily loss limit, and pump filter are sent.
        """
        if not self._enabled:
            return

        # Only notify on significant blocks, not routine ones like no price data
        _NOTIFY_REASONS = {
            "kill switch", "daily loss", "pump", "daily trade limit"
        }
        reason_lower = decision.reason.lower()
        if not any(r in reason_lower for r in _NOTIFY_REASONS):
            return

        await self._send_embed(
            colour=_RED,
            title=f"🚫 Trade Blocked — {signal.symbol}",
            fields=[
                ("Symbol", signal.symbol, True),
                ("Side", signal.side.upper(), True),
                ("Confidence", f"{signal.confidence:.2f}", True),
                ("Block Reason", decision.reason[:200], False),
            ],
        )

    async def send_daily_summary(self, state: dict) -> None:
        """
        Send the daily P&L summary.

        Called once per day at the first loop after midnight.
        Uses the bot_state.json structure directly.
        """
        if not self._enabled:
            return

        daily_pnl = state.get("daily_pnl_gbp", 0.0)
        all_time = state.get("all_time_pnl_gbp", 0.0)
        total = state.get("total_equity_gbp", 0.0)
        unrealised = state.get("unrealised_pnl_gbp", 0.0)
        open_positions = state.get("core", {}).get("open_positions", [])
        cgt = state.get("cgt_summary", {})

        pnl_emoji = "📈" if daily_pnl >= 0 else "📉"
        colour = _GREEN if daily_pnl >= 0 else _RED
        daily_str = f"+£{daily_pnl:.2f}" if daily_pnl >= 0 else f"-£{abs(daily_pnl):.2f}"

        positions_str = (
            "\n".join(
                f"• {p['symbol']} | P&L: £{p.get('unrealised_pnl_gbp', 0):.4f}"
                for p in open_positions
            )
            or "None"
        )

        await self._send_embed(
            colour=colour,
            title=f"{pnl_emoji} Daily Summary",
            description="End of day portfolio snapshot.",
            fields=[
                ("Daily P&L", daily_str, True),
                ("All-Time P&L", f"£{all_time:+.2f}", True),
                ("Total Equity", f"£{total:,.2f}", True),
                ("Unrealised", f"£{unrealised:+.2f}", True),
                ("Open Positions", str(len(open_positions)), True),
                ("CGT Net Gain", f"£{cgt.get('net_gain_gbp', 0):.2f}", True),
                ("Open Position Detail", positions_str, False),
            ],
            footer=f"Mode: {state.get('mode', 'unknown').upper()}",
        )

    async def send_price_update(self, tickers: dict) -> None:
        """
        Send a periodic price update embed.

        Not called every loop — only used if you want a manual price check.
        Kept for future use / manual trigger.
        """
        if not self._enabled:
            return

        lines = [
            f"**{symbol}**: £{t.last:,.2f} ({t.price_change_24h_pct:+.1f}%)"
            for symbol, t in tickers.items()
        ]
        await self._send_embed(
            colour=_BLUE,
            title="📊 Price Update",
            description="\n".join(lines),
        )

    # ---------------------------------------------------------------------- #
    # Core HTTP sender
    # ---------------------------------------------------------------------- #

    async def _send_embed(
        self,
        colour: int,
        title: str,
        description: str = "",
        fields: list[tuple[str, str, bool]] | None = None,
        footer: str = "",
    ) -> None:
        """
        POST a Discord embed to the webhook URL.

        Args:
            colour: Embed sidebar colour as integer (e.g. 0x00b894).
            title: Embed title.
            description: Optional body text above fields.
            fields: List of (name, value, inline) tuples.
            footer: Optional footer text.
        """
        embed: dict = {
            "title": title,
            "color": colour,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if description:
            embed["description"] = description
        if fields:
            embed["fields"] = [
                {"name": name, "value": str(value), "inline": inline}
                for name, value, inline in fields
            ]
        if footer:
            embed["footer"] = {"text": footer}

        payload = {"embeds": [embed]}

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self._url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status not in (200, 204):
                        text = await resp.text()
                        log.warning(
                            f"Discord webhook returned {resp.status}: {text[:200]}"
                        )
                    else:
                        log.debug(f"Discord notification sent: {title}")
        except aiohttp.ClientError as e:
            log.warning(f"Discord notification failed (network): {e}")
        except Exception as e:
            log.warning(f"Discord notification failed: {e}")


def _utc_now_str() -> str:
    """Return current UTC time as a readable string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
