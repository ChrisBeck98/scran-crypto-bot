"""
Individual risk rule functions — Phase 2.

Each rule is a pure function returning (allowed: bool, reason: str), or for
rules that can reduce size: (allowed: bool, adjusted_size: float, reason: str).

Rules are stateless — all context is passed in. This makes them trivially
testable without any mocking.
"""

from __future__ import annotations


def check_kill_switch(kill_switch: bool) -> tuple[bool, str]:
    """
    Reject all trades if the kill switch is active.

    The kill switch is a hard stop — it overrides everything else.
    Set KILL_SWITCH=true in .env to halt trading immediately.
    """
    if kill_switch:
        return False, "Kill switch is active — all trading halted"
    return True, ""


def check_daily_loss_limit(
    daily_pnl_gbp: float,
    total_gbp: float,
    max_daily_loss_pct: float,
) -> tuple[bool, str]:
    """
    Reject if today's realised losses have breached the daily loss limit.

    daily_pnl_gbp is negative when there are losses. The limit is expressed
    as a fraction of total portfolio value, e.g. 0.05 = stop trading after
    losing 5% of the portfolio in a single day.
    """
    if total_gbp <= 0:
        return False, "Portfolio value is zero or negative"

    loss_pct = -daily_pnl_gbp / total_gbp   # positive when losing
    limit_gbp = round(total_gbp * max_daily_loss_pct, 2)

    if daily_pnl_gbp < 0 and loss_pct >= max_daily_loss_pct:
        return (
            False,
            f"Daily loss limit reached: lost £{-daily_pnl_gbp:.2f} "
            f"({loss_pct*100:.1f}% of portfolio, limit={max_daily_loss_pct*100:.0f}%, "
            f"cap=£{limit_gbp:.2f})",
        )
    return True, ""


def check_price_staleness(
    price_age_seconds: float,
    max_staleness_seconds: int,
) -> tuple[bool, str]:
    """
    Reject if the price data is older than max_staleness_seconds.

    Stale prices could cause the bot to trade on outdated information,
    especially during exchange outages or network issues.
    """
    if price_age_seconds > max_staleness_seconds:
        return (
            False,
            f"Price data is stale: {price_age_seconds:.0f}s old "
            f"(max={max_staleness_seconds}s)",
        )
    return True, ""


def check_symbol_allowlist(symbol: str, allowed_symbols: list[str]) -> tuple[bool, str]:
    """
    Reject if the symbol is not in the configured allowlist.

    Prevents trading a symbol added to a signal source but not explicitly
    approved in config.
    """
    if symbol not in allowed_symbols:
        return False, f"Symbol {symbol} not in allowlist {allowed_symbols}"
    return True, ""


def check_asset_exposure(
    current_exposure_gbp: float,
    trade_size_gbp: float,
    total_gbp: float,
    max_exposure_pct: float,
    min_trade_gbp: float,
) -> tuple[bool, float, str]:
    """
    Reject or reduce size if adding this trade would breach the per-asset cap.

    If the full size fits within the cap headroom: pass unchanged.
    If it exceeds the headroom: reduce to headroom.
    If headroom < min_trade_gbp: reject entirely.

    Returns: (allowed, adjusted_size_gbp, reason)
    """
    max_exposure_gbp = round(total_gbp * max_exposure_pct, 2)
    headroom_gbp = round(max_exposure_gbp - current_exposure_gbp, 2)

    if headroom_gbp <= 0:
        return (
            False,
            0.0,
            f"Asset exposure cap reached: £{current_exposure_gbp:.2f} deployed "
            f"(cap=£{max_exposure_gbp:.2f}, {max_exposure_pct*100:.0f}% of portfolio)",
        )

    if trade_size_gbp <= headroom_gbp:
        return True, trade_size_gbp, ""

    adjusted = round(headroom_gbp, 2)
    if adjusted < min_trade_gbp:
        return (
            False,
            0.0,
            f"Asset exposure headroom £{adjusted:.2f} is below minimum "
            f"£{min_trade_gbp:.2f} — skipping",
        )

    return (
        True,
        adjusted,
        f"Trade reduced £{trade_size_gbp:.2f}→£{adjusted:.2f} to stay within "
        f"asset exposure cap ({max_exposure_pct*100:.0f}%)",
    )


def check_portfolio_exposure(
    core_deployed_gbp: float,
    trade_size_gbp: float,
    core_allocated_gbp: float,
    min_trade_gbp: float,
) -> tuple[bool, float, str]:
    """
    Reject or reduce size if this trade would exceed the core bucket.

    Ensures total deployed capital never exceeds the core allocation even
    if upstream size calculations allowed more.

    Returns: (allowed, adjusted_size_gbp, reason)
    """
    core_available = round(core_allocated_gbp - core_deployed_gbp, 2)

    if core_available <= 0:
        return (
            False,
            0.0,
            f"Core bucket fully deployed: £{core_deployed_gbp:.2f} of "
            f"£{core_allocated_gbp:.2f} in use",
        )

    if trade_size_gbp <= core_available:
        return True, trade_size_gbp, ""

    adjusted = round(core_available, 2)
    if adjusted < min_trade_gbp:
        return (
            False,
            0.0,
            f"Core available £{adjusted:.2f} is below minimum £{min_trade_gbp:.2f}",
        )

    return (
        True,
        adjusted,
        f"Trade reduced £{trade_size_gbp:.2f}→£{adjusted:.2f} to stay within core allocation",
    )


def check_pump_filter(
    price_change_24h_pct: float,
    max_pump_pct: float,
) -> tuple[bool, str]:
    """
    Reject buys if the 24h price move is above the pump threshold.

    Extreme upward moves suggest manipulation or FOMO pumps. Only applied
    to buy signals — sells are unaffected.
    """
    if price_change_24h_pct >= max_pump_pct:
        return (
            False,
            f"24h pump too extreme: +{price_change_24h_pct:.1f}% "
            f"(threshold={max_pump_pct:.0f}%)",
        )
    return True, ""


def check_min_trade_size(
    trade_size_gbp: float,
    min_trade_gbp: float,
) -> tuple[bool, str]:
    """
    Reject if the final trade size is below the exchange minimum.

    Last-resort check after all reductions — catches anything that slipped
    through with a size too small to fill.
    """
    if trade_size_gbp < min_trade_gbp:
        return (
            False,
            f"Trade size £{trade_size_gbp:.2f} below minimum £{min_trade_gbp:.2f}",
        )
    return True, ""


def check_max_trade_size(
    trade_size_gbp: float,
    max_trade_gbp: float,
) -> tuple[bool, float, str]:
    """
    Hard cap the trade size at the per-trade maximum.

    Acts as a backstop — the position sizer should normally handle this,
    but this rule ensures the cap is never exceeded regardless.

    Returns: (allowed, adjusted_size_gbp, reason)
    """
    if trade_size_gbp <= max_trade_gbp:
        return True, trade_size_gbp, ""
    return (
        True,
        max_trade_gbp,
        f"Trade capped at £{max_trade_gbp:.2f} (was £{trade_size_gbp:.2f})",
    )


def check_max_trades_per_day(
    trades_today: int,
    max_trades_per_day: int,
) -> tuple[bool, str]:
    """
    Reject if the daily trade count limit has been reached.

    Prevents runaway trading from signal bugs or unexpected loops.
    """
    if trades_today >= max_trades_per_day:
        return (
            False,
            f"Daily trade limit: {trades_today}/{max_trades_per_day} trades today",
        )
    return True, ""
