"""
Dynamic profit booking — reversal detection before SL on open trades.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from candle_patterns import is_bearish_reversal, is_bullish_reversal


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    if row is None or len(row) == 0:
        return default
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _b(row: pd.Series, key: str) -> bool:
    if row is None or len(row) == 0:
        return False
    v = row.get(key, False)
    return bool(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else False


def _clamp(x: float) -> float:
    return max(0.0, min(100.0, x))


def _bar_absorption(row: pd.Series) -> bool:
    """High volume, small body — absorption at level."""
    if row is None or len(row) == 0:
        return False
    o, h, l, c = _f(row, "open"), _f(row, "high"), _f(row, "low"), _f(row, "close")
    rng = max(h - l, 1e-9)
    body = abs(c - o) / rng
    return _f(row, "volume_ratio", 1) >= 1.35 and body <= 0.38


def _rsi_divergence_risk(side: str, closed_row: pd.Series, active: dict) -> bool:
    """Simplified divergence: open SELL profitable but RSI recovering from oversold."""
    if closed_row is None or len(closed_row) == 0:
        return False
    rsi = _f(closed_row, "rsi", 50)
    entry_rsi = float(active.get("entry_rsi", rsi) or rsi)
    if side == "SELL":
        return rsi > entry_rsi + 4 and rsi < config.RSI_OVERBOUGHT
    return rsi < entry_rsi - 4 and rsi > config.RSI_OVERSOLD


def _collect_confirmations(
    side: str,
    active: dict,
    monitor: dict,
    live_price: float,
    smart_money: dict,
) -> tuple[list[str], list[str]]:
    """Return (confirmation_keys, human_reason_lines) for reversal against open trade."""
    keys: list[str] = []
    lines: list[str] = []

    structure = monitor.get("structure") or {}
    closed_row = monitor.get("closed_row")
    forming_row = monitor.get("forming_row")
    candle = monitor.get("forming_candle") or monitor.get("candle") or {}
    bull = float(monitor.get("bull_score", 0))
    bear = float(monitor.get("bear_score", 0))

    entry_state = (active.get("entry_market_state") or "").lower()
    cur_state = (structure.get("market_state") or "").lower()
    if entry_state and cur_state and entry_state != cur_state:
        keys.append("structure_shift")
        lines.append("structure shift vs entry")

    if side == "SELL":
        if bull > bear + 6:
            keys.append("momentum_flip")
            lines.append("bullish momentum reclaim")
        if _b(closed_row, "structure_bullish") or cur_state.startswith("trend_continuation_bull"):
            if "structure_shift" not in keys:
                keys.append("structure_shift")
            lines.append("bullish structure building")
    else:
        if bear > bull + 6:
            keys.append("momentum_flip")
            lines.append("bearish momentum flip")
        if _b(closed_row, "structure_bearish") or cur_state.startswith("trend_continuation_bear"):
            if "structure_shift" not in keys:
                keys.append("structure_shift")
            lines.append("bearish structure building")

    vol_closed = _f(closed_row, "volume_ratio", 1) if closed_row is not None else 1
    vol_form = _f(forming_row, "volume_ratio", 1) if forming_row is not None else vol_closed
    if max(vol_closed, vol_form) >= config.VOLUME_SPIKE_MULTIPLIER:
        keys.append("volume_spike")
        lines.append("strong reversal volume spike")

    if side == "SELL":
        if candle.get("confirms_buy") or is_bullish_reversal(closed_row) or (
            forming_row is not None and is_bullish_reversal(forming_row)
        ):
            keys.append("reversal_candle")
            lines.append("bullish engulfing / reversal candle")
        ema = _f(closed_row, "ema_fast", live_price)
        ema200 = _f(closed_row, "ema_200", ema)
        if live_price > ema * 1.001:
            keys.append("ema_reclaim")
            lines.append("bullish EMA reclaim")
        if live_price > ema200 * 1.0005:
            lines.append("price reclaiming EMA200")
    else:
        if candle.get("confirms_sell") or is_bearish_reversal(closed_row) or (
            forming_row is not None and is_bearish_reversal(forming_row)
        ):
            keys.append("reversal_candle")
            lines.append("bearish engulfing / reversal candle")
        ema = _f(closed_row, "ema_fast", live_price)
        if live_price < ema * 0.999:
            keys.append("ema_reclaim")
            lines.append("bearish EMA loss")

    trap = candle.get("fake_trap_type") or ""
    sweep_done = smart_money.get("liquidity_sweep_risk_pct", 0) >= 55 and (
        smart_money.get("market_maker_trap") == "Detected" or trap
    )
    if sweep_done or (trap in ("bear_trap", "shorts_trap") and side == "SELL"):
        keys.append("liquidity_completion")
        lines.append("liquidity sweep / stop hunt completed")
    if trap in ("bull_trap", "longs_trap") and side == "BUY":
        if "liquidity_completion" not in keys:
            keys.append("liquidity_completion")
            lines.append("liquidity sweep against longs")

    rsi = _f(closed_row, "rsi", 50)
    if side == "SELL" and rsi < config.RSI_OVERSOLD + 8:
        keys.append("trend_exhaustion")
        lines.append("downtrend exhaustion / bounce risk")
    if side == "BUY" and rsi > config.RSI_OVERBOUGHT - 8:
        keys.append("trend_exhaustion")
        lines.append("uptrend exhaustion / pullback risk")

    if _rsi_divergence_risk(side, closed_row, active):
        keys.append("rsi_divergence")
        lines.append("RSI divergence vs trade direction")

    if _bar_absorption(closed_row) or (forming_row is not None and _bar_absorption(forming_row)):
        keys.append("absorption")
        lines.append("volume absorption at key level")

    if closed_row is not None and len(closed_row):
        macd_hist = _f(closed_row, "macd_hist", 0)
        if side == "SELL" and macd_hist > 0:
            keys.append("momentum_flip")
            lines.append("MACD histogram turning bullish")
        if side == "BUY" and macd_hist < 0:
            keys.append("momentum_flip")
            lines.append("MACD histogram turning bearish")

    ob_bear_hi = smart_money.get("order_block_bear_high")
    ob_bull_lo = smart_money.get("order_block_bull_low")
    if side == "SELL" and ob_bull_lo and live_price >= float(ob_bull_lo) * 0.999:
        keys.append("order_block_reclaim")
        lines.append("bullish order block reclaim")
    if side == "BUY" and ob_bear_hi and live_price <= float(ob_bear_hi) * 1.001:
        keys.append("order_block_reclaim")
        lines.append("bearish order block reclaim")

    if candle.get("fake_breakout") or trap:
        keys.append("fake_breakout_reversal")
        lines.append("fake breakout reversal risk")

    if side == "SELL" and smart_money.get("institutional_bias") == "Bullish":
        if "momentum_flip" not in keys:
            keys.append("momentum_flip")
        lines.append("institutional bias turning bullish")
    if side == "BUY" and smart_money.get("institutional_bias") == "Bearish":
        if "momentum_flip" not in keys:
            keys.append("momentum_flip")
        lines.append("institutional bias turning bearish")

    if side == "SELL" and bear < 52:
        lines.append("bearish momentum fading")
    if side == "BUY" and bull < 52:
        lines.append("bullish momentum fading")

    if smart_money.get("retail_trap_probability") == "High" and side == "SELL":
        lines.append("possible short squeeze setup")
    if smart_money.get("momentum_trap"):
        lines.append("momentum trap vs open position")

    seen: set[str] = set()
    ukeys: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            ukeys.append(k)
    return ukeys, lines[:10]


def evaluate_profit_exit(
    active: dict,
    live_price: float,
    monitor: dict,
) -> dict[str, Any]:
    """Continuous trade management for open positions."""
    side = active.get("side", "BUY")
    pnl = float(active.get("current_pnl_points", 0) or 0)
    smart_money = monitor.get("smart_money") or {}
    bull = float(monitor.get("bull_score", 0))
    bear = float(monitor.get("bear_score", 0))

    base_reversal = float(
        (monitor.get("research") or {}).get("reversal_risk_pct")
        or (monitor.get("research") or {}).get("reversal_probability")
        or 28
    )

    conf_keys, conf_lines = _collect_confirmations(side, active, monitor, live_price, smart_money)
    n_conf = len(conf_keys)

    reversal_prob = base_reversal * 0.32
    reversal_prob += n_conf * 12.5
    if pnl >= config.EXIT_MIN_PROFIT_POINTS:
        reversal_prob += 12
    if pnl >= 300:
        reversal_prob += 10
    if pnl >= 500:
        reversal_prob += 8
    if n_conf >= config.EXIT_MIN_CONFIRMATIONS and pnl >= config.EXIT_MIN_PROFIT_POINTS:
        reversal_prob += 14
    if smart_money.get("institutional_bias") == ("Bullish" if side == "SELL" else "Bearish"):
        reversal_prob += 14
    if smart_money.get("market_maker_trap") == "Detected":
        reversal_prob += 9
    if smart_money.get("momentum_trap"):
        reversal_prob += 7
    reversal_prob = _clamp(reversal_prob)

    min_profit = config.EXIT_MIN_PROFIT_POINTS
    min_rev = config.EXIT_REVERSAL_THRESHOLD_PCT
    min_conf = config.EXIT_MIN_CONFIRMATIONS

    profitable = pnl >= min_profit
    alert_ready = profitable and reversal_prob >= min_rev and n_conf >= min_conf

    if reversal_prob >= min_rev and profitable:
        trade_health = "exit_risk"
        health_label = "Exit Risk"
        health_emoji = "🔴"
    elif reversal_prob >= 58 or n_conf >= 2:
        trade_health = "weakening"
        health_label = "Weakening"
        health_emoji = "🟡"
    else:
        trade_health = "strong"
        health_label = "Strong"
        health_emoji = "🟢"

    if side == "SELL":
        momentum = "Weakening" if bull > bear else "Strengthening"
    else:
        momentum = "Weakening" if bear > bull else "Strengthening"

    profit_protection = (
        "Recommended" if alert_ready else ("Watch" if profitable and n_conf >= 2 else "Not needed")
    )

    liquidity_notes = list(smart_money.get("liquidity_context") or [])[:4]

    telegram_payload = None
    if alert_ready:
        telegram_payload = {
            "side": side,
            "action": active.get("action", side),
            "current_profit_points": pnl,
            "reversal_probability_pct": round(reversal_prob, 1),
            "confirmations": conf_lines[:6],
            "recommendation": "Partial / full profit booking suggested.",
        }

    return {
        "reversal_probability_pct": round(reversal_prob, 1),
        "confirmation_count": n_conf,
        "confirmations": conf_keys,
        "confirmation_labels": conf_lines,
        "trade_health": trade_health,
        "trade_health_label": health_label,
        "trade_health_emoji": health_emoji,
        "profit_protection": profit_protection,
        "momentum_status": momentum,
        "liquidity_context": liquidity_notes,
        "alert_ready": alert_ready,
        "should_alert": alert_ready,
        "telegram_payload": telegram_payload,
        "current_pnl_points": pnl,
    }
