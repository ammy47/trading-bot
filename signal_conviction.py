"""
Signal Conviction — institutional hold logic after entry.

Weak next candle alone must NOT invalidate.
Requires structural / level / reversal evidence before closing a live signal.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

import config


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def minutes_since_entry(active: dict) -> float:
    """Public helper — minutes since signal was created."""
    created = active.get("signal_created_at") or active.get("entry_candle_time", "")
    dt = _parse_ts(str(created))
    if not dt:
        return 999.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).total_seconds() / 60.0


def _minutes_since_entry(active: dict) -> float:
    return minutes_since_entry(active)


def _f(row: pd.Series | None, key: str, default: float = 0.0) -> float:
    if row is None or not len(row):
        return default
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _reclaim_still_valid(active: dict, monitor: dict) -> tuple[bool, str]:
    side = active.get("side", "BUY")
    entry = float(active.get("entry", 0) or 0)
    closed = monitor.get("closed_row")
    structure = monitor.get("structure") or {}
    live_price = float(monitor.get("live_price", 0) or 0)
    price = live_price or _f(closed, "close")

    if side == "BUY":
        ema20 = _f(closed, "ema_fast")
        support = _f(closed, "support")
        floor = max(support * 0.998, ema20 * 0.996) if support > 0 else ema20 * 0.996
        if price >= floor and _f(closed, "close") >= entry * 0.998:
            return True, "Bull reclaim / support intact"
        return False, "Reclaim failed — below support/EMA"
    ema20 = _f(closed, "ema_fast")
    resistance = _f(closed, "resistance")
    ceiling = min(resistance * 1.002, ema20 * 1.004) if resistance > 0 else ema20 * 1.004
    if price <= ceiling and _f(closed, "close") <= entry * 1.002:
        return True, "Bear reclaim / resistance intact"
    return False, "Reclaim failed — above resistance/EMA"


def _htf_supports_side(side: str, monitor: dict) -> tuple[bool, str]:
    research = monitor.get("research") or {}
    mtf = research.get("multi_timeframe") or monitor.get("mtf") or {}
    if side == "BUY":
        if mtf.get("conflict_bull") or mtf.get("conflict_15m_vs_1h_bull"):
            return False, "HTF conflict vs long"
        if mtf.get("align_bull") or mtf.get("macro_bias") == "bull":
            return True, "HTF bullish alignment"
    else:
        if mtf.get("conflict_bear") or mtf.get("conflict_15m_vs_1h_bear"):
            return False, "HTF conflict vs short"
        if mtf.get("align_bear") or mtf.get("macro_bias") == "bear":
            return True, "HTF bearish alignment"
    return True, "HTF neutral — no block"


def _memory_supports_side(side: str, monitor: dict, live_price: float) -> tuple[bool, str]:
    research = monitor.get("research") or {}
    mem = research.get("market_memory") or monitor.get("market_memory") or {}
    zones = mem.get("major_zones") or mem.get("zones") or []
    if not zones or not live_price:
        return True, "No memory conflict"
    tol = getattr(config, "MEMORY_ZONE_TOLERANCE_PCT", 0.35) / 100
    for z in zones[:8]:
        p = float(z.get("price", 0) or 0)
        if p <= 0:
            continue
        kind = (z.get("type") or z.get("zone_type") or "").lower()
        if side == "BUY" and "resist" in kind and abs(live_price - p) / p <= tol:
            return False, f"Memory resistance ${p:,.0f}"
        if side == "SELL" and "support" in kind and abs(live_price - p) / p <= tol:
            return False, f"Memory support ${p:,.0f}"
    return True, "Memory clear"


def _confirmed_reversal(active: dict, monitor: dict) -> tuple[bool, list[str]]:
    """Top/bottom reversal intelligence — not single-candle noise."""
    side = active.get("side", "BUY")
    closed = monitor.get("closed_row")
    candle = monitor.get("candle") or {}
    structure = monitor.get("structure") or {}
    research = monitor.get("research") or {}
    sm = monitor.get("smart_money") or research.get("smart_money") or {}
    bull = float(monitor.get("bull_score", 0))
    bear = float(monitor.get("bear_score", 0))
    vol = _f(closed, "volume_ratio", 1)
    patterns = " ".join(candle.get("patterns") or []).lower()
    signals: list[str] = []

    if side == "BUY":
        if candle.get("confirms_sell") and vol >= 1.05:
            signals.append("bearish_rejection_volume")
        if "shooting star" in patterns or "bearish rejection" in patterns:
            signals.append("top_rejection_pattern")
        if structure.get("strong_bear_continuation"):
            signals.append("bear_continuation_structure")
        if bear >= config.CONFIDENCE_TRADE and bear > bull + 10:
            signals.append("opposite_score_dominant")
        if sm.get("institutional_bias") == "Bearish" and vol >= 1.0:
            signals.append("whale_bearish")
        if _f(closed, "rsi", 50) > 72 and not candle.get("confirms_buy"):
            signals.append("overbought_exhaustion")
    else:
        if candle.get("confirms_buy") and vol >= 1.05:
            signals.append("bullish_rejection_volume")
        if "hammer" in patterns or "bullish rejection" in patterns:
            signals.append("bottom_rejection_pattern")
        if structure.get("strong_bull_continuation"):
            signals.append("bull_continuation_structure")
        if bull >= config.CONFIDENCE_TRADE and bull > bear + 10:
            signals.append("opposite_score_dominant")
        if sm.get("institutional_bias") == "Bullish" and vol >= 1.0:
            signals.append("whale_bullish")
        if _f(closed, "rsi", 50) < 28 and not candle.get("confirms_sell"):
            signals.append("oversold_exhaustion")

    trap = (candle.get("fake_trap_type") or "").lower()
    if side == "BUY" and trap in ("bull_trap", "longs_trap"):
        signals.append("liquidity_grab_against_long")
    if side == "SELL" and trap in ("bear_trap", "shorts_trap"):
        signals.append("liquidity_grab_against_short")

    min_sigs = int(getattr(config, "CONVICTION_REVERSAL_MIN", 2))
    return len(signals) >= min_sigs, signals


def _key_level_broken(active: dict, monitor: dict, live_price: float) -> tuple[bool, str]:
    side = active.get("side", "BUY")
    sl = float(active.get("stop_loss", 0) or 0)
    closed = monitor.get("closed_row")
    if side == "BUY":
        support = _f(closed, "support")
        if live_price <= sl:
            return True, "Stop loss breached"
        if support > 0 and live_price < support * 0.997:
            return True, "Key support broken"
    else:
        resistance = _f(closed, "resistance")
        if live_price >= sl:
            return True, "Stop loss breached"
        if resistance > 0 and live_price > resistance * 1.003:
            return True, "Key resistance broken"
    return False, ""


def evaluate_signal_conviction(
    active: dict,
    live_conf: float,
    weakening: list[str],
    monitor: dict,
    proposed_reason: str,
) -> dict[str, Any]:
    """
    Returns conviction verdict: allow invalidation or hold signal.
    """
    entry_conf = float(active.get("entry_confidence", 0) or 0)
    tier = active.get("entry_quality_tier") or "medium"
    side = active.get("side", "BUY")
    live_price = float(monitor.get("live_price", 0) or 0)
    mins = _minutes_since_entry(active)
    grace = float(getattr(config, "CONVICTION_GRACE_MINUTES", 12))
    if tier == "high" or entry_conf >= config.CONFIDENCE_STRONG:
        grace = float(getattr(config, "CONVICTION_STRONG_GRACE_MINUTES", 18))

    reclaim_ok, reclaim_note = _reclaim_still_valid(active, monitor)
    htf_ok, htf_note = _htf_supports_side(side, monitor)
    mem_ok, mem_note = _memory_supports_side(side, monitor, live_price)
    level_break, level_note = _key_level_broken(active, monitor, live_price)
    reversal_ok, reversal_sigs = _confirmed_reversal(active, monitor)

    meta = {
        "minutes_since_entry": round(mins, 1),
        "grace_minutes": grace,
        "reclaim_ok": reclaim_ok,
        "reclaim_note": reclaim_note,
        "htf_ok": htf_ok,
        "htf_note": htf_note,
        "memory_ok": mem_ok,
        "memory_note": mem_note,
        "level_break": level_break,
        "reversal_confirmed": reversal_ok,
        "reversal_signals": reversal_sigs,
        "proposed_reason": proposed_reason,
    }

    if level_break:
        meta["verdict"] = "invalidate"
        meta["reason"] = level_note
        return meta

    if proposed_reason == "sl_hit":
        meta["verdict"] = "invalidate"
        meta["reason"] = "sl_hit"
        return meta

    if reversal_ok and not reclaim_ok:
        meta["verdict"] = "invalidate"
        meta["reason"] = f"Confirmed reversal: {', '.join(reversal_sigs[:2])}"
        return meta

    if mins < grace and proposed_reason in ("confidence_lost", "chop", "stale_context"):
        meta["verdict"] = "hold"
        meta["reason"] = f"Grace period ({mins:.0f}m < {grace:.0f}m) — hold conviction"
        return meta

    if proposed_reason == "confidence_lost":
        if reclaim_ok and htf_ok and not reversal_ok:
            meta["verdict"] = "hold"
            meta["reason"] = "Confidence dip only — reclaim/HTF intact"
            return meta
        if not reversal_ok and mins < grace * 1.5:
            meta["verdict"] = "hold"
            meta["reason"] = "No confirmed reversal — patience"
            return meta

    if proposed_reason == "chop" and reclaim_ok and entry_conf >= config.CONFIDENCE_STRONG:
        meta["verdict"] = "hold"
        meta["reason"] = "Chop noise — STRONG entry protected"
        return meta

    if proposed_reason == "structure_changed" and not reversal_ok and reclaim_ok:
        meta["verdict"] = "hold"
        meta["reason"] = "Structure label changed but reclaim holds"
        return meta

    meta["verdict"] = "invalidate"
    meta["reason"] = proposed_reason
    return meta
