"""
Live 15m forming-candle analysis — momentum during bar formation (not only close).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def analyze_forming_candle(
    df: pd.DataFrame,
    forming_row: pd.Series | None,
    live_price: float,
    closed_row: pd.Series | None = None,
) -> dict[str, Any]:
    if forming_row is None or len(forming_row) == 0 or live_price <= 0:
        return {"available": False}

    o = _f(forming_row, "open")
    h = max(_f(forming_row, "high"), live_price)
    l = min(_f(forming_row, "low"), live_price)
    c = live_price
    prev_close = _f(closed_row, "close") if closed_row is not None and len(closed_row) else o
    atr = max(_f(forming_row, "atr") or _f(closed_row, "atr") if closed_row is not None else 0, 1.0)
    vol_ratio = _f(forming_row, "volume_ratio", 1.0)

    rng = max(h - l, 1e-10)
    body = abs(c - o)
    body_ratio = body / rng
    bullish = c > o
    bearish = c < o
    move_from_open = c - o
    move_from_prev = c - prev_close
    atr_move = abs(move_from_open) / atr

    expansion_bull = bullish and atr_move >= config.LIVE_MOMENTUM_ATR_RATIO and move_from_prev > 0
    expansion_bear = bearish and atr_move >= config.LIVE_MOMENTUM_ATR_RATIO and move_from_prev < 0

    momentum_score = _f(forming_row, "momentum_score", 50)
    if expansion_bull:
        momentum_score = min(100, momentum_score + 8 + atr_move * 12)
    if expansion_bear:
        momentum_score = max(0, momentum_score - 8 - atr_move * 12)

    ema_fast = _f(forming_row, "ema_fast") or _f(closed_row, "ema_fast") if closed_row is not None else 0
    reclaim_bull = c > ema_fast and prev_close <= ema_fast
    reclaim_bear = c < ema_fast and prev_close >= ema_fast

    upper_wick = (h - max(o, c)) / rng
    lower_wick = (min(o, c) - l) / rng
    rejection_bull = lower_wick >= 0.45 and bullish
    rejection_bear = upper_wick >= 0.45 and bearish

    volume_trap = vol_ratio >= 1.35 and body_ratio < 0.15

    bull_boost = 0.0
    bear_boost = 0.0
    notes: list[str] = []

    if expansion_bull:
        bull_boost += config.LIVE_MOMENTUM_SCORE_BOOST
        notes.append(f"Live bull expansion ({atr_move:.2f}× ATR)")
    if expansion_bear:
        bear_boost += config.LIVE_MOMENTUM_SCORE_BOOST
        notes.append(f"Live bear expansion ({atr_move:.2f}× ATR)")
    if reclaim_bull:
        bull_boost += 4
        notes.append("Live EMA20 reclaim (bull)")
    if reclaim_bear:
        bear_boost += 4
        notes.append("Live EMA20 reclaim (bear)")
    if rejection_bull:
        bull_boost += 3
    if rejection_bear:
        bear_boost += 3

    return {
        "available": True,
        "live_price": round(c, 2),
        "open": round(o, 2),
        "high": round(h, 2),
        "low": round(l, 2),
        "body_ratio": round(body_ratio, 3),
        "atr_move_ratio": round(atr_move, 3),
        "volume_ratio": round(vol_ratio, 2),
        "momentum_expansion_bull": expansion_bull,
        "momentum_expansion_bear": expansion_bear,
        "reclaim_bull": reclaim_bull,
        "reclaim_bear": reclaim_bear,
        "rejection_bull": rejection_bull,
        "rejection_bear": rejection_bear,
        "volume_trap_forming": volume_trap,
        "bull_score_boost": round(bull_boost, 1),
        "bear_score_boost": round(bear_boost, 1),
        "momentum_score_live": round(momentum_score, 1),
        "notes": notes,
        "early_signal_hint": (
            "EARLY BUY"
            if expansion_bull and bull_boost >= config.LIVE_MOMENTUM_SCORE_BOOST
            else "EARLY SELL"
            if expansion_bear and bear_boost >= config.LIVE_MOMENTUM_SCORE_BOOST
            else ""
        ),
    }
