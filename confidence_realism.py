"""
Confidence realism — decay weak setups, cap overconfidence, gate 90%+ STRONG.

Rules:
- Weak volume → cap confidence
- Opposing rejection wick → reduce confidence
- Doji / news conflict / mixed conditions → decay
- 90%+ only with exceptional confluence (volume, MTF, momentum, whale, no trap)
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from signal_classifier import classify_from_score


def _pattern_has(patterns: list[str], needle: str) -> bool:
    needle = needle.lower()
    return any(needle in (p or "").lower() for p in patterns)


def _side_decay(
    side: str,
    score: float,
    vol: float,
    row: pd.Series,
    candle: dict,
    news_conflict: bool,
    mixed_market: bool,
    is_choppy: bool,
    is_range: bool,
    notes: list[str],
) -> float:
    s = score

    if vol < 0.5:
        s = min(s, 76)
        notes.append(f"Weak volume {vol:.2f}x — cap 76%")
    elif vol < 0.8:
        s = min(s, 82)
        notes.append(f"Low volume {vol:.2f}x — cap 82%")
    elif vol < 1.05:
        s = min(s, 84)
        notes.append(f"Below-average volume {vol:.2f}x — cap 84%")

    patterns = candle.get("patterns") or []
    if side == "bull":
        if candle.get("confirms_sell") or _pattern_has(patterns, "bearish rejection"):
            s -= 14
            notes.append("Bearish rejection — −14% bull")
        if _pattern_has(patterns, "doji"):
            s -= 7
            notes.append("Doji indecision — −7% bull")
        if news_conflict:
            s -= 10
            notes.append("News conflict — −10% bull")
    else:
        if candle.get("confirms_buy") or _pattern_has(patterns, "bullish rejection"):
            s -= 14
            notes.append("Bullish rejection — −14% bear")
        if _pattern_has(patterns, "doji"):
            s -= 7
            notes.append("Doji indecision — −7% bear")
        if news_conflict:
            s -= 10
            notes.append("News conflict — −10% bear")

    if mixed_market:
        s = min(s, 84)
        notes.append("Mixed bull/bear — cap 84%")

    if is_choppy:
        s = min(s, 78)
        notes.append("Choppy market — cap 78%")
    elif is_range:
        s = min(s, 80)
        notes.append("Range market — cap 80%")

    atr_pct = float(row.get("atr_pct", 0.7) or 0.7)
    if atr_pct < 0.65:
        s = min(s, 80)
        notes.append(f"Low ATR {atr_pct:.2f}% — cap 80%")
    mixed_candle = bool(candle.get("confirms_buy") and candle.get("confirms_sell")) or (
        _pattern_has(candle.get("patterns") or [], "doji")
        and vol < 1.05
    )
    if vol < 1.0 and atr_pct < 0.75 and (mixed_market or mixed_candle):
        s = min(s, 78)
        notes.append("Weak vol + low ATR + mixed — cap 78%")

    return max(0.0, s)


def _exceptional_confluence(
    side: str,
    row: pd.Series,
    candle: dict,
    research: dict,
    mtf: dict,
    market_type: dict,
    smart_money: dict | None,
) -> tuple[bool, list[str]]:
    """90%+ requires nearly all institutional factors aligned."""
    vol = float(row.get("volume_ratio", 1) or 1)
    sm = smart_money or research.get("smart_money") or {}
    fi = research.get("forming_intel") or {}
    fake = float(research.get("fake_breakout_risk_pct", 0) or research.get("fake_trap_probability", 0) or 0)
    early_n = max(
        len(research.get("early_bull_confirmations") or []),
        len(research.get("early_bear_confirmations") or []),
    )
    patterns = candle.get("patterns") or []

    checks: list[tuple[str, bool]] = [
        ("Strong volume ≥1.25x", vol >= 1.25),
        ("Momentum expansion", bool(fi.get("momentum_expansion_bull") if side == "bull" else fi.get("momentum_expansion_bear"))),
        ("MTF aligned", bool(mtf.get("align_bull") if side == "bull" else mtf.get("align_bear"))),
        ("No opposing rejection", not (
            (side == "bull" and (candle.get("confirms_sell") or _pattern_has(patterns, "bearish rejection")))
            or (side == "bear" and (candle.get("confirms_buy") or _pattern_has(patterns, "bullish rejection")))
        )),
        ("Whale / institutional confirm", sm.get("institutional_bias") in ("Bullish", "Bearish")),
        ("Liquidity sweep success", float(sm.get("liquidity_sweep_risk_pct", 50) or 50) < 40),
        ("Low fake-trap risk", fake <= config.STRONG_MAX_FAKE_TRAP),
        ("Trending (not chop/range)", market_type.get("is_trending") and not market_type.get("is_choppy")),
        ("4+ early confirmations", early_n >= config.MIN_EARLY_CONFIRMATIONS),
    ]

    passed = [name for name, ok in checks if ok]
    failed = [name for name, ok in checks if not ok]
    ok = len(passed) >= 7
    return ok, failed


def apply_confidence_realism(
    bull: float,
    bear: float,
    row: pd.Series,
    candle: dict,
    research: dict,
    mtf: dict,
    market_type: dict,
    *,
    news_bull_conflict: bool = False,
    news_bear_conflict: bool = False,
    smart_money: dict | None = None,
) -> tuple[float, float, str, list[str], dict[str, Any]]:
    """
    Apply decay/caps to bull/bear scores; re-classify action.
    Returns (bull, bear, action, notes, meta).
    """
    notes: list[str] = []
    vol = float(row.get("volume_ratio", 1) or 1)
    mixed = bull >= 62 and bear >= 62
    is_choppy = bool(market_type.get("is_choppy") or market_type.get("market_type_id") == "choppy")
    is_range = market_type.get("market_type_id") in ("range", "range_bound") or not market_type.get("is_trending")

    bull = _side_decay("bull", bull, vol, row, candle, news_bull_conflict, mixed, is_choppy, is_range, notes)
    bear = _side_decay("bear", bear, vol, row, candle, news_bear_conflict, mixed, is_choppy, is_range, notes)

    bull = round(max(0, min(92, bull)), 1)
    bear = round(max(0, min(92, bear)), 1)

    edge = config.MIN_EDGE_MARGIN
    if bull > bear + edge:
        win_side, win_score = "bull", bull
    elif bear > bull + edge:
        win_side, win_score = "bear", bear
    elif bull >= bear:
        win_side, win_score = "bull", bull
    else:
        win_side, win_score = "bear", bear

    exceptional = False
    if win_score >= config.CONFIDENCE_STRONG:
        exceptional, failed = _exceptional_confluence(
            win_side, row, candle, research, mtf, market_type, smart_money
        )
        if not exceptional:
            cap = config.CONFIDENCE_STRONG - 1
            if win_side == "bull":
                bull = min(bull, cap)
            else:
                bear = min(bear, cap)
            win_score = bull if win_side == "bull" else bear
            notes.append(f"STRONG denied — missing: {', '.join(failed[:3])}")
        else:
            exceptional = True
            notes.append("Exceptional confluence — STRONG allowed")

    # Hard cap: never 90%+ without exceptional pass or strong volume
    max_cap = 92.0 if exceptional and vol >= 1.25 else 89.0
    if vol < 0.8:
        max_cap = min(max_cap, 82.0)
    elif vol < 1.0:
        max_cap = min(max_cap, 84.0)
    if vol < 1.05 and float(row.get("atr_pct", 0.7) or 0.7) < 0.75:
        max_cap = min(max_cap, 84.0)
    if vol < 1.0 and float(row.get("atr_pct", 0.7) or 0.7) < 0.65:
        max_cap = min(max_cap, 78.0)
    bull = min(bull, max_cap)
    bear = min(bear, max_cap)

    if win_side == "bull":
        action = classify_from_score("bull", bull)
    else:
        action = classify_from_score("bear", bear)

    meta = {
        "exceptional_confluence": exceptional,
        "volume_ratio": vol,
        "mixed_market": mixed,
        "max_cap_applied": max_cap,
    }
    return bull, bear, action, notes, meta


def finalize_confidence(
    action: str,
    confidence: float,
    bull: float,
    bear: float,
    row: pd.Series,
    candle: dict,
    research: dict | None = None,
) -> tuple[str, float, list[str]]:
    """
    Final pipeline clamp — confidence must match capped scores.
    Prevents enforce_score_action from leaking 90%+ on weak setups.
    """
    notes: list[str] = []
    vol = float(row.get("volume_ratio", 1) or 1)
    atr_pct = float(row.get("atr_pct", 0.7) or 0.7)
    side_score = bull if "BUY" in action else bear if "SELL" in action else max(bull, bear)

    conf = min(confidence, side_score)
    max_cap = 89.0
    if vol >= 1.25 and (research or {}).get("confidence_realism", {}).get("exceptional_confluence"):
        max_cap = 92.0
    if vol < 1.0:
        max_cap = min(max_cap, 84.0)
    if vol < 1.0 and atr_pct < 0.65:
        max_cap = min(max_cap, 78.0)
    elif atr_pct < 0.65:
        max_cap = min(max_cap, 82.0)
    if vol < 1.05 and atr_pct < 0.75:
        max_cap = min(max_cap, 84.0)

    if conf > max_cap:
        conf = max_cap
        notes.append(f"Final cap {max_cap:.0f}% (vol {vol:.2f}x ATR {atr_pct:.2f}%)")

    if "STRONG" in action and conf < config.CONFIDENCE_STRONG:
        action = action.replace("STRONG ", "")
        notes.append("STRONG removed — below 85% after final cap")
    if vol < 1.0 and atr_pct < 0.75 and "STRONG" in action:
        action = action.replace("STRONG ", "")
        notes.append("STRONG denied — weak vol + low ATR")

    return action, round(conf, 1), notes
