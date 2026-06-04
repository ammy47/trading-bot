"""
Early BTC 15m entry — 4+ confirmations without waiting for perfect HH/HL/LH/LL.

Structure is a confidence booster only, never a hard blocker.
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


def _b(row: pd.Series, key: str) -> bool:
    v = row.get(key, False)
    return bool(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else False


def _near_level(price: float, level: float, pct: float = 0.006) -> bool:
    if not level or not price:
        return False
    return abs(price - level) / price <= pct


def apply_structure_confidence_boost(
    bull_pa: float,
    bear_pa: float,
    row: pd.Series,
    bull_checks: dict[str, bool],
    bear_checks: dict[str, bool],
    pa: dict,
) -> tuple[float, float, list[str]]:
    """HH/HL or LH/LL confirmed → boost only (never blocks)."""
    boost = config.STRUCTURE_CONFIDENCE_BOOST
    notes: list[str] = []
    ms = (pa.get("layers") or {}).get("market_structure", {})
    seq = ms.get("trend_sequence") or {}
    pivots = ms.get("pivots") or {}

    full_bull = (_b(row, "hh") and _b(row, "hl")) or bull_checks.get("HH/HL structure", False)
    partial_bull = (_b(row, "hh") or _b(row, "hl") or seq.get("higher_lows")) and _b(row, "trend_bull")
    if full_bull:
        bull_pa = min(96, bull_pa + boost)
        notes.append(f"Structure boost +{boost:.0f}% (HH+HL confirmed)")
    elif partial_bull:
        bull_pa = min(94, bull_pa + boost * 0.55)
        notes.append(f"Early structure +{boost * 0.55:.0f}% (partial bull pivots)")

    full_bear = (_b(row, "lh") and _b(row, "ll")) or bear_checks.get("LH/LL structure", False)
    partial_bear = (_b(row, "lh") or _b(row, "ll") or seq.get("lower_highs")) and _b(row, "trend_bear")
    if full_bear:
        bear_pa = min(96, bear_pa + boost)
        notes.append(f"Structure boost +{boost:.0f}% (LH+LL confirmed)")
    elif partial_bear:
        bear_pa = min(94, bear_pa + boost * 0.55)
        notes.append(f"Early structure +{boost * 0.55:.0f}% (partial bear pivots)")

    if pivots.get("HH") and not full_bull:
        bull_pa = min(94, bull_pa + 3)
    if pivots.get("LL") and not full_bear:
        bear_pa = min(94, bear_pa + 3)

    return round(bull_pa, 1), round(bear_pa, 1), notes


def count_early_bull_confirmations(
    row: pd.Series,
    structure: dict,
    candle: dict,
    bull_checks: dict[str, bool],
    market_memory: dict | None,
    smart_money: dict | None,
    pa: dict,
    live_price: float,
) -> tuple[list[str], list[str]]:
    """Return (keys, human labels) for early BUY."""
    keys: list[str] = []
    labels: list[str] = []
    mem = market_memory or {}
    sm = smart_money or {}
    win7 = (mem.get("windows") or {}).get("7d", {})

    defended = mem.get("most_defended_level")
    if defended and _near_level(live_price, float(defended.get("price", 0))):
        keys.append("defended_support")
        labels.append(f"support defended ({defended.get('touches', 0)}×)")

    if win7.get("failed_breakdowns", 0) > win7.get("failed_breakouts", 0):
        keys.append("failed_breakdown")
        labels.append("failed breakdown in memory")

    if _b(row, "trend_bull") and live_price > _f(row, "ema_fast"):
        keys.append("bullish_reclaim")
        labels.append("bullish reclaim / above EMA20")

    if _f(row, "volume_ratio") >= 1.25:
        keys.append("strong_volume")
        labels.append("strong volume")
    elif bull_checks.get("Volume confirm"):
        keys.append("strong_volume")
        labels.append("volume confirm")

    if candle.get("confirms_buy") or "engulfing" in " ".join(candle.get("patterns") or []).lower():
        keys.append("bullish_engulfing")
        labels.append("bullish engulfing / reversal candle")

    if _f(row, "macd_hist", 0) > 0 or _f(row, "momentum_score", 50) >= 52:
        keys.append("momentum_shift")
        labels.append("momentum shift bullish")

    trap = sm.get("market_maker_trap") == "Detected" or candle.get("fake_trap_type") in (
        "bear_trap",
        "shorts_trap",
    )
    if trap or "squeeze" in " ".join(sm.get("liquidity_context") or []).lower():
        keys.append("short_squeeze")
        labels.append("short squeeze / liquidity trap risk")

    pa_layer = (pa.get("layers") or {}).get("price_action", {})
    if any("rejection" in n.lower() and "support" in n.lower() for n in pa_layer.get("notes", [])):
        keys.append("wick_rejection")
        labels.append("strong wick rejection at support")
    elif _b(row, "trend_bull") and _f(row, "volume_ratio") >= 1.1:
        keys.append("wick_rejection")
        labels.append("demand wick / buyers defending")

    if structure.get("market_state") in ("oversold_bounce_setup", "panic_dump_oversold", "breakout_bull"):
        keys.append("bounce_setup")
        labels.append("oversold bounce / breakout context")

    return _dedupe_keys(keys), labels[:10]


def count_early_bear_confirmations(
    row: pd.Series,
    structure: dict,
    candle: dict,
    bear_checks: dict[str, bool],
    market_memory: dict | None,
    smart_money: dict | None,
    pa: dict,
    live_price: float,
) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    labels: list[str] = []
    mem = market_memory or {}
    sm = smart_money or {}
    win7 = (mem.get("windows") or {}).get("7d", {})

    rejected = mem.get("most_rejected_level")
    if rejected and _near_level(live_price, float(rejected.get("price", 0))):
        keys.append("resistance_rejection")
        labels.append(f"resistance rejected ({rejected.get('touches', 0)}×)")

    if win7.get("failed_breakouts", 0) > win7.get("failed_breakdowns", 0):
        keys.append("failed_breakout")
        labels.append("failed breakout in memory")

    if candle.get("confirms_sell") or "engulfing" in " ".join(candle.get("patterns") or []).lower():
        keys.append("bearish_engulfing")
        labels.append("bearish engulfing / reversal candle")

    if _f(row, "volume_ratio") >= 1.25 and _b(row, "trend_bear"):
        keys.append("sell_volume")
        labels.append("strong sell volume")
    elif bear_checks.get("Volume confirm") and _b(row, "trend_bear"):
        keys.append("sell_volume")
        labels.append("volume on sell side")

    if "sweep" in " ".join(candle.get("patterns") or []).lower() or sm.get("liquidity_sweep_risk_pct", 0) >= 50:
        keys.append("liquidity_sweep")
        labels.append("liquidity sweep / grab")

    if _f(row, "macd_hist", 0) < 0 or _f(row, "momentum_score", 50) <= 48:
        keys.append("momentum_weakness")
        labels.append("momentum weakening")

    if structure.get("market_state") in (
        "overbought_rejection_setup",
        "overbought_extension",
        "trend_continuation_bear",
    ):
        keys.append("trend_exhaustion")
        labels.append("trend exhaustion / rejection setup")

    if candle.get("fake_trap_type") in ("bull_trap", "longs_trap"):
        keys.append("long_squeeze")
        labels.append("long squeeze / bull trap risk")

    if _b(row, "trend_bear") and live_price < _f(row, "ema_fast"):
        keys.append("bearish_reclaim")
        labels.append("bearish reclaim / below EMA20")

    pa_layer = (pa.get("layers") or {}).get("price_action", {})
    if any("rejection" in n.lower() and "resistance" in n.lower() for n in pa_layer.get("notes", [])):
        keys.append("supply_rejection")
        labels.append("rejection wick at resistance")

    return _dedupe_keys(keys), labels[:10]


def _dedupe_keys(keys: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out
