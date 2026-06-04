"""
Pre-signal trap filter — block only high-confidence fake breakouts / liquidity traps.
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


def evaluate_trap_filter(
    row: pd.Series,
    candle: dict,
    structure: dict,
    smart_money: dict | None,
    pa: dict | None = None,
    forming_intel: dict | None = None,
) -> dict[str, Any]:
    """
    Returns trap risk assessment. Hard block only when multiple trap signals align.
    """
    sm = smart_money or {}
    fi = forming_intel or {}
    pa = pa or {}
    fake_risk = float(
        pa.get("fake_breakout_risk_pct")
        or pa.get("fake_trap_probability")
        or 0
    )
    vol = _f(row, "volume_ratio", 1.0)
    trap_type = candle.get("fake_trap_type", "") or ""
    patterns = " ".join(candle.get("patterns") or []).lower()

    flags: list[str] = []
    bull_trap_score = 0.0
    bear_trap_score = 0.0

    if candle.get("fake_breakout") or _f(row, "fake_breakout"):
        flags.append("fake_breakout_wick")
        if trap_type in ("bull_trap", "longs_trap"):
            bull_trap_score += 35
        elif trap_type in ("bear_trap", "shorts_trap"):
            bear_trap_score += 35
        else:
            bull_trap_score += 15
            bear_trap_score += 15

    if "sweep" in patterns or "liquidity" in patterns:
        flags.append("liquidity_sweep")
        bear_trap_score += 12
        bull_trap_score += 12

    upper_wick = _f(row, "upper_wick_ratio", 0)
    lower_wick = _f(row, "lower_wick_ratio", 0)
    if upper_wick >= config.FAKE_BREAKOUT_WICK_RATIO:
        flags.append("upper_wick_rejection")
        bull_trap_score += 22
    if lower_wick >= config.FAKE_BREAKOUT_WICK_RATIO:
        flags.append("lower_wick_rejection")
        bear_trap_score += 22

    if vol >= 1.4 and abs(_f(row, "close") - _f(row, "open")) / max(_f(row, "close"), 1) < 0.001:
        flags.append("volume_trap")
        bull_trap_score += 18
        bear_trap_score += 18

    sweep_risk = float(sm.get("liquidity_sweep_risk_pct", 0) or 0)
    stop_hunt = float(sm.get("stop_hunt_risk_pct", 0) or 0)
    if sweep_risk >= 55:
        flags.append("smc_sweep_risk")
        bull_trap_score += sweep_risk * 0.2
        bear_trap_score += sweep_risk * 0.2
    if stop_hunt >= 55:
        flags.append("stop_hunt_risk")
        bull_trap_score += stop_hunt * 0.15
        bear_trap_score += stop_hunt * 0.15

    if sm.get("market_maker_trap") == "Detected":
        flags.append("whale_absorption")
        bull_trap_score += 20
        bear_trap_score += 20

    if fake_risk >= 50:
        flags.append(f"pa_fake_risk_{fake_risk:.0f}")
        bull_trap_score += fake_risk * 0.35
        bear_trap_score += fake_risk * 0.35

    if fi.get("volume_trap_forming"):
        flags.append("live_volume_trap")
        bull_trap_score += 15
        bear_trap_score += 15

    block_threshold = config.TRAP_BLOCK_SCORE
    block_bull = bull_trap_score >= block_threshold and trap_type in (
        "bull_trap",
        "longs_trap",
        "",
    ) and bull_trap_score > bear_trap_score - 10
    block_bear = bear_trap_score >= block_threshold and trap_type in (
        "bear_trap",
        "shorts_trap",
        "",
    ) and bear_trap_score > bull_trap_score - 10

    if fake_risk >= config.MAX_FAKE_TRAP_PCT and len(flags) >= 2:
        if trap_type in ("bull_trap", "longs_trap"):
            block_bull = True
        elif trap_type in ("bear_trap", "shorts_trap"):
            block_bear = True
        elif fake_risk >= config.MAX_FAKE_TRAP_PCT + 8:
            block_bull = block_bear = True

    return {
        "block_bull": block_bull,
        "block_bear": block_bear,
        "bull_trap_score": round(bull_trap_score, 1),
        "bear_trap_score": round(bear_trap_score, 1),
        "flags": flags[:8],
        "summary": ", ".join(flags[:4]) if flags else "No trap flags",
        "allow_with_early": True,
    }
