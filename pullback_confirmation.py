"""
Pullback / continuation confirmation engine.

Avoids premature entries on retest — requires 2+ confirmations before continuation BUY/SELL.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config

_PULLBACK_BULL = frozenset(
    {
        "bull_pullback_retest",
        "oversold_bounce_setup",
        "panic_dump_oversold",
    }
)
_PULLBACK_BEAR = frozenset(
    {
        "bear_pullback_retest",
        "overbought_rejection_setup",
        "overbought_extension",
    }
)

MIN_CONFIRMATIONS = int(getattr(config, "PULLBACK_MIN_CONFIRMATIONS", 2))


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _b(row: pd.Series, key: str) -> bool:
    return bool(row.get(key, False))


def analyze_pullback_confirmation(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    structure: dict,
    derivatives: dict | None,
    smart_money: dict | None,
    side: str,
) -> dict[str, Any]:
    """
    Score continuation confirmations for bull or bear side.
    Returns confirmed=True when score >= MIN_CONFIRMATIONS on pullback setups.
    """
    der = derivatives or {}
    sm = smart_money or {}
    market_state = (structure.get("market_state") or "").lower()
    is_bull = side == "bull"
    is_pullback = (
        market_state in (_PULLBACK_BULL if is_bull else _PULLBACK_BEAR)
        or "retest" in market_state
        or "pullback" in market_state
    )

    confirmations: list[str] = []
    vol = _f(row, "volume_ratio", 1)

    # Structure: higher low / lower high
    if is_bull and (_b(row, "hl") or _b(row, "structure_bullish")):
        confirmations.append("Higher low / bullish structure")
    elif not is_bull and (_b(row, "ll") or _b(row, "structure_bearish")):
        confirmations.append("Lower high / bearish structure")

    # Reclaim: price back above/below key EMA
    close = _f(row, "close")
    ema20 = _f(row, "ema_fast")
    ema50 = _f(row, "ema_slow")
    if is_bull and close > ema20 > ema50 * 0.998:
        confirmations.append("Bullish EMA reclaim")
    elif not is_bull and close < ema20 < ema50 * 1.002:
        confirmations.append("Bearish EMA reclaim")

    # Volume return
    if vol >= 1.05:
        confirmations.append(f"Volume return {vol:.2f}x")
    elif vol >= 0.85 and is_pullback:
        confirmations.append(f"Volume stabilizing {vol:.2f}x")

    # Momentum recovery
    rsi = _f(row, "rsi", 50)
    if is_bull and 42 <= rsi <= 62 and _b(row, "trend_bull"):
        confirmations.append("Momentum recovery (RSI + trend)")
    elif not is_bull and 38 <= rsi <= 58 and _b(row, "trend_bear"):
        confirmations.append("Momentum recovery (RSI + trend)")

    # Rejection wick success (favorable wick)
    patterns = " ".join(candle.get("patterns") or []).lower()
    if is_bull and (candle.get("confirms_buy") or "bullish rejection" in patterns or "hammer" in patterns):
        confirmations.append("Bullish rejection wick success")
    elif not is_bull and (candle.get("confirms_sell") or "bearish rejection" in patterns):
        confirmations.append("Bearish rejection wick success")

    # Delta improvement
    delta = der.get("delta_imbalance_pct")
    if delta is not None:
        if is_bull and delta >= 5:
            confirmations.append(f"Buy delta +{delta:.0f}%")
        elif not is_bull and delta <= -5:
            confirmations.append(f"Sell delta {delta:.0f}%")

    # OI support
    oi = der.get("oi_change_pct")
    if oi is not None:
        if is_bull and oi > 0 and vol >= 1.0:
            confirmations.append(f"OI building +{oi:.1f}%")
        elif not is_bull and oi > 0 and vol >= 1.0:
            confirmations.append(f"OI expansion (bear continuation) +{oi:.1f}%")

    # Liquidity sweep success (smart money)
    if is_bull and sm.get("institutional_bias") == "Bullish":
        confirmations.append("Whale / institutional bull bias")
    elif not is_bull and sm.get("institutional_bias") == "Bearish":
        confirmations.append("Whale / institutional bear bias")

    score = len(confirmations)
    quality_keys = ("volume", "delta", "rejection", "whale", "oi", "institutional")
    has_quality = any(any(k in c.lower() for k in quality_keys) for c in confirmations)

    if is_pullback:
        confirmed = score >= MIN_CONFIRMATIONS and has_quality
        note = (
            f"Pullback retest — {score}/{MIN_CONFIRMATIONS} confirmations (need quality factor)"
            if not confirmed
            else f"Continuation confirmed ({score} factors)"
        )
    else:
        min_trend = int(getattr(config, "TREND_MIN_CONFIRMATIONS", 3))
        confirmed = score >= min_trend and has_quality and vol >= getattr(config, "TREND_MIN_VOLUME", 1.05)
        note = (
            f"Trend continuation — {score}/{min_trend} confirms (vol≥{getattr(config, 'TREND_MIN_VOLUME', 1.05)}x)"
            if confirmed
            else f"Trend continuation unconfirmed ({score}/{min_trend})"
        )

    return {
        "side": side,
        "is_pullback_setup": is_pullback,
        "confirmation_score": score,
        "min_required": MIN_CONFIRMATIONS if is_pullback else 1,
        "confirmed": confirmed,
        "confirmations": confirmations[:7],
        "summary": note,
        "fake_pullback_risk": is_pullback and score < MIN_CONFIRMATIONS,
    }
