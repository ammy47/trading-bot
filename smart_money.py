"""
Smart Money / Whale probability analysis — institutional liquidity context.

High-probability zones only (not exact whale levels).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from price_action import analyze_liquidity_zones, analyze_smc_liquidity


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _b(row: pd.Series, key: str) -> bool:
    v = row.get(key, False)
    return bool(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else False


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _zone_band(center: float, atr: float, pct: float = 0.35) -> tuple[float, float]:
    half = max(atr * pct, center * 0.0015)
    return round(center - half, 2), round(center + half, 2)


def _compression_detected(window: pd.DataFrame, atr: float) -> bool:
    if len(window) < 6:
        return False
    rng = (window["high"].astype(float) - window["low"].astype(float)).tail(6)
    return float(rng.mean()) < atr * 0.85


def analyze_smart_money(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    structure: dict,
    live_price: float,
    trade_side: str | None = None,
) -> dict[str, Any]:
    """Estimate where institutions / whales are likely active."""
    idx = len(df) - 2
    if row.name in df.index:
        loc = df.index.get_loc(row.name)
        idx = int(loc) if not isinstance(loc, slice) else len(df) - 2

    close = _f(row, "close", live_price)
    atr = max(_f(row, "atr", close * 0.008), close * 0.003)
    sh = _f(row, "swing_high", close + atr)
    sl = _f(row, "swing_low", close - atr)
    support = _f(row, "support", sl)
    resistance = _f(row, "resistance", sh)
    ema_fast = _f(row, "ema_fast", close)
    ema_slow = _f(row, "ema_slow", close)

    smc = analyze_smc_liquidity(row, candle, df, idx)
    liq = analyze_liquidity_zones(df, idx, row)

    start = max(0, idx - 20)
    window = df.iloc[start : idx + 1]
    highs = window["high"].astype(float) if len(window) else pd.Series([sh])
    lows = window["low"].astype(float) if len(window) else pd.Series([sl])
    eq_high = float(highs.max())
    eq_low = float(lows.min())
    touch_high = int((highs >= eq_high * 0.998).sum()) >= 2
    touch_low = int((lows <= eq_low * 1.002).sum()) >= 2

    trap = candle.get("fake_trap_type", "") or ""
    patterns = " ".join(candle.get("patterns") or []).lower()
    vol = _f(row, "volume_ratio", 1.0)
    state = (structure.get("market_state") or "").lower()
    compressed = _compression_detected(window, atr)

    # Whale accumulation / distribution zones
    long_center = min(sl, eq_low, support) if touch_low or "low" in patterns else sl
    short_center = max(sh, eq_high, resistance) if touch_high or "high" in patterns else sh
    whale_long = _zone_band(long_center, atr)
    whale_short = _zone_band(short_center, atr)

    # Liquidation clusters (proxy)
    long_liq_zone = _zone_band(eq_low - atr * 0.25, atr * 0.55, 0.28)
    short_liq_zone = _zone_band(eq_high + atr * 0.25, atr * 0.55, 0.28)

    # Order block / FVG proxy bands
    ob_bull = _zone_band(support if support < close else sl, atr * 0.9, 0.3)
    ob_bear = _zone_band(resistance if resistance > close else sh, atr * 0.9, 0.3)
    if idx >= 2:
        prev = df.iloc[idx - 1]
        prev2 = df.iloc[idx - 2]
        if float(prev["low"]) > float(prev2["high"]):
            fvg_bull = _zone_band(float(prev2["high"]), atr * 0.6, 0.25)
        else:
            fvg_bull = ob_bull
        if float(prev["high"]) < float(prev2["low"]):
            fvg_bear = _zone_band(float(prev2["low"]), atr * 0.6, 0.25)
        else:
            fvg_bear = ob_bear
    else:
        fvg_bull, fvg_bear = ob_bull, ob_bear

    trapped_longs = trap in ("bull_trap", "longs_trap") or (touch_high and close < eq_high and vol >= 1.2)
    trapped_shorts = trap in ("bear_trap", "shorts_trap") or (touch_low and close > eq_low and vol >= 1.2)

    sweep_risk = 22.0
    stop_hunt_risk = 18.0
    if touch_high and close < eq_high:
        sweep_risk += 28
        stop_hunt_risk += 22
    if touch_low and close > eq_low:
        sweep_risk += 28
        stop_hunt_risk += 22
    if trap:
        sweep_risk += 20
        stop_hunt_risk += 15
    if "liquidity sweep" in patterns or "sweep" in patterns:
        sweep_risk += 18
    if compressed or "range" in state or "chop" in state:
        sweep_risk += 14
        stop_hunt_risk += 12
    if vol < 1.05 and (touch_high or touch_low):
        stop_hunt_risk += 14
    if live_price > eq_high * 0.999 and close < eq_high:
        stop_hunt_risk += 10
    sweep_risk = _clamp(sweep_risk)
    stop_hunt_risk = _clamp(stop_hunt_risk)

    retail_trap_score = 0
    if trap:
        retail_trap_score += 45
    if candle.get("fake_breakout") or _b(row, "fake_breakout"):
        retail_trap_score += 25
    if touch_high and trapped_longs:
        retail_trap_score += 18
    if touch_low and trapped_shorts:
        retail_trap_score += 18
    if "engulfing" in patterns and ("range" in state or "chop" in state):
        retail_trap_score += 12
    retail_trap = "Low" if retail_trap_score < 35 else "Medium" if retail_trap_score < 60 else "High"

    bull_pts = smc.get("bull_score", 0) + liq.get("bull_score", 0)
    bear_pts = smc.get("bear_score", 0) + liq.get("bear_score", 0)
    if vol >= 1.35 and close > ema_fast and close < ema_slow:
        bull_pts += 8  # absorption under resistance
    if vol >= 1.35 and close < ema_fast and close > ema_slow:
        bear_pts += 8

    if bull_pts > bear_pts + 12:
        inst_bias = "Bullish"
    elif bear_pts > bull_pts + 12:
        inst_bias = "Bearish"
    else:
        inst_bias = "Neutral"

    mm_trap = "None"
    if trap or candle.get("fake_breakout") or retail_trap == "High":
        mm_trap = "Detected"

    momentum_trap = (
        (trade_side == "SELL" and inst_bias == "Bullish" and vol >= 1.25)
        or (trade_side == "BUY" and inst_bias == "Bearish" and vol >= 1.25)
        or (trapped_shorts and trade_side == "SELL")
        or (trapped_longs and trade_side == "BUY")
    )

    rejection_zone = "None"
    if "rejection" in patterns or "wick" in patterns:
        rejection_zone = "Above resistance" if "bearish" in patterns else "Below support"
    elif touch_high and close < eq_high:
        rejection_zone = "Equal highs rejection"
    elif touch_low and close > eq_low:
        rejection_zone = "Equal lows rejection"

    reasons: list[str] = []
    if touch_high:
        reasons.append("Equal highs liquidity above current price")
    if touch_low:
        reasons.append("Equal lows liquidity below current price")
    if trapped_shorts:
        reasons.append("Short liquidity sweep — trapped shorts possible")
    if trapped_longs:
        reasons.append("Long liquidity sweep — trapped longs possible")
    if smc.get("alerts"):
        reasons.extend(smc["alerts"][:2])
    if liq.get("notes"):
        reasons.extend(liq["notes"][:1])
    if compressed:
        reasons.append("Compression before expansion — watch liquidity sweep")
    if touch_high and close < eq_high:
        reasons.append("High probability stop hunt above before continuation or reversal")
    elif touch_low and close > eq_low:
        reasons.append("Stop hunt below lows then reclaim — watch bullish reaction")
    if not reasons:
        reasons.append("Balanced liquidity — no dominant institutional sweep on last candle")

    liquidity_context: list[str] = []
    if vol >= 1.4 and close > ema_fast:
        liquidity_context.append("Volume absorption near highs possible")
    elif vol >= 1.4 and close < ema_fast:
        liquidity_context.append("Volume absorption near lows possible")
    if trap in ("bear_trap", "shorts_trap"):
        liquidity_context.append("Short squeeze risk elevated")
    if trap in ("bull_trap", "longs_trap"):
        liquidity_context.append("Long liquidation risk elevated")
    if touch_high and sweep_risk >= 50:
        liquidity_context.append("Stop hunt above — retail longs vulnerable")
    if touch_low and sweep_risk >= 50:
        liquidity_context.append("Stop hunt below — retail shorts vulnerable")
    if sweep_risk >= 55 and trap:
        liquidity_context.append("Stop hunt completed — liquidity sweep zone")
    if compressed:
        liquidity_context.append("Compression before expansion")
    if momentum_trap:
        liquidity_context.append("Momentum trap — smart money vs retail")
    if inst_bias == "Bullish" and vol >= 1.2:
        liquidity_context.append("Whale accumulation bias")
    if inst_bias == "Bearish" and vol >= 1.2:
        liquidity_context.append("Whale distribution bias")
    if not liquidity_context:
        liquidity_context.append("Balanced liquidity — no extreme trap")

    if trade_side == "SELL" and inst_bias == "Bullish":
        liquidity_context.append("Whale bias against open SELL")
    if trade_side == "BUY" and inst_bias == "Bearish":
        liquidity_context.append("Whale bias against open BUY")

    return {
        "whale_long_zone_low": whale_long[0],
        "whale_long_zone_high": whale_long[1],
        "whale_short_zone_low": whale_short[0],
        "whale_short_zone_high": whale_short[1],
        "long_liquidation_zone_low": long_liq_zone[0],
        "long_liquidation_zone_high": long_liq_zone[1],
        "short_liquidation_zone_low": short_liq_zone[0],
        "short_liquidation_zone_high": short_liq_zone[1],
        "order_block_bull_low": ob_bull[0],
        "order_block_bull_high": ob_bull[1],
        "order_block_bear_low": ob_bear[0],
        "order_block_bear_high": ob_bear[1],
        "fvg_bull_low": fvg_bull[0],
        "fvg_bull_high": fvg_bull[1],
        "fvg_bear_low": fvg_bear[0],
        "fvg_bear_high": fvg_bear[1],
        "liquidity_sweep_risk_pct": round(sweep_risk, 1),
        "stop_hunt_risk_pct": round(stop_hunt_risk, 1),
        "retail_trap_probability": retail_trap,
        "institutional_bias": inst_bias,
        "market_maker_trap": mm_trap,
        "reason_summary": ". ".join(reasons[:3]),
        "liquidity_context": liquidity_context[:6],
        "equal_highs": touch_high,
        "equal_lows": touch_low,
        "trapped_longs": trapped_longs,
        "trapped_shorts": trapped_shorts,
        "compression": compressed,
        "momentum_trap": momentum_trap,
        "rejection_zone": rejection_zone,
        "smc_alerts": smc.get("alerts", [])[:5],
        "bull_liquidity_score": round(bull_pts, 1),
        "bear_liquidity_score": round(bear_pts, 1),
    }
