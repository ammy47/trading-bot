"""
Professional price-action & technical analysis engine.

Decision priority (structure > price action > chart context > candle story >
momentum > volume > indicators confirm > news).

Indicators support the thesis — they do not lead it.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config

# Layer weights (sum = 100) — structure & PA dominate; indicators confirm only
_W_STRUCTURE = 24
_W_PRICE_ACTION = 22
_W_CHART = 18
_W_CANDLE = 14
_W_MOMENTUM = 8
_W_VOLUME = 8
_W_INDICATORS = 4
_W_NEWS = 2


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    return default if pd.isna(v) else float(v)


def _b(row: pd.Series, key: str) -> bool:
    return bool(row.get(key, False))


def _clamp(x: float, lo: float = 0, hi: float = 100) -> float:
    return max(lo, min(hi, x))


def _bar_anatomy(row: pd.Series) -> dict:
    o, h, l, c = _f(row, "open"), _f(row, "high"), _f(row, "low"), _f(row, "close")
    rng = max(h - l, 1e-10)
    body = abs(c - o)
    return {
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "range": rng,
        "body_ratio": body / rng,
        "upper_wick_ratio": (h - max(o, c)) / rng,
        "lower_wick_ratio": (min(o, c) - l) / rng,
        "bullish": c > o,
        "bearish": c < o,
        "close_strength_bull": (c - l) / rng,
        "close_strength_bear": (h - c) / rng,
    }


def _recent_swing_sequence(df: pd.DataFrame, idx: int, lookback: int = 12) -> dict[str, Any]:
    """Detect lower highs / higher lows from recent closes and pivots."""
    start = max(0, idx - lookback)
    window = df.iloc[start : idx + 1]
    if len(window) < 4:
        return {"lower_highs": False, "higher_lows": False, "notes": []}

    highs = window["high"].astype(float)
    lows = window["low"].astype(float)
    closes = window["close"].astype(float)

    mid = len(window) // 2
    first_h, second_h = highs.iloc[:mid].max(), highs.iloc[mid:].max()
    first_l, second_l = lows.iloc[:mid].min(), lows.iloc[mid:].min()

    lower_highs = second_h < first_h * 0.999
    higher_lows = second_l > first_l * 1.001
    higher_highs = second_h > first_h * 1.001
    lower_lows = second_l < first_l * 0.999

    notes: list[str] = []
    if lower_highs:
        notes.append("Sequence of lower highs — bearish trend behavior")
    if higher_lows:
        notes.append("Sequence of higher lows — bullish trend behavior")
    if lower_lows and not higher_lows:
        notes.append("Lower lows present — sellers in control")
    if higher_highs and not lower_highs:
        notes.append("Higher highs present — buyers in control")

    return {
        "lower_highs": lower_highs,
        "higher_lows": higher_lows,
        "higher_highs": higher_highs,
        "lower_lows": lower_lows,
        "notes": notes,
    }


def analyze_market_structure(df: pd.DataFrame, row: pd.Series, structure: dict) -> dict[str, Any]:
    """HH/HL/LH/LL, trend behavior, continuation vs exhaustion."""
    hh, hl, lh, ll = _b(row, "hh"), _b(row, "hl"), _b(row, "lh"), _b(row, "ll")
    bias = str(row.get("structure_bias", "neutral"))
    state = structure.get("market_state", "unclear")

    bull_pts, bear_pts = 0.0, 0.0
    notes: list[str] = []

    if hh and hl:
        bull_pts += 35
        notes.append("Higher high + higher low — bullish structure")
    elif hh or hl:
        bull_pts += 20
        notes.append("Bullish pivot forming — early structure (not lagging HH+HL)")
    if lh and ll:
        bear_pts += 35
        notes.append("Lower high + lower low — bearish structure")
    elif lh or ll:
        bear_pts += 20
        notes.append("Bearish pivot forming — early structure (not lagging LH+LL)")
    if bias == "bullish":
        bull_pts += 20
    elif bias == "bearish":
        bear_pts += 20

    if state in ("trend_continuation_bull", "bull_pullback_retest"):
        bull_pts += 25
        notes.append("Trend continuation / quality pullback (bull)")
    elif state in ("trend_continuation_bear", "bear_pullback_retest"):
        bear_pts += 25
        notes.append("Trend continuation / quality pullback (bear)")
    elif state == "range_chop":
        notes.append("Range-bound — structure lacks directional edge")
    elif state in ("overbought_extension", "overbought_rejection_setup"):
        bear_pts += 15
        notes.append("Trend exhaustion / rejection zone at highs")
    elif state in ("panic_dump_oversold", "oversold_bounce_setup"):
        bull_pts += 12
        notes.append("Oversold / bounce zone — reversal risk elevated")

    if structure.get("strong_bull_continuation"):
        bull_pts += 15
    if structure.get("strong_bear_continuation"):
        bear_pts += 15

    idx = df.index.get_loc(row.name) if row.name in df.index else len(df) - 2
    if isinstance(idx, slice):
        idx = len(df) - 2
    seq = _recent_swing_sequence(df, idx)
    notes.extend(seq["notes"][:2])
    if seq["lower_highs"]:
        bear_pts += 18
    if seq["higher_lows"]:
        bull_pts += 18
    if seq["lower_lows"]:
        bear_pts += 10
    if seq["higher_highs"]:
        bull_pts += 10

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "notes": notes[:5],
        "bias": bias,
        "pivots": {"HH": hh, "HL": hl, "LH": lh, "LL": ll},
        "trend_sequence": seq,
    }


def analyze_price_action_layer(df: pd.DataFrame, idx: int, row: pd.Series) -> dict[str, Any]:
    """Breakout/retest quality, compression/expansion, swings, wicks, close strength."""
    a = _bar_anatomy(row)
    close = a["close"]
    sh = _f(row, "swing_high")
    sl = _f(row, "swing_low")
    vol = _f(row, "volume_ratio", 1)
    atr_pct = _f(row, "atr_pct", 0.5)

    bull_pts, bear_pts = 0.0, 0.0
    notes: list[str] = []

    # Strong vs weak close
    if a["close_strength_bull"] >= 0.65 and a["bullish"]:
        bull_pts += 18
        notes.append("Strong bullish close — buyers in control")
    if a["close_strength_bear"] >= 0.65 and a["bearish"]:
        bear_pts += 18
        notes.append("Strong bearish close — sellers in control")

    # Wick rejection at swings
    if sl > 0 and a["low"] < sl * 1.002 and a["close"] > sl and a["lower_wick_ratio"] >= 0.45:
        bull_pts += 22
        notes.append("Rejection wick at support — demand response")
    if sh > 0 and a["high"] > sh * 0.998 and a["close"] < sh and a["upper_wick_ratio"] >= 0.45:
        bear_pts += 22
        notes.append("Rejection wick at resistance — supply response")

    # Breakout quality (close beyond swing + body)
    if sh > 0 and close > sh * (1 + config.BREAKOUT_PIERCE_PCT) and a["body_ratio"] >= 0.5:
        if vol >= 1.15:
            bull_pts += 25
            notes.append("Clean breakout above resistance with volume")
        else:
            bull_pts += 8
            notes.append("Breakout above resistance but volume weak")
    if sl > 0 and close < sl * (1 - config.BREAKOUT_PIERCE_PCT) and a["body_ratio"] >= 0.5:
        if vol >= 1.15:
            bear_pts += 25
            notes.append("Clean breakdown below support with volume")
        else:
            bear_pts += 8

    # Compression / expansion (ATR regime vs recent)
    if idx >= 5:
        recent_atr = df["atr_pct"].iloc[idx - 5 : idx].mean()
        if atr_pct < recent_atr * 0.75:
            notes.append("Market compression — coiling before expansion")
        elif atr_pct > recent_atr * 1.35:
            if _b(row, "trend_bull"):
                bull_pts += 10
            if _b(row, "trend_bear"):
                bear_pts += 10
            notes.append("Volatility expansion — directional move in play")

    # Momentum shift (MACD histogram — confirm layer, not primary)
    macd_h = _f(row, "macd_hist")
    if idx >= 1:
        prev_h = float(df.iloc[idx - 1].get("macd_hist", 0) or 0)
        if prev_h <= 0 < macd_h:
            bull_pts += 8
            notes.append("Momentum shift bullish (MACD histogram turning up)")
        if prev_h >= 0 > macd_h:
            bear_pts += 8
            notes.append("Momentum shift bearish (MACD histogram turning down)")

    # Retest quality (near EMA after trend)
    if _b(row, "near_ema_retest"):
        if _b(row, "trend_bull") and a["bullish"]:
            bull_pts += 15
            notes.append("Healthy bullish retest holding")
        elif _b(row, "trend_bear") and a["bearish"]:
            bear_pts += 15
            notes.append("Healthy bearish retest holding")
        elif _b(row, "trend_bull") and a["bearish"]:
            bear_pts += 8
            notes.append("Weak pullback — sellers probing")
        elif _b(row, "trend_bear") and a["bullish"]:
            bull_pts += 8
            notes.append("Weak bounce in downtrend")

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "notes": notes[:5],
        "anatomy": a,
    }


def _chart_reading_checklist(
    row: pd.Series,
    structure: dict,
    candle: dict,
    chart_scores: dict,
) -> list[dict[str, str]]:
    """Answers professional chart-reading questions for the dashboard."""
    state = structure.get("market_state", "")
    a = _bar_anatomy(row)

    def ans(question: str, value: str, tone: str) -> dict:
        return {"q": question, "a": value, "tone": tone}

    items = [
        ans(
            "Is the move healthy?",
            "Yes — continuation structure" if chart_scores.get("move_healthy_bull") or chart_scores.get("move_healthy_bear")
            else "No — choppy or counter-trend bar",
            "good" if chart_scores.get("move_healthy_bull") or chart_scores.get("move_healthy_bear") else "warn",
        ),
        ans(
            "Breakout real or fake?",
            "Likely fake / trap" if candle.get("fake_breakout") else "Real if volume + close beyond level",
            "warn" if candle.get("fake_breakout") else "good",
        ),
        ans(
            "Pullback quality?",
            "Strong retest holding" if state in ("bull_pullback_retest", "bear_pullback_retest") else "Weak or unclear",
            "good" if "retest" in state else "neutral",
        ),
        ans(
            "Trapped participants?",
            "Longs trapped" if candle.get("fake_trap_type") == "bull_trap"
            else "Shorts trapped" if candle.get("fake_trap_type") == "bear_trap"
            else "No clear trap",
            "warn" if candle.get("fake_trap_type") in ("bull_trap", "bear_trap") else "neutral",
        ),
        ans(
            "Trend losing strength?",
            "Yes — momentum fading" if chart_scores.get("reversal_risk", 0) >= 40 else "Trend still has edge",
            "warn" if chart_scores.get("reversal_risk", 0) >= 40 else "good",
        ),
        ans(
            "Market ranging?",
            "Yes — range/chop" if state == "range_chop" else "Directional",
            "warn" if state == "range_chop" else "good",
        ),
        ans(
            "Overextended?",
            "Upside extended — far above EMA20" if _f(row, "ema_dist_pct") > 1.2
            else "Downside extended — far below EMA20" if _f(row, "ema_dist_pct") < -1.2
            else "Not extreme on structure",
            "warn" if abs(_f(row, "ema_dist_pct")) > 1.2 else "neutral",
        ),
        ans(
            "Reversal probability?",
            f"Elevated (~{chart_scores.get('reversal_risk', 0):.0f}%)" if chart_scores.get("reversal_risk", 0) >= 35
            else "Low–moderate",
            "warn" if chart_scores.get("reversal_risk", 0) >= 35 else "good",
        ),
    ]
    return items


def analyze_chart_context(
    df: pd.DataFrame,
    idx: int,
    row: pd.Series,
    structure: dict,
    candle: dict,
    pa: dict,
) -> dict[str, Any]:
    """Trader-style read: healthy move, fake breakout, trapped participants, overextension."""
    a = pa.get("anatomy") or _bar_anatomy(row)
    state = structure.get("market_state", "")
    pct_n = _f(row, "pct_change_n", 0)
    rsi = _f(row, "rsi", 50)

    bull_pts, bear_pts = 0.0, 0.0
    notes: list[str] = []
    fake_breakout_risk = 20.0
    reversal_risk = 18.0
    ranging = state == "range_chop"

    if candle.get("fake_breakout"):
        fake_breakout_risk = 75.0
        trap = candle.get("fake_trap_type", "")
        if trap == "bull_trap":
            bear_pts += 25
            notes.append("Fake breakout up — longs likely trapped")
        elif trap == "bear_trap":
            bull_pts += 25
            notes.append("Fake breakdown — shorts likely trapped")
        else:
            notes.append("Suspect breakout — wick rejection without follow-through")

    if ranging:
        notes.append("Market ranging — avoid trend signals until break + retest")
        fake_breakout_risk = min(90, fake_breakout_risk + 15)

    # Overextended
    if rsi > config.RSI_OVERBOUGHT:
        reversal_risk += 25
        bear_pts += 12
        notes.append("Move overextended to the upside")
    elif rsi < config.RSI_OVERSOLD:
        reversal_risk += 25
        bull_pts += 12
        notes.append("Move overextended to the downside")

    # Trend losing strength
    if _b(row, "trend_bull") and pct_n < -0.4 and a["bearish"]:
        bear_pts += 15
        notes.append("Uptrend losing momentum on closed bar")
    if _b(row, "trend_bear") and pct_n > 0.4 and a["bullish"]:
        bull_pts += 15
        notes.append("Downtrend losing momentum on closed bar")

    # Healthy continuation
    if state == "trend_continuation_bull" and a["bullish"] and not candle.get("fake_breakout"):
        bull_pts += 20
        notes.append("Healthy bullish continuation context")
    if state == "trend_continuation_bear" and a["bearish"] and not candle.get("fake_breakout"):
        bear_pts += 20
        notes.append("Healthy bearish continuation context")

    scores = {
        "fake_breakout_risk": round(fake_breakout_risk, 1),
        "reversal_risk": round(min(95, reversal_risk), 1),
        "is_ranging": ranging,
        "move_healthy_bull": bull_pts >= 25 and not ranging,
        "move_healthy_bear": bear_pts >= 25 and not ranging,
    }
    checklist = _chart_reading_checklist(row, structure, candle, scores)

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "notes": notes[:5],
        "fake_breakout_risk": scores["fake_breakout_risk"],
        "reversal_risk": scores["reversal_risk"],
        "is_ranging": ranging,
        "move_healthy_bull": scores["move_healthy_bull"],
        "move_healthy_bear": scores["move_healthy_bear"],
        "chart_reading": checklist,
    }


def analyze_liquidity_zones(df: pd.DataFrame, idx: int, row: pd.Series) -> dict[str, Any]:
    """Equal highs/lows = liquidity pools; sweep detection."""
    start = max(0, idx - 15)
    window = df.iloc[start : idx + 1]
    if len(window) < 5:
        return {"notes": [], "bull_score": 0, "bear_score": 0}

    highs = window["high"].astype(float)
    lows = window["low"].astype(float)
    close = _f(row, "close")
    notes: list[str] = []
    bull_pts, bear_pts = 0.0, 0.0

    eq_high = highs.max()
    eq_low = lows.min()
    touch_high = (highs >= eq_high * 0.998).sum() >= 2
    touch_low = (lows <= eq_low * 1.002).sum() >= 2

    if touch_high and close < eq_high:
        bear_pts += 15
        notes.append("Liquidity pool at highs — sweep & reject favors shorts")
    if touch_low and close > eq_low:
        bull_pts += 15
        notes.append("Liquidity pool at lows — sweep & reclaim favors longs")

    return {"bull_score": bull_pts, "bear_score": bear_pts, "notes": notes}


def analyze_smc_liquidity(row: pd.Series, candle: dict, df: pd.DataFrame, idx: int) -> dict[str, Any]:
    """Liquidity grabs, stop hunts, sweeps, simple FVG / order-block proxies."""
    a = _bar_anatomy(row)
    sh, sl = _f(row, "swing_high"), _f(row, "swing_low")
    bull_pts, bear_pts = 0.0, 0.0
    alerts: list[str] = []

    trap = candle.get("fake_trap_type", "")
    if trap in ("bear_trap", "shorts_trap"):
        bull_pts += 30
        alerts.append("Liquidity sweep below lows — shorts trapped (SMC)")
    if trap in ("bull_trap", "longs_trap"):
        bear_pts += 30
        alerts.append("Liquidity sweep above highs — longs trapped (SMC)")

    patterns = candle.get("patterns") or []
    pstr = " ".join(patterns).lower()
    if "liquidity sweep" in pstr and "bullish" in pstr:
        bull_pts += 25
        alerts.append("Stop hunt below support then reclaim")
    if "liquidity sweep" in pstr and "bearish" in pstr:
        bear_pts += 25
        alerts.append("Stop hunt above resistance then reject")

    if "rejection wick" in pstr:
        if "bullish" in pstr:
            bull_pts += 15
        else:
            bear_pts += 15

    # FVG proxy: gap between prior bar high and current low (bullish imbalance)
    if idx >= 2:
        prev = df.iloc[idx - 1]
        prev2 = df.iloc[idx - 2]
        if float(prev["low"]) > float(prev2["high"]):
            bull_pts += 12
            alerts.append("Bullish imbalance / FVG zone below")
        if float(prev["high"]) < float(prev2["low"]):
            bear_pts += 12
            alerts.append("Bearish imbalance / FVG zone above")

    # Order block proxy: last bearish before impulsive bull (simplified)
    if idx >= 3:
        prior = df.iloc[idx - 3 : idx]
        if all(float(prior.iloc[j]["close"]) < float(prior.iloc[j]["open"]) for j in range(len(prior) - 1)):
            if a["bullish"] and a["body_ratio"] >= 0.5:
                bull_pts += 10
                alerts.append("Demand order-block reaction")

    liq = analyze_liquidity_zones(df, idx, row)
    bull_pts += liq["bull_score"]
    bear_pts += liq["bear_score"]
    alerts.extend(liq["notes"])

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "alerts": alerts[:6],
        "fake_trap_probability": 70.0 if trap in ("bull_trap", "bear_trap") else 25.0,
        "liquidity_zones": liq["notes"],
    }


def analyze_support_resistance(df: pd.DataFrame, idx: int, row: pd.Series) -> dict[str, Any]:
    """Distance to key levels, rejection strength, dangerous zones."""
    close = _f(row, "close")
    sh = _f(row, "swing_high")
    sl = _f(row, "swing_low")
    a = _bar_anatomy(row)

    dist_res_pct = ((sh - close) / close * 100) if sh > 0 else 99
    dist_sup_pct = ((close - sl) / close * 100) if sl > 0 else 99

    bull_pts, bear_pts = 0.0, 0.0
    notes: list[str] = []
    block_bull = False
    block_bear = False

    if dist_res_pct < 0.12:
        block_bull = True
        notes.append("Too close to resistance — poor BUY location")
    if dist_sup_pct < 0.12:
        block_bear = True
        notes.append("Too close to support — poor SELL location")

    if dist_res_pct < 0.6 and a["upper_wick_ratio"] >= 0.4:
        bear_pts += 25
        notes.append("Resistance rejection confirmed")
    if dist_sup_pct < 0.6 and a["lower_wick_ratio"] >= 0.4:
        bull_pts += 25
        notes.append("Support rejection confirmed")

    if dist_sup_pct > 0.8 and dist_res_pct > 1.0:
        notes.append("Room to run between key levels")

    # Break and retest
    if idx >= 2:
        prev_close = float(df.iloc[idx - 1]["close"])
        if prev_close > sh * 0.999 and close > sh and a["bullish"]:
            bull_pts += 20
            notes.append("Break and hold above resistance")
        if prev_close < sl * 1.001 and close < sl and a["bearish"]:
            bear_pts += 20
            notes.append("Break and hold below support")

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "notes": notes[:4],
        "distance_resistance_pct": round(dist_res_pct, 3),
        "distance_support_pct": round(dist_sup_pct, 3),
        "block_bull": block_bull,
        "block_bear": block_bear,
        "strong_resistance": sh,
        "strong_support": sl,
    }


def analyze_candle_story(
    row: pd.Series,
    candle: dict,
    structure: dict,
    sr: dict,
    smc: dict,
    chart: dict,
) -> dict[str, Any]:
    """Pattern + context = narrative probability (not pattern alone)."""
    patterns = candle.get("patterns") or []
    primary = candle.get("primary_pattern", "")
    vol = _f(row, "volume_ratio", 1)
    state = structure.get("market_state", "")

    bull_pts, bear_pts = 0.0, 0.0
    story_bull: list[str] = []
    story_bear: list[str] = []

    bearish_at_res = (
        "Bearish engulfing" in patterns or "Evening star" in patterns or "bearish" in primary.lower()
    ) and (sr.get("distance_resistance_pct", 99) < 1.0 or state == "overbought_rejection_setup")
    bullish_at_sup = (
        "Bullish engulfing" in patterns or "Morning star" in patterns or "bullish" in primary.lower()
    ) and (sr.get("distance_support_pct", 99) < 1.0 or state == "oversold_bounce_setup")

    if bearish_at_res and vol >= 1.15:
        bear_pts += 40
        story_bear.append(
            "Bearish engulfing/rejection at resistance + volume + rejection wick context"
        )
    elif bearish_at_res:
        bear_pts += 22
        story_bear.append("Bearish pattern at resistance but volume not confirming")

    if bullish_at_sup and vol >= 1.15:
        bull_pts += 40
        story_bull.append("Bullish reversal at support + volume — strong buy story")
    elif bullish_at_sup:
        bull_pts += 22
        story_bull.append("Bullish pattern at support — moderate edge")

    # Weak buy: engulfing without structure
    if "Bullish engulfing" in patterns and not _b(row, "structure_bullish"):
        if state in ("trend_continuation_bear", "bear_pullback_retest", "range_chop"):
            bull_pts = max(0, bull_pts - 15)
            story_bull.append("Bullish engulfing without structure confirmation — weak")

    if "Bearish engulfing" in patterns and not _b(row, "structure_bearish"):
        if state in ("trend_continuation_bull", "bull_pullback_retest", "range_chop"):
            bear_pts = max(0, bear_pts - 15)
            story_bear.append("Bearish engulfing without structure — weak sell")

    pat_conf = float(candle.get("pattern_confidence", 0) or 0)
    if pat_conf >= 75:
        if candle.get("pattern_side") == "bull":
            bull_pts += min(20, pat_conf * 0.2)
        else:
            bear_pts += min(20, pat_conf * 0.2)

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "story_bull": story_bull[:3],
        "story_bear": story_bear[:3],
        "pattern_display": candle.get("pattern_display", ""),
    }


def analyze_technical_confirmation(row: pd.Series) -> dict[str, Any]:
    """
    Layer 4 in priority stack — indicators CONFIRM only (EMA/MACD/RSI).
    Never used as primary signal source.
    """
    rsi = _f(row, "rsi", 50)
    bull_pts, bear_pts = 0.0, 0.0
    notes: list[str] = []

    if _b(row, "ema_stack_bull"):
        bull_pts += 35
        notes.append("EMA stack aligned bullish (confirm)")
    elif _b(row, "trend_bull") and _b(row, "price_above_ema200"):
        bull_pts += 22
        notes.append("Price above EMA200 with uptrend (confirm)")

    if _b(row, "ema_stack_bear"):
        bear_pts += 35
        notes.append("EMA stack aligned bearish (confirm)")
    elif _b(row, "trend_bear") and _b(row, "price_below_ema200"):
        bear_pts += 22
        notes.append("Price below EMA200 with downtrend (confirm)")

    if _b(row, "macd_bull"):
        bull_pts += 20
    if _b(row, "macd_bear"):
        bear_pts += 20

    if config.RSI_BULL_MIN <= rsi <= config.RSI_BULL_MAX:
        bull_pts += 15
    if config.RSI_BEAR_MIN <= rsi <= config.RSI_BEAR_MAX:
        bear_pts += 15

    return {
        "bull_score": _clamp(bull_pts),
        "bear_score": _clamp(bear_pts),
        "notes": notes[:3],
        "confirm_bull": bull_pts >= 45,
        "confirm_bear": bear_pts >= 45,
    }


def _layer_confirm(ind_bull: bool, ind_bear: bool, vol_ok: bool, news_sent: str, side: str) -> float:
    """Indicators/news only confirm — max contribution capped."""
    pts = 0.0
    if side == "bull" and ind_bull:
        pts += 60
    if side == "bear" and ind_bear:
        pts += 60
    if vol_ok:
        pts += 25
    if side == "bull" and news_sent == "bullish":
        pts += 15
    if side == "bear" and news_sent == "bearish":
        pts += 15
    return _clamp(pts)


def _build_ta_summary(
    side: str,
    ms: dict,
    pa: dict,
    chart: dict,
    sr: dict,
    story: dict,
    smc: dict,
) -> str:
    """Professional narrative paragraph for dashboard (discretionary trader voice)."""
    parts: list[str] = []
    seq = ms.get("trend_sequence") or {}

    if side == "bear":
        parts.append("Bearish continuation likely.")
        if ms["pivots"].get("LH") or seq.get("lower_highs"):
            parts.append("Lower highs forming.")
        for n in pa["notes"]:
            if "weak" in n.lower() and "pullback" in n.lower():
                parts.append("Weak pullback.")
                break
            if "weak" in n.lower():
                parts.append("Weak bounce in downtrend.")
                break
        for n in sr["notes"]:
            if "resistance" in n.lower() and "rejection" in n.lower():
                parts.append("Resistance rejection confirmed.")
                break
        for n in chart["notes"]:
            if "momentum" in n.lower() or "pressure" in n.lower():
                parts.append("Short-term downside pressure increasing.")
                break
        for s in story.get("story_bear", [])[:1]:
            parts.append(s.rstrip(".") + ".")
        if not any("pressure" in p for p in parts):
            parts.append("Price action favors sellers while structure holds bearish.")
    else:
        parts.append("Bullish continuation possible.")
        if ms["pivots"].get("HL") or seq.get("higher_lows"):
            parts.append("Higher lows supporting buyers.")
        for n in sr["notes"]:
            if "support" in n.lower() and "rejection" in n.lower():
                parts.append("Support rejection confirmed.")
                break
        for n in chart["notes"]:
            if "healthy" in n.lower():
                parts.append(n.rstrip(".") + ".")
                break
        for s in story.get("story_bull", [])[:1]:
            parts.append(s.rstrip(".") + ".")
        if len(parts) < 3:
            parts.append("Upside bias from structure — indicators must confirm entry.")

    if smc.get("alerts"):
        trap_note = smc["alerts"][0]
        if "trap" in trap_note.lower() or "sweep" in trap_note.lower():
            parts.append(trap_note.rstrip(".") + ".")

    return " ".join(parts[:6])


def run_professional_analysis(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    structure: dict,
    news: dict,
    indicator_bull_score: float,
    indicator_bear_score: float,
    indicator_bull_ok: bool,
    indicator_bear_ok: bool,
) -> dict[str, Any]:
    """
    Full professional TA stack. Returns scores, probabilities, summary, blocks.
    """
    idx = df.index.get_loc(row.name) if row.name in df.index else len(df) - 2
    if isinstance(idx, slice):
        idx = len(df) - 2

    ms = analyze_market_structure(df, row, structure)
    pa = analyze_price_action_layer(df, idx, row)
    chart = analyze_chart_context(df, idx, row, structure, candle, pa)
    smc = analyze_smc_liquidity(row, candle, df, idx)
    sr = analyze_support_resistance(df, idx, row)
    story = analyze_candle_story(row, candle, structure, sr, smc, chart)
    tech = analyze_technical_confirmation(row)

    vol = _f(row, "volume_ratio", 1)
    vol_ok = vol >= config.VOLUME_MIN_EXECUTION
    mom = _f(row, "momentum_score", 50)
    news_sent = news.get("sentiment", "neutral")

    vol_score = 80.0 if vol_ok else 28.0
    mom_bull = _clamp(mom)
    mom_bear = _clamp(100 - mom)

    def weighted(side: str) -> float:
        if side == "bull":
            base = (
                ms["bull_score"] * _W_STRUCTURE
                + pa["bull_score"] * _W_PRICE_ACTION
                + chart["bull_score"] * _W_CHART
                + story["bull_score"] * _W_CANDLE
                + mom_bull * _W_MOMENTUM
                + vol_score * _W_VOLUME
                + smc["bull_score"] * 4
                + sr["bull_score"] * 5
            ) / 100
            confirm = _layer_confirm(
                indicator_bull_ok and tech["confirm_bull"],
                indicator_bear_ok,
                vol_ok,
                news_sent,
                "bull",
            )
            base += confirm * _W_INDICATORS / 100
            base += tech["bull_score"] * 0.02
            if news_sent == "bullish":
                base += _W_NEWS
            elif news_sent == "bearish":
                base -= _W_NEWS
            return _clamp(base)
        base = (
            ms["bear_score"] * _W_STRUCTURE
            + pa["bear_score"] * _W_PRICE_ACTION
            + chart["bear_score"] * _W_CHART
            + story["bear_score"] * _W_CANDLE
            + mom_bear * _W_MOMENTUM
            + vol_score * _W_VOLUME
            + smc["bear_score"] * 4
            + sr["bear_score"] * 5
        ) / 100
        confirm = _layer_confirm(
            indicator_bull_ok,
            indicator_bear_ok and tech["confirm_bear"],
            vol_ok,
            news_sent,
            "bear",
        )
        base += confirm * _W_INDICATORS / 100
        base += tech["bear_score"] * 0.02
        if news_sent == "bearish":
            base += _W_NEWS
        elif news_sent == "bullish":
            base -= _W_NEWS
        return _clamp(base)

    bull_pa = weighted("bull")
    bear_pa = weighted("bear")

    # Probabilities from context (not RSI-only)
    bullish_prob = round(bull_pa / (bull_pa + bear_pa + 1e-6) * 100, 1)
    bearish_prob = round(100 - bullish_prob, 1)
    fake_risk = max(chart["fake_breakout_risk"], smc["fake_trap_probability"])
    rev_risk = chart["reversal_risk"]
    if structure.get("market_state") == "range_chop":
        bullish_prob = bearish_prob = max(bullish_prob, bearish_prob) - 10

    blocks: list[str] = []
    warnings: list[str] = []
    trending = bull_pa >= 72 or bear_pa >= 72
    if chart["is_ranging"] and not trending:
        warnings.append("Ranging market — prefer break + retest")
        bull_pa = max(0, bull_pa - 3)
        bear_pa = max(0, bear_pa - 3)
    if sr["block_bull"]:
        warnings.append("Near resistance — reduced bull score (not blocked)")
        bull_pa = max(0, bull_pa - 5)
    if sr["block_bear"]:
        warnings.append("Near support — reduced bear score (not blocked)")
        bear_pa = max(0, bear_pa - 5)
    if fake_risk >= config.MAX_FAKE_TRAP_PCT and not trending:
        warnings.append(f"Fake breakout risk {fake_risk:.0f}%")
    if vol < 0.95:
        warnings.append("Volume light — caution")

    # Minimum PA pillars for trade (candle optional when trend core is strong)
    bull_pillars = sum(
        [
            ms["bull_score"] >= 32,
            pa["bull_score"] >= 28,
            chart["move_healthy_bull"] or chart["bull_score"] >= 22,
            story["bull_score"] >= 18 or candle.get("confirms_buy"),
            sr["bull_score"] >= 15 and not sr["block_bull"],
            vol_ok,
            tech["confirm_bull"] or indicator_bull_ok or _b(row, "trend_bull"),
        ]
    )
    bear_pillars = sum(
        [
            ms["bear_score"] >= 32,
            pa["bear_score"] >= 28,
            chart["move_healthy_bear"] or chart["bear_score"] >= 22,
            story["bear_score"] >= 18 or candle.get("confirms_sell"),
            sr["bear_score"] >= 15 and not sr["block_bear"],
            vol_ok,
            tech["confirm_bear"] or indicator_bear_ok or _b(row, "trend_bear"),
        ]
    )

    preferred = "bull" if bull_pa > bear_pa + 3 else "bear" if bear_pa > bull_pa + 3 else "neutral"
    summary_bull = _build_ta_summary("bull", ms, pa, chart, sr, story, smc)
    summary_bear = _build_ta_summary("bear", ms, pa, chart, sr, story, smc)
    if chart["is_ranging"]:
        ta_summary = (
            "Market is ranging — no professional trend edge. "
            "Wait for break, retest, and volume before any BUY/SELL."
        )
    elif preferred == "bear":
        ta_summary = summary_bear
    elif preferred == "bull":
        ta_summary = summary_bull
    else:
        ta_summary = "Mixed structure and price action — no clear professional edge. WAIT."

    bullish_factors = (
        ms["notes"][:2] + pa["notes"][:2] + story["story_bull"][:2] + smc["alerts"][:1]
    )
    bearish_factors = (
        ms["notes"][:2] + pa["notes"][:2] + story["story_bear"][:2] + smc["alerts"][:1]
    )

    return {
        "bull_score": round(bull_pa, 1),
        "bear_score": round(bear_pa, 1),
        "bullish_probability_pct": bullish_prob,
        "bearish_probability_pct": bearish_prob,
        "fake_breakout_risk_pct": round(fake_risk, 1),
        "reversal_risk_pct": round(rev_risk, 1),
        "market_risk_pct": round(min(95, fake_risk * 0.5 + rev_risk * 0.4 + (20 if chart["is_ranging"] else 0)), 1),
        "technical_analysis_summary": ta_summary,
        "preferred_side": preferred,
        "bull_pillars": bull_pillars,
        "bear_pillars": bear_pillars,
        "min_pillars_required": config.MIN_CONFLUENCE_PILLARS,
        "blocks": blocks,
        "warnings": warnings,
        "bullish_factors": list(dict.fromkeys(bullish_factors))[:8],
        "bearish_factors": list(dict.fromkeys(bearish_factors))[:8],
        "chart_reading": chart.get("chart_reading", []),
        "layers": {
            "market_structure": ms,
            "price_action": pa,
            "chart_context": chart,
            "technical_confirm": tech,
            "smc": smc,
            "support_resistance": sr,
            "candle_story": story,
        },
        "layer_scores": {
            "structure_bull": ms["bull_score"],
            "structure_bear": ms["bear_score"],
            "price_action_bull": pa["bull_score"],
            "price_action_bear": pa["bear_score"],
            "chart_bull": chart["bull_score"],
            "chart_bear": chart["bear_score"],
            "candle_bull": story["bull_score"],
            "candle_bear": story["bear_score"],
            "sr_bull": sr["bull_score"],
            "sr_bear": sr["bear_score"],
            "smc_bull": smc["bull_score"],
            "smc_bear": smc["bear_score"],
        },
        "indicator_confirm_only": {
            "bull_indicator_score": indicator_bull_score,
            "bear_indicator_score": indicator_bear_score,
            "bull_ok": indicator_bull_ok,
            "bear_ok": indicator_bear_ok,
            "technical_confirm_bull": tech["confirm_bull"],
            "technical_confirm_bear": tech["confirm_bear"],
        },
        "momentum_score": round(mom, 1),
    }
