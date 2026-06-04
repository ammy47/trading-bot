"""
Trend Filter Engine — entry quality for trending market continuation.

Blocks weak / low-volume / FOMO trend entries. Caps confidence on partial confluence.
Does NOT modify exit logic.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config

_TREND_CONT_STATES = frozenset(
    {
        "trend_continuation_bull",
        "trend_continuation_bear",
        "strong_bull_continuation",
        "strong_bear_continuation",
    }
)


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _b(row: pd.Series, key: str) -> bool:
    return bool(row.get(key, False))


def _is_trade(action: str) -> bool:
    a = action or ""
    return ("BUY" in a or "SELL" in a) and "WATCHLIST" not in a


def _volume_exceptions(candle: dict, smart_money: dict | None, row: pd.Series) -> list[str]:
    """Allow sub-1.0x volume only with institutional / sweep / rejection evidence."""
    sm = smart_money or {}
    exceptions: list[str] = []
    trap = (candle.get("fake_trap_type") or "").lower()
    patterns = " ".join(candle.get("patterns") or []).lower()

    if sm.get("institutional_bias") in ("Bullish", "Bearish"):
        exceptions.append("whale_absorption")
    if float(sm.get("liquidity_sweep_risk_pct", 0) or 0) >= 45 or trap.endswith("_trap"):
        exceptions.append("liquidity_sweep")
    if candle.get("confirms_buy") or candle.get("confirms_sell"):
        if "rejection" in patterns or "hammer" in patterns or "engulfing" in patterns:
            exceptions.append("strong_rejection")
    if trap in ("bear_trap", "shorts_trap", "bull_trap", "longs_trap"):
        exceptions.append("liquidity_sweep")

    upper_wick = _f(row, "upper_wick_ratio", 0)
    lower_wick = _f(row, "lower_wick_ratio", 0)
    if upper_wick >= config.REJECTION_WICK_RATIO or lower_wick >= config.REJECTION_WICK_RATIO:
        exceptions.append("rejection_wick")

    return exceptions


def _momentum_expansion(
    row: pd.Series,
    df: pd.DataFrame | None,
    research: dict | None,
    forming_intel: dict | None,
) -> tuple[bool, str]:
    fi = forming_intel or {}
    if fi.get("momentum_expansion_bull") or fi.get("momentum_expansion_bear"):
        return True, "Live momentum expansion"

    mom = _f(row, "momentum_score", 0)
    if mom >= 55:
        return True, f"Momentum score {mom:.0f}"

    if df is not None and len(df) >= 3:
        prev = df.iloc[-3]
        hist_now = _f(row, "macd_hist", 0)
        hist_prev = _f(prev, "macd_hist", 0)
        if abs(hist_now) > abs(hist_prev) * 1.08 and hist_now != 0:
            return True, "MACD histogram expanding"

    er = research or {}
    if len(er.get("early_bull_confirmations") or []) >= 4 or len(er.get("early_bear_confirmations") or []) >= 4:
        return True, "Early multi-confirm momentum"

    return False, ""


def _delta_confirmation(side: str, derivatives: dict | None) -> tuple[bool, str]:
    der = derivatives or {}
    delta = der.get("delta_imbalance_pct")
    if delta is None:
        return False, ""
    min_d = float(getattr(config, "TREND_DELTA_MIN", 5.0))
    if side == "bull" and delta >= min_d:
        return True, f"Buy delta +{delta:.0f}%"
    if side == "bear" and delta <= -min_d:
        return True, f"Sell delta {delta:.0f}%"
    return False, ""


def _oi_support(side: str, derivatives: dict | None, vol: float) -> tuple[bool, str]:
    der = derivatives or {}
    oi = der.get("oi_change_pct")
    if oi is None or vol < 0.95:
        return False, ""
    if oi > 0:
        return True, f"OI building +{oi:.1f}%"
    return False, ""


def _ema_reclaim_quality(row: pd.Series, side: str) -> tuple[bool, str]:
    close = _f(row, "close")
    ema20 = _f(row, "ema_fast")
    ema50 = _f(row, "ema_slow")
    buffer = float(getattr(config, "TREND_RECLAIM_BUFFER", 0.998))

    if side == "bull":
        if close > ema20 >= ema50 * buffer and _b(row, "trend_bull"):
            dist = abs(close - ema20) / close * 100
            if dist <= 0.35 or _b(row, "near_ema_retest"):
                return True, "Bullish EMA reclaim / retest"
    else:
        if close < ema20 <= ema50 * (2 - buffer) and _b(row, "trend_bear"):
            dist = abs(close - ema20) / close * 100
            if dist <= 0.35 or _b(row, "near_ema_retest"):
                return True, "Bearish EMA reclaim / retest"
    return False, ""


def _micro_pullback_ready(
    df: pd.DataFrame | None,
    row: pd.Series,
    side: str,
    candle: dict,
) -> tuple[bool, str, bool]:
    """
    Anti-FOMO timing: require micro pullback + reclaim, not first impulse candle.
    Returns (ready, reason, is_fomo_impulse).
    """
    if _b(row, "near_ema_retest"):
        return True, "EMA micro retest", False

    body_ratio = float(candle.get("body_ratio", 0) or 0)
    if body_ratio <= 0:
        o, h, l, c = _f(row, "open"), _f(row, "high"), _f(row, "low"), _f(row, "close")
        rng = max(h - l, 1e-9)
        body_ratio = abs(c - o) / rng

    vol = _f(row, "volume_ratio", 1)
    strong_impulse = body_ratio >= 0.55 and vol >= 1.15

    if df is None or len(df) < 4:
        if strong_impulse:
            return False, "First impulse — wait micro pullback", True
        return True, "Insufficient history — soft pass", False

    recent = df.iloc[-4:-1]
    had_pullback = False
    for _, bar in recent.iterrows():
        bar_vol = _f(bar, "volume_ratio", 1)
        bar_body = abs(_f(bar, "close") - _f(bar, "open")) / max(_f(bar, "high") - _f(bar, "low"), 1e-9)
        if bar_body <= 0.45 and bar_vol >= 0.85:
            had_pullback = True
            break
        if _b(bar, "near_ema_retest"):
            had_pullback = True
            break

    if strong_impulse and not had_pullback:
        return False, "FOMO impulse — wait small reclaim", True

    if had_pullback and (candle.get("confirms_buy") if side == "bull" else candle.get("confirms_sell")):
        return True, "Pullback then reclaim confirm", False

    if had_pullback and vol >= float(getattr(config, "TREND_MIN_VOLUME", 1.05)):
        return True, "Post-pullback volume return", False

    if not strong_impulse and vol >= 1.0:
        return True, "Controlled entry (no impulse chase)", False

    return False, "Entry timing — need micro pullback", strong_impulse


def _is_trend_continuation_context(
    structure: dict,
    market_type: dict | None,
    regime_intel: dict | None,
    side: str,
) -> bool:
    state = (structure.get("market_state") or "").lower()
    mt = market_type or {}
    ri = regime_intel or {}

    if not ri.get("prefer_continuation", False) and not ri.get("is_trending"):
        if state not in _TREND_CONT_STATES:
            return False

    bull_cont = state in ("trend_continuation_bull", "strong_bull_continuation", "bull_pullback_retest")
    bear_cont = state in ("trend_continuation_bear", "strong_bear_continuation", "bear_pullback_retest")

    if side == "bull":
        return bool(
            bull_cont
            or mt.get("market_type_id") == "trending_bull"
            or (mt.get("is_trending") and "bull" in state)
        )
    return bool(
        bear_cont
        or mt.get("market_type_id") == "trending_bear"
        or (mt.get("is_trending") and "bear" in state)
    )


def evaluate_trend_entry_quality(
    df: pd.DataFrame | None,
    row: pd.Series,
    candle: dict,
    structure: dict,
    *,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    research: dict | None = None,
    market_type: dict | None = None,
    regime_intel: dict | None = None,
    forming_intel: dict | None = None,
    side: str = "bull",
) -> dict[str, Any]:
    """
    Score trend continuation entry quality (0–7). Used for confidence caps.
    """
    vol = _f(row, "volume_ratio", 1)
    exceptions = _volume_exceptions(candle, smart_money, row)
    factors: list[str] = []
    blocks: list[str] = []

    min_vol = float(getattr(config, "TREND_MIN_VOLUME", 1.05))
    block_vol = float(getattr(config, "TREND_BLOCK_VOLUME", 1.0))

    if vol >= min_vol:
        factors.append(f"Volume {vol:.2f}x")
    elif vol >= block_vol:
        blocks.append(f"Volume {vol:.2f}x below {min_vol}x trend minimum")
    elif exceptions:
        factors.append(f"Volume exception ({exceptions[0]}) {vol:.2f}x")
    else:
        blocks.append(f"Low volume {vol:.2f}x — no trend entry")

    ok, note = _momentum_expansion(row, df, research, forming_intel)
    if ok:
        factors.append(note)

    ok, note = _delta_confirmation(side, derivatives)
    if ok:
        factors.append(note)

    ok, note = _oi_support(side, derivatives, vol)
    if ok:
        factors.append(note)

    ok, note = _ema_reclaim_quality(row, side)
    if ok:
        factors.append(note)

    timing_ok, timing_note, is_fomo = _micro_pullback_ready(df, row, side, candle)
    if timing_ok:
        factors.append(timing_note)
    elif is_fomo:
        blocks.append(timing_note)

    quality_keys = ("volume", "delta", "oi", "momentum", "reclaim", "rejection", "pullback", "exception")
    quality_count = sum(1 for f in factors if any(k in f.lower() for k in quality_keys))

    score = len(factors)
    min_req = int(getattr(config, "TREND_MIN_CONFIRMATIONS", 3))
    passed = len(blocks) == 0 and score >= min_req and quality_count >= 2

    return {
        "side": side,
        "score": score,
        "quality_count": quality_count,
        "min_required": min_req,
        "factors": factors[:8],
        "blocks": blocks,
        "volume_exceptions": exceptions,
        "timing_ok": timing_ok,
        "is_fomo": is_fomo,
        "passed": passed,
        "volume_ratio": round(vol, 2),
    }


def _confidence_cap(score: int, quality_count: int, passed: bool) -> float:
    if passed and score >= 5 and quality_count >= 3:
        return float(getattr(config, "TREND_CONF_CAP_STRONG", 84))
    if passed and score >= 4:
        return float(getattr(config, "TREND_CONF_CAP_MEDIUM", 76))
    if score >= 2:
        return float(getattr(config, "TREND_CONF_CAP_WEAK", 68))
    return float(getattr(config, "TREND_CONF_CAP_FAIL", 58))


def apply_trend_filter_engine(
    action: str,
    confidence: float,
    bull: float,
    bear: float,
    *,
    df: pd.DataFrame | None,
    row: pd.Series,
    candle: dict,
    structure: dict,
    research: dict | None = None,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    market_type: dict | None = None,
    regime_intel: dict | None = None,
    forming_intel: dict | None = None,
    enabled: bool | None = None,
) -> tuple[str, float, float, float, dict[str, Any]]:
    """
    Gate trend continuation entries. Returns action, confidence, bull, bear, meta.
    """
    use_filter = enabled if enabled is not None else getattr(config, "TREND_FILTER_ENABLED", True)
    meta: dict[str, Any] = {"enabled": use_filter, "applied": False, "notes": []}

    if not use_filter or not _is_trade(action):
        meta["skipped"] = "not_trade_or_disabled"
        return action, confidence, bull, bear, meta

    side = "bull" if "BUY" in action else "bear"
    ri = regime_intel or {}

    if ri.get("prefer_fade") or ri.get("is_range"):
        meta["skipped"] = "range_regime"
        return action, confidence, bull, bear, meta

    is_trend_ctx = _is_trend_continuation_context(structure, market_type, ri, side)
    state = (structure.get("market_state") or "").lower()
    if not is_trend_ctx and not state.startswith("trend"):
        meta["skipped"] = "not_trend_continuation"
        return action, confidence, bull, bear, meta

    meta["applied"] = True
    quality = evaluate_trend_entry_quality(
        df,
        row,
        candle,
        structure,
        derivatives=derivatives,
        smart_money=smart_money,
        research=research,
        market_type=market_type,
        regime_intel=ri,
        forming_intel=forming_intel,
        side=side,
    )
    meta["quality"] = quality
    cap = _confidence_cap(quality["score"], quality["quality_count"], quality["passed"])

    if side == "bull":
        bull = min(bull, cap)
        if "BUY" in action:
            confidence = min(confidence, bull)
    else:
        bear = min(bear, cap)
        if "SELL" in action:
            confidence = min(confidence, bear)

    meta["confidence_cap"] = cap

    if not quality["passed"]:
        for b in quality["blocks"]:
            meta["notes"].append(b)
        if confidence >= config.CONFIDENCE_WATCHLIST:
            action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
            meta["notes"].append("Trend filter — watchlist (weak continuation)")
        else:
            action = "WAIT"
            confidence = min(max(bull, bear), config.CONFIDENCE_WAIT_MAX)
            meta["notes"].append("Trend filter — blocked weak continuation")
        meta["passed"] = False
    else:
        meta["passed"] = True
        meta["notes"].append(
            f"Trend quality {quality['score']}/{quality['min_required']} — cap {cap:.0f}%"
        )

    return action, confidence, bull, bear, meta
