"""
Pullback Precision Engine — smarter retest timing and zone quality.

Sequence: pullback → support hold → reclaim → momentum return → entry.
Skips pure trend_continuation (protected edge). Does NOT modify exits.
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
_TREND_CONT_ONLY = frozenset(
    {
        "trend_continuation_bull",
        "trend_continuation_bear",
        "strong_bull_continuation",
        "strong_bear_continuation",
    }
)

_ZONE_KEYS = (
    "ema20_reclaim",
    "volume_recovery",
    "liquidity_sweep",
    "structure_pivot",
    "delta_improvement",
    "oi_support",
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


def _body_ratio(row: pd.Series, candle: dict) -> float:
    br = float(candle.get("body_ratio", 0) or 0)
    if br > 0:
        return br
    o, h, l, c = _f(row, "open"), _f(row, "high"), _f(row, "low"), _f(row, "close")
    return abs(c - o) / max(h - l, 1e-9)


def is_pullback_retest_setup(structure: dict, side: str) -> bool:
    state = (structure.get("market_state") or "").lower()
    if state in _TREND_CONT_ONLY:
        return False
    if side == "bull":
        return state in _PULLBACK_BULL or ("retest" in state and "bull" in state)
    return state in _PULLBACK_BEAR or ("retest" in state and "bear" in state)


def is_protected_trend_continuation(structure: dict) -> bool:
    """Pure continuation — trend filter handles; do not over-filter."""
    return (structure.get("market_state") or "") in _TREND_CONT_ONLY


def _trend_strength_tier(
    row: pd.Series,
    structure: dict,
    market_type: dict | None,
) -> str:
    ts = _f(row, "trend_strength", 0)
    vol = _f(row, "volume_ratio", 1)
    mt = market_type or {}
    stack = _b(row, "ema_stack_bull") or _b(row, "ema_stack_bear")
    strong_thresh = float(getattr(config, "PULLBACK_STRONG_TREND_STRENGTH", 0.12))

    if (ts >= strong_thresh and stack and vol >= 1.08) or mt.get("market_type_id", "").startswith("trending"):
        if ts >= strong_thresh * 0.85:
            return "strong"
    if ts < config.TREND_STRENGTH_MIN or vol < 0.95:
        return "weak"
    return "normal"


def _min_zone_score(tier: str) -> tuple[int, int]:
    """Returns (high_trade_min, watchlist_min) zone factor counts."""
    if tier == "strong":
        return (
            int(getattr(config, "PULLBACK_STRONG_TREND_HIGH", 3)),
            int(getattr(config, "PULLBACK_STRONG_TREND_MED", 2)),
        )
    if tier == "weak":
        return (
            int(getattr(config, "PULLBACK_WEAK_TREND_HIGH", 5)),
            int(getattr(config, "PULLBACK_WEAK_TREND_MED", 4)),
        )
    return (
        int(getattr(config, "PULLBACK_ZONE_HIGH_MIN", 3)),
        int(getattr(config, "PULLBACK_ZONE_MEDIUM_MIN", 2)),
    )


def _bear_squeeze_trap_risk(
    row: pd.Series,
    candle: dict,
    structure: dict,
    smart_money: dict | None,
    derivatives: dict | None,
) -> tuple[bool, list[str]]:
    """Bear trap / failed breakdown / short squeeze — downgrade or block SELL."""
    sm = smart_money or {}
    risks: list[str] = []
    trap = (candle.get("fake_trap_type") or "").lower()
    rsi = _f(row, "rsi", 50)

    if trap in ("bull_trap", "longs_trap"):
        risks.append("bull_trap_short_squeeze")
    if trap in ("bear_trap", "shorts_trap"):
        risks.append("bear_trap_bounce_risk")
    if bool(candle.get("fake_breakout")) and trap.endswith("_trap"):
        risks.append(f"liquidity_trap_{trap}")

    if rsi <= float(getattr(config, "BEAR_SQUEEZE_RSI_MAX", 42)) and _b(row, "trend_bull"):
        risks.append("oversold_bounce_squeeze_risk")

    if sm.get("institutional_bias") == "Bullish":
        risks.append("institutional_bull_bias")

    squeeze_pct = float(sm.get("liquidity_sweep_risk_pct", 0) or 0)
    if squeeze_pct >= 55 and trap in ("bull_trap", "longs_trap", ""):
        risks.append("elevated_sweep_squeeze")

    state = (structure.get("market_state") or "").lower()
    if state in ("oversold_bounce_setup", "panic_dump_oversold"):
        risks.append("oversold_state_short_risk")

    return len(risks) >= 1, risks


def _failed_breakdown_reclaim(
    df: pd.DataFrame | None,
    row: pd.Series,
) -> tuple[bool, str]:
    """Breakdown failed — price reclaimed above support (bad for shorts)."""
    if df is None or len(df) < 3:
        return False, ""
    support = _f(row, "support")
    if support <= 0:
        return False, ""
    close = _f(row, "close")
    broke_below = False
    for i in range(-4, 0):
        bar = df.iloc[i]
        if _f(bar, "low") < support * 0.997:
            broke_below = True
            break
    if broke_below and close > support * 1.001:
        return True, "Failed breakdown — reclaimed above support"
    return False, ""


def _bear_breakdown_reclaim(row: pd.Series, candle: dict, df: pd.DataFrame | None) -> tuple[bool, str]:
    """Bearish reclaim: rejected at EMA/resistance after pullback up."""
    close = _f(row, "close")
    ema20 = _f(row, "ema_fast")
    resistance = _f(row, "resistance")
    buffer = float(getattr(config, "PULLBACK_RECLAIM_BUFFER", 1.001))
    upper_wick = _f(row, "upper_wick_ratio", 0)
    patterns = " ".join(candle.get("patterns") or []).lower()

    at_resistance = resistance > 0 and close <= resistance * 1.002 and close >= resistance * 0.996
    below_ema = close <= ema20 * (2 - buffer)

    if candle.get("confirms_sell") and below_ema:
        return True, "Bearish breakdown reclaim"
    if upper_wick >= config.REJECTION_WICK_RATIO * 0.88 and (at_resistance or below_ema):
        return True, "Bearish rejection wick at resistance"
    if "bearish rejection" in patterns or "shooting star" in patterns:
        return True, "Bearish rejection pattern"

    failed, note = _failed_breakdown_reclaim(df, row)
    if failed:
        return False, note  # caller treats as block not reclaim

    return False, ""


def _bear_rejection_wick(row: pd.Series, candle: dict) -> tuple[bool, str]:
    upper_wick = _f(row, "upper_wick_ratio", 0)
    patterns = " ".join(candle.get("patterns") or []).lower()
    if upper_wick >= config.REJECTION_WICK_RATIO * 0.85:
        return True, "Upper rejection wick"
    if candle.get("confirms_sell") or "bearish rejection" in patterns:
        return True, "Bearish rejection confirm"
    return False, ""


def _falling_pullback(df: pd.DataFrame | None, row: pd.Series, side: str, candle: dict) -> tuple[bool, str]:
    """True when price still actively pulling back — do not enter."""
    close = _f(row, "close")
    open_ = _f(row, "open")
    bearish_bar = close < open_
    bullish_bar = close > open_

    if side == "bull":
        if bearish_bar and close < _f(row, "ema_fast"):
            return True, "Still in falling pullback (bearish bar below EMA20)"
        if df is not None and len(df) >= 2:
            prev = df.iloc[-2]
            if close < _f(prev, "close") and close < _f(row, "ema_slow") * 1.001:
                return True, "Pullback still declining vs prior close"
    else:
        if bullish_bar and close > _f(row, "ema_fast"):
            return True, "Still in rising pullback (bullish bar above EMA20)"
        if df is not None and len(df) >= 2:
            prev = df.iloc[-2]
            if close > _f(prev, "close") and close > _f(row, "ema_slow") * 0.999:
                return True, "Pullback still rising vs prior close"

    return False, ""


def _support_hold(row: pd.Series, side: str, df: pd.DataFrame | None) -> tuple[bool, str]:
    support = _f(row, "support")
    ema50 = _f(row, "ema_slow")
    low = _f(row, "low")
    high = _f(row, "high")

    if side == "bull":
        held = low >= min(support, ema50) * 0.998 if support > 0 else low >= ema50 * 0.996
        if held or _b(row, "near_ema_retest"):
            return True, "Support / EMA hold on pullback"
        if df is not None and len(df) >= 3:
            lows = [_f(df.iloc[i], "low") for i in range(-3, 0)]
            if len(lows) >= 2 and lows[-1] >= lows[-2] * 0.999:
                return True, "Higher low forming at support"
    else:
        held = high <= max(_f(row, "resistance"), ema50) * 1.002 if _f(row, "resistance") > 0 else high <= ema50 * 1.004
        if held or _b(row, "near_ema_retest"):
            return True, "Resistance / EMA hold on pullback"
        if df is not None and len(df) >= 3:
            highs = [_f(df.iloc[i], "high") for i in range(-3, 0)]
            if len(highs) >= 2 and highs[-1] <= highs[-2] * 1.001:
                return True, "Lower high forming at resistance"

    return False, ""


def _reclaim_candle(row: pd.Series, candle: dict, side: str) -> tuple[bool, str]:
    close = _f(row, "close")
    ema20 = _f(row, "ema_fast")
    buffer = float(getattr(config, "PULLBACK_RECLAIM_BUFFER", 1.001))

    if side == "bull":
        if close >= ema20 * buffer and candle.get("confirms_buy"):
            return True, "Bullish reclaim candle"
        if close >= ema20 * buffer and _f(row, "lower_wick_ratio", 0) >= config.REJECTION_WICK_RATIO * 0.9:
            return True, "Reclaim with rejection wick"
    else:
        if close <= ema20 * (2 - buffer) and candle.get("confirms_sell"):
            return True, "Bearish reclaim candle"
        if close <= ema20 * (2 - buffer) and _f(row, "upper_wick_ratio", 0) >= config.REJECTION_WICK_RATIO * 0.9:
            return True, "Reclaim with rejection wick"

    return False, ""


def _momentum_return(row: pd.Series, candle: dict, side: str, df: pd.DataFrame | None) -> tuple[bool, str]:
    vol = _f(row, "volume_ratio", 1)
    rsi = _f(row, "rsi", 50)
    min_vol = float(getattr(config, "PULLBACK_VOL_RECOVERY", 1.05))

    if vol >= min_vol:
        if side == "bull" and rsi >= 45 and _b(row, "trend_bull"):
            return True, f"Momentum return vol {vol:.2f}x"
        if side == "bear" and rsi <= 55 and _b(row, "trend_bear"):
            return True, f"Momentum return vol {vol:.2f}x"

    if df is not None and len(df) >= 3:
        hist_now = _f(row, "macd_hist", 0)
        hist_prev = _f(df.iloc[-2], "macd_hist", 0)
        if side == "bull" and hist_now > hist_prev and hist_now > 0:
            return True, "MACD momentum turning up"
        if side == "bear" and hist_now < hist_prev and hist_now < 0:
            return True, "MACD momentum turning down"

    return False, ""


def _first_impulse_after_pullback(
    df: pd.DataFrame | None,
    row: pd.Series,
    candle: dict,
    side: str,
) -> tuple[bool, str]:
    """Block first strong impulse bar after pullback without stabilization."""
    if df is None or len(df) < 4:
        return False, ""

    body = _body_ratio(row, candle)
    vol = _f(row, "volume_ratio", 1)
    strong_impulse = body >= 0.52 and vol >= 1.12

    if not strong_impulse:
        return False, ""

    recent = df.iloc[-4:-1]
    had_pullback = False
    for _, bar in recent.iterrows():
        bar_body = abs(_f(bar, "close") - _f(bar, "open")) / max(_f(bar, "high") - _f(bar, "low"), 1e-9)
        if bar_body <= 0.42 or _b(bar, "near_ema_retest"):
            had_pullback = True
            break

    if not had_pullback:
        return False, ""

    # Stabilization = prior bar small body or reclaim already on previous bar
    prev = df.iloc[-2]
    prev_body = abs(_f(prev, "close") - _f(prev, "open")) / max(_f(prev, "high") - _f(prev, "low"), 1e-9)
    stabilized = prev_body <= 0.38 or _reclaim_candle(prev, summarize_row_light(prev), side)[0]

    if not stabilized:
        return True, "First impulse after pullback — wait micro stabilization"

    return False, ""


def summarize_row_light(row: pd.Series) -> dict:
    o, h, l, c = _f(row, "open"), _f(row, "high"), _f(row, "low"), _f(row, "close")
    rng = max(h - l, 1e-9)
    body = abs(c - o) / rng
    lower_wick = (min(o, c) - l) / rng
    upper_wick = (h - max(o, c)) / rng
    return {
        "body_ratio": body,
        "confirms_buy": c > o and lower_wick >= config.REJECTION_WICK_RATIO * 0.85,
        "confirms_sell": c < o and upper_wick >= config.REJECTION_WICK_RATIO * 0.85,
    }


def score_pullback_zone(
    row: pd.Series,
    candle: dict,
    structure: dict,
    *,
    df: pd.DataFrame | None = None,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    side: str = "bull",
) -> dict[str, Any]:
    """Score zone quality factors for pullback retest."""
    der = derivatives or {}
    sm = smart_money or {}
    factors: dict[str, bool] = {}
    notes: list[str] = []

    close = _f(row, "close")
    ema20 = _f(row, "ema_fast")
    vol = _f(row, "volume_ratio", 1)

    if side == "bull" and close >= ema20 * float(getattr(config, "PULLBACK_RECLAIM_BUFFER", 1.001)):
        factors["ema20_reclaim"] = True
        notes.append("EMA20 reclaim")
    elif side == "bear" and close <= ema20 * (2 - float(getattr(config, "PULLBACK_RECLAIM_BUFFER", 1.001))):
        factors["ema20_reclaim"] = True
        notes.append("EMA20 bear reclaim")

    if side == "bear":
        rej, _ = _bear_rejection_wick(row, candle)
        if rej:
            factors["bear_rejection"] = True
            notes.append("Bearish rejection wick")

    if vol >= float(getattr(config, "PULLBACK_VOL_RECOVERY", 1.05)):
        factors["volume_recovery"] = True
        notes.append(f"Volume recovery {vol:.2f}x")

    trap = (candle.get("fake_trap_type") or "").lower()
    sweep = float(sm.get("liquidity_sweep_risk_pct", 0) or 0)
    if trap in ("bear_trap", "shorts_trap") and side == "bull":
        factors["liquidity_sweep"] = True
        notes.append("Liquidity sweep success (bear trap)")
    elif trap in ("bull_trap", "longs_trap") and side == "bear":
        factors["liquidity_sweep"] = True
        notes.append("Liquidity sweep rejection (bull trap fade)")
    elif sweep >= 40 and sm.get("institutional_bias"):
        factors["liquidity_sweep"] = True
        notes.append("Sweep + institutional bias")

    if side == "bull" and (_b(row, "hl") or _b(row, "structure_bullish")):
        factors["structure_pivot"] = True
        notes.append("Higher low structure")
    elif side == "bear" and (_b(row, "ll") or _b(row, "structure_bearish")):
        factors["structure_pivot"] = True
        notes.append("Lower high structure")

    delta = der.get("delta_imbalance_pct")
    min_d = float(getattr(config, "PULLBACK_DELTA_MIN", 5.0))
    if delta is not None:
        if side == "bull" and delta >= min_d:
            factors["delta_improvement"] = True
            notes.append(f"Delta +{delta:.0f}%")
        elif side == "bear" and delta <= -min_d:
            factors["delta_improvement"] = True
            notes.append(f"Delta {delta:.0f}%")

    oi = der.get("oi_change_pct")
    if oi is not None and oi > 0 and vol >= 1.0:
        factors["oi_support"] = True
        notes.append(f"OI support +{oi:.1f}%")

    score = sum(1 for v in factors.values() if v)
    return {
        "zone_score": score,
        "zone_factors": factors,
        "zone_notes": notes[:8],
        "max_factors": len(_ZONE_KEYS),
    }


def evaluate_pullback_precision(
    df: pd.DataFrame | None,
    row: pd.Series,
    candle: dict,
    structure: dict,
    *,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    market_type: dict | None = None,
    side: str = "bull",
) -> dict[str, Any]:
    """Full pullback precision evaluation."""
    strict_bear = side == "bear" and getattr(config, "BEAR_PULLBACK_STRICT_ENABLED", True)
    trend_tier = _trend_strength_tier(row, structure, market_type)
    high_min, med_min = _min_zone_score(trend_tier)
    if strict_bear:
        high_min = max(high_min, int(getattr(config, "BEAR_PULLBACK_HIGH_MIN", 4)))
        med_min = max(med_min, int(getattr(config, "BEAR_PULLBACK_MED_MIN", 3)))
    zone = score_pullback_zone(
        row, candle, structure, df=df, derivatives=derivatives, smart_money=smart_money, side=side
    )

    blocks: list[str] = []
    sequence: list[str] = []
    squeeze_risk = False
    squeeze_notes: list[str] = []

    if strict_bear:
        squeeze_risk, squeeze_notes = _bear_squeeze_trap_risk(
            row, candle, structure, smart_money, derivatives
        )
        if squeeze_risk and len(squeeze_notes) >= 2:
            blocks.append(f"Short squeeze risk: {squeeze_notes[0]}")
        failed_bd, bd_note = _failed_breakdown_reclaim(df, row)
        if failed_bd:
            blocks.append(bd_note)

    falling, fall_note = _falling_pullback(df, row, side, candle)
    if strict_bear:
        reclaimed, reclaim_note = _bear_breakdown_reclaim(row, candle, df)
        if not reclaimed:
            reclaimed, reclaim_note = _reclaim_candle(row, candle, side)
    else:
        reclaimed, reclaim_note = _reclaim_candle(row, candle, side)
    if reclaimed:
        falling = False

    if falling:
        blocks.append(fall_note)

    held, hold_note = _support_hold(row, side, df)
    if held:
        sequence.append(hold_note)

    if reclaimed:
        sequence.append(reclaim_note)
    elif not falling:
        blocks.append("No reclaim candle yet — wait micro reclaim")

    momentum, mom_note = _momentum_return(row, candle, side, df)
    vol = _f(row, "volume_ratio", 1)
    momentum_ok = momentum or (reclaimed and vol >= float(getattr(config, "PULLBACK_VOL_RECOVERY", 1.05)))
    if momentum_ok:
        sequence.append(mom_note if momentum else f"Volume-backed reclaim {vol:.2f}x")
    elif reclaimed and not falling:
        blocks.append("Reclaim without momentum return")

    impulse, impulse_note = _first_impulse_after_pullback(df, row, candle, side)
    if impulse:
        blocks.append(impulse_note)

    sequence_complete = held and reclaimed and momentum_ok and not falling and not impulse
    zs = zone["zone_score"]

    if zs >= high_min and sequence_complete:
        quality_tier = "high"
    elif zs >= med_min and sequence_complete:
        quality_tier = "medium"
    elif zs >= med_min and reclaimed and held and not falling and not impulse:
        quality_tier = "medium"
    else:
        quality_tier = "low"

    passed = (
        quality_tier in ("high", "medium")
        and sequence_complete
        and not blocks
        and not (strict_bear and squeeze_risk and quality_tier != "high")
    ) or (
        trend_tier == "strong"
        and reclaimed
        and not falling
        and not impulse
        and zs >= int(getattr(config, "PULLBACK_STRONG_TREND_HIGH", 3))
        and not (strict_bear and squeeze_risk)
    )

    if strict_bear and quality_tier == "low":
        passed = False

    return {
        "side": side,
        "trend_tier": trend_tier,
        "zone": zone,
        "quality_tier": quality_tier,
        "sequence_complete": sequence_complete,
        "sequence_steps": sequence,
        "blocks": blocks,
        "passed": passed,
        "high_min": high_min,
        "med_min": med_min,
        "squeeze_risk": squeeze_risk,
        "squeeze_notes": squeeze_notes[:4],
        "strict_bear": strict_bear,
        "summary": (
            f"Pullback {quality_tier} — zone {zs}/{high_min} · "
            f"{'ready' if passed else 'wait'}"
        ),
    }


def apply_pullback_precision_engine(
    action: str,
    confidence: float,
    bull: float,
    bear: float,
    *,
    df: pd.DataFrame | None,
    row: pd.Series,
    candle: dict,
    structure: dict,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    market_type: dict | None = None,
    enabled: bool | None = None,
) -> tuple[str, float, float, float, dict[str, Any]]:
    """Apply pullback precision gate. Skips protected trend continuation."""
    use = enabled if enabled is not None else getattr(config, "PULLBACK_PRECISION_ENABLED", True)
    meta: dict[str, Any] = {"enabled": use, "applied": False, "notes": []}

    if not use or not _is_trade(action):
        meta["skipped"] = "not_trade_or_disabled"
        return action, confidence, bull, bear, meta

    if is_protected_trend_continuation(structure):
        meta["skipped"] = "protected_trend_continuation"
        return action, confidence, bull, bear, meta

    side = "bull" if "BUY" in action else "bear"
    if not is_pullback_retest_setup(structure, side):
        meta["skipped"] = "not_pullback_retest"
        return action, confidence, bull, bear, meta

    meta["applied"] = True
    ev = evaluate_pullback_precision(
        df, row, candle, structure,
        derivatives=derivatives, smart_money=smart_money, market_type=market_type, side=side,
    )
    meta["evaluation"] = ev
    meta["quality_tier"] = ev["quality_tier"]

    caps = {
        "high": float(getattr(config, "PULLBACK_CONF_CAP_HIGH", 84)),
        "medium": float(getattr(config, "PULLBACK_CONF_CAP_MED", 72)),
        "low": float(getattr(config, "PULLBACK_CONF_CAP_LOW", 62)),
    }
    cap = caps.get(ev["quality_tier"], caps["low"])

    if side == "bull":
        bull = min(bull, cap)
        if "BUY" in action:
            confidence = min(confidence, bull)
    else:
        bear = min(bear, cap)
        if "SELL" in action:
            confidence = min(confidence, bear)

    meta["confidence_cap"] = cap

    if ev["passed"]:
        meta["passed"] = True
        meta["notes"].append(ev["summary"])
        return action, confidence, bull, bear, meta

    for b in ev["blocks"]:
        meta["notes"].append(b)

    # Bear pullbacks: weak / high squeeze risk → WATCHLIST only
    if side == "bear" and getattr(config, "BEAR_PULLBACK_STRICT_ENABLED", True):
        high_squeeze = ev.get("squeeze_risk") and len(ev.get("squeeze_notes") or []) >= 2
        if ev["quality_tier"] == "low" or high_squeeze:
            action = "WATCHLIST SELL" if confidence >= config.CONFIDENCE_WATCHLIST else "WAIT"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 2)
            meta["notes"].append("Bear pullback — watchlist only (squeeze/weak zone)")
            meta["passed"] = False
            return action, confidence, bull, bear, meta

    if ev["quality_tier"] == "medium" and ev.get("sequence_complete"):
        action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
        confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
        meta["notes"].append("Pullback zone medium — watchlist until high quality")
        meta["passed"] = False
    elif ev["quality_tier"] == "low" or ev["blocks"]:
        if confidence >= config.CONFIDENCE_WATCHLIST:
            action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 2)
            meta["notes"].append("Pullback precision — watchlist only (low zone)")
        else:
            action = "WAIT"
            confidence = min(max(bull, bear), config.CONFIDENCE_WAIT_MAX)
            meta["notes"].append("Pullback precision — wait for reclaim sequence")
        meta["passed"] = False
    else:
        action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
        confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
        meta["notes"].append("Pullback precision — watchlist (awaiting confirmation)")
        meta["passed"] = False

    return action, confidence, bull, bear, meta
