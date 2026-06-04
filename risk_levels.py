"""ATR + swing SL with adaptive TP1/TP2 (volatility + market regime)."""

from typing import Any, Optional, Tuple

import pandas as pd

import config

_RANGE_STATES = frozenset(
    {
        "range_bound",
        "consolidation",
        "chop",
        "sideways",
        "neutral_range",
        "range_chop",
    }
)


def _clamp_risk(price: float, risk: float) -> float:
    lo = price * (config.MIN_SL_PCT / 100)
    hi = price * (config.MAX_SL_PCT / 100)
    return max(lo, min(hi, risk))


def _tp_multipliers(
    row: pd.Series,
    structure: dict | None,
    market_type: dict | None,
    is_buy: bool | None = None,
) -> tuple[float, float, str]:
    """
    ATR-adaptive R multiples for TP1 and TP2.
    Low vol / range → tighter targets; high vol trend → wider targets.
    """
    atr_pct = float(row.get("atr_pct", 0) or 0)
    if atr_pct <= 0:
        atr = float(row.get("atr", 0) or 0)
        close = float(row.get("close", 1) or 1)
        atr_pct = (atr / close * 100) if close else 1.0

    structure = structure or {}
    market_type = market_type or {}
    state = (structure.get("market_state") or "").lower()
    type_id = market_type.get("market_type_id", "")
    is_range = type_id in ("range", "choppy") or any(s in state for s in _RANGE_STATES)
    is_trend = bool(market_type.get("is_trending")) or type_id.startswith("trending")

    if atr_pct < 0.65:
        tp1_r, tp2_r = 1.35, 1.9
        note = "Low ATR — tight TP"
    elif is_range or type_id == "choppy":
        tp1_r, tp2_r = 1.5, 2.1
        note = "Range/chop — conservative TP"
    elif atr_pct >= 1.35 and is_trend:
        tp1_r, tp2_r = 2.2, 3.6
        note = "High ATR trend — extended TP"
    elif is_trend:
        tp1_r, tp2_r = 1.9, 2.9
        note = "Trending — standard-wide TP"
    else:
        tp1_r, tp2_r = 1.65, 2.4
        note = "Normal volatility TP"

    if getattr(config, "TP2_REACH_TUNE_ENABLED", True):
        tp2_r, tune_note = _apply_tp2_reach_tune(row, structure, tp2_r, is_buy)
        if tune_note:
            note = f"{note} · {tune_note}"

    return tp1_r, tp2_r, note


def _apply_tp2_reach_tune(
    row: pd.Series,
    structure: dict,
    tp2_r: float,
    is_buy: bool | None,
) -> tuple[float, str]:
    """
    Targeted TP2 reach — closer targets except protected bull continuation.
    Does not change SL or TP1.
    """
    state = (structure.get("market_state") or "").lower()
    atr_pct = float(row.get("atr_pct", 0) or 0)
    notes: list[str] = []

    protected_bull_cont = is_buy is not False and state in (
        "trend_continuation_bull",
        "strong_bull_continuation",
    )
    protected_bull_pb = is_buy is not False and state == "bull_pullback_retest"

    if protected_bull_cont:
        notes.append("bull continuation TP2 unchanged")
    elif is_buy is not False and protected_bull_pb:
        notes.append("bull pullback TP2 unchanged")
    elif is_buy is False and state in ("bear_pullback_retest", "overbought_rejection_setup"):
        tp2_r = min(tp2_r, 2.12)
        notes.append("bear pullback closer TP2")
    elif atr_pct < 0.65:
        tp2_r = min(tp2_r, float(getattr(config, "TP2_LOW_VOL_MAX", 1.95)))
        notes.append("low-vol closer TP2")

    tp2_r = max(1.55, min(tp2_r, 3.6))
    return tp2_r, " · ".join(notes) if notes else ""


def compute_trade_levels(
    row: pd.Series,
    action: str,
    price: float,
    structure: dict | None = None,
    market_type: dict | None = None,
    sr_entry: dict | None = None,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    Returns entry, stop_loss, take_profit_1, take_profit_2, risk_reward.
    """
    if action == "WAIT" or not any(x in action for x in ("BUY", "SELL")):
        return None, None, None, None, None

    atr = float(row.get("atr", 0) or 0) or price * 0.012
    entry = round(price, 2)
    is_buy = "BUY" in action
    tp1_r, tp2_r, _ = _tp_multipliers(row, structure, market_type, is_buy=is_buy)

    swing_low = row.get("swing_low")
    swing_high = row.get("swing_high")

    zone_sl = None
    if sr_entry and sr_entry.get("sl_zone_price") and getattr(config, "SR_ENTRY_ENABLED", True):
        try:
            from sr_entry_engine import zone_stop_loss

            zone_sl = zone_stop_loss(entry, is_buy, sr_entry, row)
        except Exception:
            zone_sl = None

    if is_buy:
        sl = max(
            entry - config.ATR_SL_MULTIPLIER * atr,
            float(swing_low) * (1 - config.SWING_SL_BUFFER) if not pd.isna(swing_low) else entry - atr,
        )
        if zone_sl is not None and zone_sl < entry:
            sl = min(sl, zone_sl)
        if sl >= entry:
            sl = entry - _clamp_risk(entry, config.ATR_SL_MULTIPLIER * atr)
        risk = _clamp_risk(entry, entry - sl)
        stop_loss = round(entry - risk, 2)
        tp1 = round(entry + risk * tp1_r, 2)
        tp2 = round(entry + risk * tp2_r, 2)
    else:
        sl = min(
            entry + config.ATR_SL_MULTIPLIER * atr,
            float(swing_high) * (1 + config.SWING_SL_BUFFER) if not pd.isna(swing_high) else entry + atr,
        )
        if zone_sl is not None and zone_sl > entry:
            sl = max(sl, zone_sl)
        if sl <= entry:
            sl = entry + _clamp_risk(entry, config.ATR_SL_MULTIPLIER * atr)
        risk = _clamp_risk(entry, sl - entry)
        stop_loss = round(entry + risk, 2)
        tp1 = round(entry - risk * tp1_r, 2)
        tp2 = round(entry - risk * tp2_r, 2)

    rr = round(abs(tp1 - entry) / abs(entry - stop_loss), 2) if stop_loss != entry else None
    return entry, stop_loss, tp1, tp2, rr


def tp_context_note(row: pd.Series, structure: dict | None, market_type: dict | None) -> str:
    _, _, note = _tp_multipliers(row, structure, market_type)
    return note
