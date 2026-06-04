"""
Smart signal lifecycle — re-analyze every minute, invalidate stale setups,
issue fresh signals when structure/confidence materially improves (anti-spam).
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

import config
from points_utils import calc_points_from_action, valid_price
from signal_conviction import evaluate_signal_conviction, minutes_since_entry

_ACTIVE_FILE = os.getenv("ACTIVE_SIGNAL_FILE", "data/active_signal.json")
_file_lock = threading.Lock()

_CHOP_STATES = frozenset(
    {
        "range_bound",
        "consolidation",
        "chop",
        "sideways",
        "neutral_range",
    }
)


def _load() -> dict:
    if not os.path.exists(_ACTIVE_FILE):
        return {}
    try:
        with _file_lock:
            with open(_ACTIVE_FILE, encoding="utf-8") as f:
                return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save(data: dict) -> None:
    def _json_safe(v: Any) -> Any:
        """Recursively convert pandas/numpy scalars to JSON-native values."""
        if isinstance(v, dict):
            return {str(k): _json_safe(val) for k, val in v.items()}
        if isinstance(v, (list, tuple, set)):
            return [_json_safe(x) for x in v]
        if isinstance(v, pd.Timestamp):
            return v.isoformat()
        if isinstance(v, (pd.Series,)):
            return _json_safe(v.to_dict())
        # Handle numpy scalar-like objects (np.bool_, np.int64, np.float64, etc.)
        if hasattr(v, "item") and callable(getattr(v, "item")):
            try:
                return _json_safe(v.item())
            except Exception:
                pass
        return v

    os.makedirs(os.path.dirname(_ACTIVE_FILE) or ".", exist_ok=True)
    with _file_lock:
        with open(_ACTIVE_FILE, "w", encoding="utf-8") as f:
            json.dump(_json_safe(data), f, indent=2)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _candle_time_to_iso(candle_time: str) -> str:
    dt = _parse_ts(str(candle_time).replace(" ", "T") if candle_time and "T" not in str(candle_time) else str(candle_time))
    return dt.isoformat() if dt else _utc_now_iso()


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _hours_since(ts: str) -> float:
    dt = _parse_ts(ts)
    if not dt:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0


def _minutes_since(ts: str) -> float:
    dt = _parse_ts(ts)
    if not dt:
        return 99999.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).total_seconds() / 60.0


def _is_trade(action: str) -> bool:
    if not action or action == "WAIT" or "WATCHLIST" in action:
        return False
    return "BUY" in action or "SELL" in action


def _side(action: str) -> str:
    return "BUY" if "BUY" in action else "SELL"


def _display_action(action: str) -> str:
    if "STRONG BUY" in action:
        return "STRONG BUY"
    if "EARLY BUY" in action:
        return "EARLY BUY"
    if "BUY" in action:
        return "BUY"
    if "STRONG SELL" in action:
        return "STRONG SELL"
    if "EARLY SELL" in action:
        return "EARLY SELL"
    if "SELL" in action:
        return "SELL"
    return action


@dataclass
class LifecycleResult:
    action: str
    confidence_pct: float
    entry: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    take_profit_2: Optional[float] = None
    risk_reward: Optional[float] = None
    signal_locked: bool = False
    signal_status: str = "WAIT"
    health: str = "neutral"
    is_active: bool = False
    live_confidence: float = 0.0
    entry_confidence: float = 0.0
    weakening_reasons: list[str] = field(default_factory=list)
    lifecycle: dict = field(default_factory=dict)
    telegram_weakening: Optional[dict] = None
    telegram_exit: Optional[dict] = None
    telegram_events: list[dict] = field(default_factory=list)
    smart_money: dict = field(default_factory=dict)
    trade_management: dict = field(default_factory=dict)
    closed_event: Optional[str] = None


def _points_pnl(side: str, entry: float, price: float) -> float:
    pts = calc_points_from_action("BUY" if side == "BUY" else "SELL", entry, price)
    return pts if pts is not None else 0.0


def _sl_distance_label(side: str, entry: float, sl: float, price: float) -> str:
    risk = abs(entry - sl)
    if risk <= 0:
        return "unknown"
    if side == "BUY":
        dist = price - sl
    else:
        dist = sl - price
    ratio = dist / risk
    if ratio >= 1.2:
        return "safe"
    if ratio >= 0.5:
        return "medium"
    return "danger"


def _check_price_events(active: dict, live_price: float) -> tuple[Optional[str], dict, list[dict]]:
    side = active["side"]
    entry = float(active["entry"])
    sl = float(active["stop_loss"])
    tp1 = float(active["take_profit"])
    tp2 = float(active.get("take_profit_2") or tp1)

    pnl = _points_pnl(side, entry, live_price)
    active["current_pnl_points"] = pnl
    active["max_profit_points"] = max(active.get("max_profit_points", 0), pnl)
    active["max_drawdown_points"] = min(active.get("max_drawdown_points", 0), pnl)

    price_events: list[dict] = []

    if side == "BUY":
        if live_price <= sl:
            return "sl_hit", active, price_events
        if live_price >= tp2 and not active.get("tp2_hit"):
            active["tp2_hit"] = True
            active["tp1_hit"] = True
            price_events.append({"event": "tp2_hit", "side": side, "price": live_price})
        elif live_price >= tp1 and not active.get("tp1_hit"):
            active["tp1_hit"] = True
            price_events.append({"event": "tp1_hit", "side": side, "price": live_price})
    else:
        if live_price >= sl:
            return "sl_hit", active, price_events
        if live_price <= tp2 and not active.get("tp2_hit"):
            active["tp2_hit"] = True
            active["tp1_hit"] = True
            price_events.append({"event": "tp2_hit", "side": side, "price": live_price})
        elif live_price <= tp1 and not active.get("tp1_hit"):
            active["tp1_hit"] = True
            price_events.append({"event": "tp1_hit", "side": side, "price": live_price})

    return None, active, price_events


def _live_confidence(side: str, bull_score: float, bear_score: float) -> float:
    return bull_score if side == "BUY" else bear_score


def _dynamic_live_confidence(
    active: dict,
    side: str,
    bull_score: float,
    bear_score: float,
    monitor: dict | None = None,
) -> float:
    """
    Adaptive live confidence — decays on weakening, never stays static at entry.
    High-quality entries get grace-period patience (institutional conviction).
    """
    entry = float(active.get("entry_confidence", 0) or 0)
    tier = active.get("entry_quality_tier") or "medium"
    base = bull_score if side == "BUY" else bear_score
    pnl = float(active.get("current_pnl_points", 0) or 0)
    monitor = monitor or {}

    mins = minutes_since_entry(active) if getattr(config, "CONVICTION_ENABLED", True) else 999.0
    grace = float(getattr(config, "CONVICTION_STRONG_GRACE_MINUTES", 18))
    if tier != "high" and entry < config.CONFIDENCE_STRONG:
        grace = float(getattr(config, "CONVICTION_GRACE_MINUTES", 12))
    in_grace = mins < grace

    live = base * (0.96 if in_grace else 0.92)
    decay = 0.0
    max_decay = float(getattr(config, "CONVICTION_FIRST_CANDLE_MAX_DECAY", 8)) if in_grace else 24.0

    row = monitor.get("forming_row")
    if row is not None and len(row):
        vol = float(row.get("volume_ratio", 1) or 1)
        if vol < 0.5:
            decay += 18 if not in_grace else 6
        elif vol < 0.75:
            decay += 12 if not in_grace else 4
        elif vol < 1.0:
            decay += 6 if not in_grace else 2

    closed_row = monitor.get("closed_row")
    if closed_row is not None and len(closed_row):
        vol_c = float(closed_row.get("volume_ratio", 1) or 1)
        if vol_c < 0.85 and not in_grace:
            decay += 4

    candle = monitor.get("forming_candle") or monitor.get("candle") or {}
    patterns = candle.get("patterns") or []
    if side == "BUY":
        if candle.get("confirms_sell") or any("bearish rejection" in (p or "").lower() for p in patterns):
            decay += 16 if not in_grace else 5
    elif side == "SELL":
        if candle.get("confirms_buy") or any("bullish rejection" in (p or "").lower() for p in patterns):
            decay += 16 if not in_grace else 5

    if any("doji" in (p or "").lower() for p in patterns):
        decay += 5 if not in_grace else 2

    structure = monitor.get("structure") or {}
    if _is_chop_market(structure, closed_row) and not in_grace:
        decay += 10

    research = monitor.get("research") or {}
    intel = research.get("market_intel") or {}
    if intel.get("edge_score", 50) < 45 and not in_grace:
        decay += 8

    if pnl > 0:
        live += min(10, pnl / 40)
    else:
        live += max(-16, pnl / 35)
        if not in_grace:
            decay += min(8, abs(pnl) / 50)

    live -= min(decay, max_decay)

    if in_grace and entry >= config.CONFIDENCE_STRONG:
        floor = float(getattr(config, "CONVICTION_STRONG_LIVE_FLOOR", 52))
        live = max(live, min(entry - 12, floor))
    elif in_grace:
        live = max(live, entry - 18)

    if decay >= 8 and not in_grace:
        live = min(live, base - min(decay * 0.4, 18))
    if decay >= 14 and not in_grace:
        live = min(live, entry - min(18, decay * 0.6))
    if pnl < 0 and decay >= 6 and not in_grace:
        live = min(live, max(base, entry) - 6)

    if pnl < -30 and base < config.CONFIDENCE_TRADE:
        live = min(live, config.CONFIDENCE_TRADE - 5)

    return round(max(48.0, min(89.0, live)), 1)


def _is_chop_market(structure: dict, closed_row: pd.Series | None) -> bool:
    state = (structure.get("market_state") or "").lower()
    if any(k in state for k in _CHOP_STATES):
        return True
    if closed_row is not None and len(closed_row):
        trend = abs(float(closed_row.get("trend_strength", 0) or 0))
        vol = float(closed_row.get("volume_ratio", 1) or 1)
        if trend < config.TREND_STRENGTH_MIN * 0.6 and vol < 1.05:
            return True
    return False


def _structure_materially_changed(active: dict, structure: dict, closed_row: pd.Series | None) -> bool:
    prev_state = (active.get("entry_market_state") or "").lower()
    cur_state = (structure.get("market_state") or "").lower()
    if prev_state and cur_state and prev_state != cur_state:
        return True
    prev_bias = active.get("entry_structure_bias") or ""
    cur_bias = str(structure.get("structure_bias") or "")
    if closed_row is not None and len(closed_row):
        cur_bias = str(closed_row.get("structure_bias", cur_bias))
    if prev_bias and cur_bias and prev_bias != cur_bias:
        return True
    side = active.get("side", "BUY")
    if side == "BUY" and structure.get("strong_bear_continuation"):
        return True
    if side == "SELL" and structure.get("strong_bull_continuation"):
        return True
    return False


def _weakening_reasons(
    side: str,
    entry_conf: float,
    live_conf: float,
    monitor: dict,
) -> list[str]:
    reasons: list[str] = []
    drop = entry_conf - live_conf
    structure = monitor.get("structure") or {}
    closed_row = monitor.get("closed_row")

    if drop >= 12:
        reasons.append(f"confidence dropped {entry_conf:.0f}% → {live_conf:.0f}%")

    if _is_chop_market(structure, closed_row):
        reasons.append("⚠ Market lost momentum — range/chop detected")
        reasons.append("Signal weakening — potential invalidation")

    row = monitor.get("forming_row")
    if row is not None and len(row):
        vol = float(row.get("volume_ratio", 1) or 1)
        rsi = float(row.get("rsi", 50) or 50)
        if vol < 1.0:
            reasons.append("volume weakening on live candle")
        if side == "BUY" and rsi > 72:
            reasons.append("RSI stretched / overbought")
        if side == "SELL" and rsi < 28:
            reasons.append("RSI stretched / oversold")

    candle = monitor.get("forming_candle") or monitor.get("candle") or {}
    if side == "BUY" and candle.get("confirms_sell"):
        reasons.append("bearish rejection appearing")
    if side == "SELL" and candle.get("confirms_buy"):
        reasons.append("bullish rejection appearing")
    if live_conf < config.LIVE_CONFIDENCE_WEAKENING:
        reasons.append("momentum slowing — watch for invalidation")
    return reasons[:6]


def _health_status(entry_conf: float, live_conf: float, weakening: list[str]) -> str:
    drop = entry_conf - live_conf
    if live_conf < config.LIVE_CONFIDENCE_INVALIDATE or drop >= config.CONFIDENCE_DROP_INVALIDATE:
        return "invalidated"
    if weakening or live_conf < config.LIVE_CONFIDENCE_WEAKENING or drop >= config.CONFIDENCE_DROP_WEAKENING:
        return "weakening"
    return "strong"


def _opposite_invalidation(
    side: str,
    closed_row: pd.Series,
    candle: dict,
    structure: dict,
    bull_score: float,
    bear_score: float,
) -> bool:
    vol = float(closed_row.get("volume_ratio", 0) or 0)
    if side == "BUY":
        bearish = candle.get("confirms_sell") or "bearish" in " ".join(candle.get("patterns", [])).lower()
        ema_weak = not bool(closed_row.get("trend_bull")) or float(closed_row.get("ema_fast", 0)) < float(
            closed_row.get("ema_slow", 0)
        )
        struct_break = bool(closed_row.get("structure_bearish")) or structure.get("market_state") in (
            "trend_continuation_bear",
            "bear_pullback_retest",
            "overbought_rejection_setup",
        )
        strong_opposite = bear_score >= config.CONFIDENCE_TRADE and bear_score > bull_score + 5
        checks = sum([bearish, ema_weak, struct_break, vol >= 1.15, strong_opposite])
        return checks >= 3
    else:
        bullish = candle.get("confirms_buy") or "bullish" in " ".join(candle.get("patterns", [])).lower()
        ema_weak = not bool(closed_row.get("trend_bear")) or float(closed_row.get("ema_fast", 0)) > float(
            closed_row.get("ema_slow", 0)
        )
        struct_break = bool(closed_row.get("structure_bullish")) or structure.get("market_state") in (
            "trend_continuation_bull",
            "bull_pullback_retest",
            "oversold_bounce_setup",
        )
        strong_opposite = bull_score >= config.CONFIDENCE_TRADE and bull_score > bear_score + 5
        checks = sum([bullish, ema_weak, struct_break, vol >= 1.15, strong_opposite])
        return checks >= 3


def _conviction_blocks_invalidation(
    active: dict,
    live_conf: float,
    weakening: list[str],
    monitor: dict,
    reason: str,
) -> tuple[bool, dict]:
    """Return True if conviction layer says HOLD (do not invalidate)."""
    if not getattr(config, "CONVICTION_ENABLED", True):
        return False, {}
    verdict = evaluate_signal_conviction(active, live_conf, weakening, monitor, reason)
    return verdict.get("verdict") == "hold", verdict


def _invalidation_params(active: dict, monitor: dict) -> dict[str, float]:
    """Adaptive patience — high quality holds longer, weak exits faster."""
    tier = active.get("entry_quality_tier") or "medium"
    research = monitor.get("research") or {}
    tier = research.get("signal_quality", {}).get("tier", tier)
    entry_conf = float(active.get("entry_confidence", 0) or 0)

    if tier == "high" or entry_conf >= config.CONFIDENCE_STRONG:
        return {
            "drop_invalidate": config.CONFIDENCE_DROP_INVALIDATE + 14,
            "drop_weakening": config.CONFIDENCE_DROP_WEAKENING + 4,
            "live_floor": config.LIVE_CONFIDENCE_INVALIDATE - 6,
            "structure_conf_min": config.CONFIDENCE_TRADE - 8,
        }
    if tier == "low" or entry_conf < config.CONFIDENCE_TRADE + 2:
        return {
            "drop_invalidate": max(18, config.CONFIDENCE_DROP_INVALIDATE - 4),
            "drop_weakening": config.CONFIDENCE_DROP_WEAKENING - 2,
            "live_floor": config.LIVE_CONFIDENCE_INVALIDATE + 6,
            "structure_conf_min": config.CONFIDENCE_TRADE,
        }
    return {
        "drop_invalidate": config.CONFIDENCE_DROP_INVALIDATE + 6,
        "drop_weakening": config.CONFIDENCE_DROP_WEAKENING,
        "live_floor": config.LIVE_CONFIDENCE_INVALIDATE,
        "structure_conf_min": config.CONFIDENCE_TRADE - 5,
    }


def _distance_pct(price: float, level: float) -> float:
    if level <= 0:
        return 999.0
    return abs(price - level) / level * 100


def _institutional_reversal_confirmed(active: dict, monitor: dict, live_conf: float) -> bool:
    """
    Confirm reversal only at key zones with multi-factor context.
    Weak confidence/candle alone must not invalidate an active trade.
    """
    side = active.get("side", "BUY")
    research = monitor.get("research") or {}
    sr = research.get("sr_entry") or {}
    row = monitor.get("closed_row")
    candle = monitor.get("candle") or {}
    sm = monitor.get("smart_money") or {}
    derivatives = monitor.get("derivatives") or {}
    live_price = float(monitor.get("live_price", 0) or active.get("entry", 0) or 0)
    vol = float((row.get("volume_ratio", 1) if row is not None and len(row) else 1) or 1)
    delta = float(derivatives.get("delta_imbalance_pct", 0) or 0)
    reversal_risk = float(research.get("reversal_risk_pct", 0) or 0)
    conf_buy = candle.get("confirms_buy")
    conf_sell = candle.get("confirms_sell")
    trap = (candle.get("fake_trap_type") or "").lower()
    nearest_support = (sr.get("nearest_support") or {}).get("price") or 0.0
    nearest_resistance = (sr.get("nearest_resistance") or {}).get("price") or 0.0
    dist_support = _distance_pct(live_price, float(nearest_support) if nearest_support else 0.0)
    dist_resistance = _distance_pct(live_price, float(nearest_resistance) if nearest_resistance else 0.0)
    key_dist = float(getattr(config, "SR_LOCATION_BLOCK_DISTANCE_PCT", 0.4))

    confirms = 0
    if side == "SELL":
        if sr.get("near_support") or dist_support <= key_dist:
            confirms += 1
        if conf_buy or trap in ("bear_trap", "shorts_trap"):
            confirms += 1
        if vol >= 1.05:
            confirms += 1
        if delta >= 5:
            confirms += 1
        if sm.get("institutional_bias") == "Bullish":
            confirms += 1
        if reversal_risk >= float(getattr(config, "REVERSAL_RISK_STRONG_BLOCK", 65)):
            confirms += 1
    else:
        if sr.get("near_resistance") or dist_resistance <= key_dist:
            confirms += 1
        if conf_sell or trap in ("bull_trap", "longs_trap"):
            confirms += 1
        if vol >= 1.05:
            confirms += 1
        if delta <= -5:
            confirms += 1
        if sm.get("institutional_bias") == "Bearish":
            confirms += 1
        if reversal_risk >= float(getattr(config, "REVERSAL_RISK_STRONG_BLOCK", 65)):
            confirms += 1

    # Require location + context + multi-factor proof.
    at_key_level = (side == "SELL" and (sr.get("near_support") or dist_support <= key_dist)) or (
        side == "BUY" and (sr.get("near_resistance") or dist_resistance <= key_dist)
    )
    return at_key_level and confirms >= int(getattr(config, "REVERSAL_MIN_CONFIRMS", 3)) and live_conf < config.CONFIDENCE_TRADE


def _invalidate_if_allowed(
    active: dict,
    live_conf: float,
    weakening: list[str],
    monitor: dict,
    reason: str,
) -> tuple[bool, str]:
    blocked, verdict = _conviction_blocks_invalidation(active, live_conf, weakening, monitor, reason)
    if blocked:
        active["conviction_hold"] = verdict
        return False, ""
    return True, reason


def _should_invalidate_stale(
    active: dict,
    live_conf: float,
    weakening: list[str],
    monitor: dict,
    closed_candle_time: str,
) -> tuple[bool, str]:
    """Minute-by-minute stale check — tier-aware patience."""
    entry_conf = float(active.get("entry_confidence", 0))
    drop = entry_conf - live_conf
    structure = monitor.get("structure") or {}
    closed_row = monitor.get("closed_row")
    params = _invalidation_params(active, monitor)

    cur_p = float(active.get("current_pnl_points", 0) or 0)
    in_profit = cur_p >= 80

    # No confidence-only invalidation; confidence weakness downgrades health only.
    _ = drop  # retained for diagnostics and future adaptive weighting

    age_h = _hours_since(active.get("signal_created_at") or active.get("entry_candle_time", ""))
    max_hours = config.SIGNAL_MAX_ACTIVE_HOURS * (1.25 if params["drop_invalidate"] > 35 else 0.85 if params["drop_invalidate"] < 26 else 1.0)
    if age_h >= max_hours:
        if live_conf < config.LIVE_CONFIDENCE_WEAKENING and not in_profit:
            return _invalidate_if_allowed(active, live_conf, weakening, monitor, "stale_context")

    if _structure_materially_changed(active, structure, closed_row):
        if not in_profit:
            if _institutional_reversal_confirmed(active, monitor, live_conf):
                return _invalidate_if_allowed(active, live_conf, weakening, monitor, "structure_changed")

    if _is_chop_market(structure, closed_row) and live_conf < config.LIVE_CONFIDENCE_WEAKENING - 8:
        if not in_profit:
            # In chop, keep trade unless there is institutional reversal at key location.
            if _institutional_reversal_confirmed(active, monitor, live_conf):
                return _invalidate_if_allowed(active, live_conf, weakening, monitor, "chop")

    max_p = float(active.get("max_profit_points", 0) or 0)
    if max_p >= 120 and cur_p < max_p * 0.3 and live_conf < 52:
        return _invalidate_if_allowed(active, live_conf, weakening, monitor, "profit_reversal")

    health = _health_status(entry_conf, live_conf, weakening)
    # Confidence-health model should not force-close by itself.

    # Opposite side now clearly dominant on live analysis
    bull = float(monitor.get("bull_score", 0))
    bear = float(monitor.get("bear_score", 0))
    side = active.get("side", "BUY")
    if side == "SELL" and bull >= config.CONFIDENCE_TRADE and bull > bear + 8:
        if (_structure_materially_changed(active, structure, closed_row) or _is_chop_market(structure, closed_row)) and _institutional_reversal_confirmed(active, monitor, live_conf):
            return _invalidate_if_allowed(active, live_conf, weakening, monitor, "structure_changed")
    if side == "BUY" and bear >= config.CONFIDENCE_TRADE and bear > bull + 8:
        if (_structure_materially_changed(active, structure, closed_row) or _is_chop_market(structure, closed_row)) and _institutional_reversal_confirmed(active, monitor, live_conf):
            return _invalidate_if_allowed(active, live_conf, weakening, monitor, "structure_changed")

    return False, ""


def _should_replace_with_new(
    active: dict,
    raw_action: str,
    raw_snapshot: dict,
    monitor: dict,
    closed_candle_time: str,
) -> bool:
    """Anti-spam: only replace when confidence/structure/candle confirms."""
    if not _is_trade(raw_action):
        return False

    new_side = _side(raw_action)
    old_side = active.get("side", "BUY")
    bull = float(monitor.get("bull_score", 0))
    bear = float(monitor.get("bear_score", 0))
    new_conf = float(raw_snapshot.get("confidence_pct", 0))
    live_conf = _dynamic_live_confidence(active, old_side, bull, bear, monitor)
    structure = monitor.get("structure") or {}
    closed_row = monitor.get("closed_row")
    new_candle = closed_candle_time != active.get("entry_candle_time")

    struct_changed = _structure_materially_changed(active, structure, closed_row)
    conf_improved = new_conf >= live_conf + config.REPLACE_CONFIDENCE_DELTA
    conf_ok = new_conf >= config.CONFIDENCE_TRADE

    if new_side == old_side:
        # Institutional anti-overtrading: never replace active trade with same side.
        # Manage the active position (running/weakening/protect/TP/SL) instead.
        return False

    if not conf_ok:
        return False
    if new_conf < live_conf + config.REPLACE_CONFIDENCE_DELTA:
        return False

    if new_candle and closed_row is not None:
        candle = monitor.get("candle") or {}
        if _opposite_invalidation(old_side, closed_row, candle, structure, bull, bear):
            return True

    return struct_changed and new_conf >= config.CONFIDENCE_TRADE


def _start_active(
    action: str,
    closed_candle_time: str,
    snapshot: dict,
    monitor: dict | None = None,
) -> dict:
    side = _side(action)
    structure = (monitor or {}).get("structure") or {}
    closed_row = (monitor or {}).get("closed_row")
    bias = str(structure.get("structure_bias") or "")
    if closed_row is not None and len(closed_row):
        bias = str(closed_row.get("structure_bias", bias))

    candle = (monitor or {}).get("candle") or {}
    patterns = candle.get("patterns") or []
    pattern_str = ", ".join(patterns[:2]) if patterns else candle.get("reason", "")

    return {
        "active": True,
        "action": _display_action(action),
        "side": side,
        "entry_candle_time": closed_candle_time,
        "signal_created_at": _candle_time_to_iso(closed_candle_time),
        "entry_confidence": snapshot.get("confidence_pct", 0),
        "entry_market_state": structure.get("market_state", ""),
        "entry_structure_bias": bias,
        "entry": snapshot.get("entry"),
        "stop_loss": snapshot.get("stop_loss"),
        "take_profit": snapshot.get("take_profit"),
        "take_profit_2": snapshot.get("take_profit_2"),
        "risk_reward": snapshot.get("risk_reward"),
        "market_state": structure.get("market_state", ""),
        "candle_pattern": pattern_str[:120],
        "entry_rsi": float(closed_row.get("rsi", 50)) if closed_row is not None and len(closed_row) else 50.0,
        "tp1_hit": False,
        "tp2_hit": False,
        "max_profit_points": 0.0,
        "max_drawdown_points": 0.0,
        "current_pnl_points": 0.0,
        "weakening_alert_candle": None,
        "health": "strong",
        "entry_quality_tier": snapshot.get("entry_quality_tier", "medium"),
        "continuation_confirmed": bool(snapshot.get("continuation_confirmed", False)),
        "research": (monitor or {}).get("research") or {},
    }


def _close_active(active: dict, reason: str, live_price: float) -> dict:
    return {
        **active,
        "active": False,
        "close_reason": reason,
        "closed_at_price": live_price,
        "closed_at": _utc_now_iso(),
        "last_closed_side": active.get("side"),
        "last_closed_confidence": active.get("entry_confidence", 0),
    }


def _has_fresh_liquidity_sweep(monitor: dict, side: str) -> bool:
    candle = monitor.get("candle") or {}
    research = monitor.get("research") or {}
    trap = (candle.get("fake_trap_type") or "").lower()
    if side == "SELL" and trap in ("bull_trap", "longs_trap"):
        return True
    if side == "BUY" and trap in ("bear_trap", "shorts_trap"):
        return True
    for f in (research.get("early_bear_confirmations") or []) + (research.get("early_bull_confirmations") or []):
        if "liquidity" in str(f).lower() or "sweep" in str(f).lower():
            return True
    return False


def _fresh_rejection_at_key_level(monitor: dict, side: str) -> bool:
    research = monitor.get("research") or {}
    sr = research.get("sr_entry") or {}
    candle = monitor.get("candle") or {}
    pats = " ".join(candle.get("patterns") or []).lower()
    if side == "SELL":
        if not (sr.get("near_resistance") or (sr.get("active_historical_rejection") or [])):
            return False
        return bool(candle.get("confirms_sell") or "shooting star" in pats or "bearish engulfing" in pats or "bearish rejection" in pats)
    if not (sr.get("near_support") or (sr.get("active_historical_rejection") or [])):
        return False
    return bool(candle.get("confirms_buy") or "hammer" in pats or "bullish engulfing" in pats or "bullish rejection" in pats)


def _materially_different_setup(active_state: dict, monitor: dict) -> bool:
    research = monitor.get("research") or {}
    old = active_state.get("research") or {}
    old_state = str(active_state.get("entry_market_state", ""))
    new_state = str((monitor.get("structure") or {}).get("market_state", ""))
    if old_state and new_state and old_state != new_state:
        return True
    old_regime = str((old.get("regime_intelligence") or {}).get("regime_id", ""))
    new_regime = str((research.get("regime_intelligence") or {}).get("regime_id", ""))
    if old_regime and new_regime and old_regime != new_regime:
        return True
    old_sr = old.get("sr_entry") or {}
    new_sr = research.get("sr_entry") or {}
    old_res = float((old_sr.get("nearest_resistance") or {}).get("price") or 0)
    new_res = float((new_sr.get("nearest_resistance") or {}).get("price") or 0)
    old_sup = float((old_sr.get("nearest_support") or {}).get("price") or 0)
    new_sup = float((new_sr.get("nearest_support") or {}).get("price") or 0)
    if old_res > 0 and new_res > 0 and abs(new_res - old_res) >= float(getattr(config, "SAME_SIDE_SETUP_LEVEL_SHIFT_POINTS", 250)):
        return True
    if old_sup > 0 and new_sup > 0 and abs(new_sup - old_sup) >= float(getattr(config, "SAME_SIDE_SETUP_LEVEL_SHIFT_POINTS", 250)):
        return True
    return False


def _can_open_new_signal(raw_action: str, raw_snapshot: dict, active_state: dict, monitor: dict) -> tuple[bool, str]:
    """
    Prevent repeated same-direction spam after invalidation/replacement.
    """
    if not _is_trade(raw_action):
        return True, ""
    new_side = _side(raw_action)
    last_side = active_state.get("last_closed_side") or active_state.get("side")
    closed_at = active_state.get("closed_at")
    close_reason = str(active_state.get("close_reason", "")).lower()
    if not last_side or last_side != new_side:
        return True, ""
    mins = _minutes_since(closed_at or "")
    cooldown = int(getattr(config, "SAME_SIDE_REENTRY_COOLDOWN_MIN", 60))

    # Rule: one trend = one trade. Same-side re-entry needs hard institutional proof.
    new_conf = float(raw_snapshot.get("confidence_pct", 0) or 0)
    old_conf = float(active_state.get("last_closed_confidence", active_state.get("entry_confidence", 0)) or 0)
    conf_delta_needed = float(getattr(config, "SAME_SIDE_REENTRY_CONF_DELTA", 12))
    conf_ok = new_conf >= old_conf + conf_delta_needed
    pullback_needed = float(getattr(config, "SAME_SIDE_REENTRY_MIN_PULLBACK_POINTS", 350))
    max_profit = float(active_state.get("max_profit_points", 0) or 0)
    cur_pnl = float(active_state.get("current_pnl_points", 0) or 0)
    retrace = max(0.0, max_profit - cur_pnl)
    pullback_ok = retrace >= pullback_needed
    reject_ok = _fresh_rejection_at_key_level(monitor, new_side)
    sweep_ok = _has_fresh_liquidity_sweep(monitor, new_side)
    setup_ok = _materially_different_setup(active_state, monitor)
    cooldown_ok = mins >= cooldown

    if cooldown_ok and pullback_ok and reject_ok and sweep_ok and conf_ok and setup_ok:
        return True, ""
    return False, (
        f"Same-side re-entry blocked "
        f"(cooldown {mins:.0f}/{cooldown}m, retrace {retrace:.0f}/{pullback_needed:.0f}, "
        f"reject={reject_ok}, sweep={sweep_ok}, conf+={new_conf-old_conf:.1f}/{conf_delta_needed:.1f}, setup={setup_ok})"
    )


def _invalidate_and_maybe_open(
    active: dict,
    reason: str,
    live_price: float,
    closed_candle_time: str,
    raw_action: str,
    raw_snapshot: dict,
    monitor: dict,
    bull: float,
    bear: float,
    extra_telegram: list[dict] | None = None,
) -> LifecycleResult:
    from backtest import close_active_trade

    # Protect profitable trend trades from being labeled as failed invalidations.
    max_profit = float(active.get("max_profit_points", 0) or 0)
    if reason not in ("sl_hit", "tp1_hit", "tp2_hit"):
        if max_profit >= float(getattr(config, "PROFIT_PROTECTION_POINTS", 250)):
            reason = "profit_exit"
        elif max_profit >= float(getattr(config, "PARTIAL_WIN_POINTS", 180)):
            reason = "partial_win"

    close_active_trade(active, live_price, reason)
    _save(_close_active(active, reason, live_price))
    tg_events: list[dict] = list(extra_telegram or [])
    if reason in ("sl_hit", "invalidated", "replaced", "stale", "profit_exit", "partial_win"):
        ev = "sl_hit" if reason == "sl_hit" else "invalidated"
        if not any(e.get("event") == ev for e in tg_events):
            tg_events.append(
                {
                    "event": ev,
                    "side": active.get("side"),
                    "action": active.get("action"),
                    "entry": active.get("entry"),
                    "live_price": live_price,
                    "pnl_points": active.get("current_pnl_points", 0),
                    "reason": reason,
                }
            )

    if _is_trade(raw_action) and _should_replace_with_new(
        active, raw_action, raw_snapshot, monitor, closed_candle_time
    ):
        new_active = _start_active(raw_action, closed_candle_time, raw_snapshot, monitor)
        _save(new_active)
        from backtest import open_active_trade

        open_active_trade(
            new_active,
            closed_candle_time,
            market_state=monitor.get("market_state", ""),
        )
        side = new_active["side"]
        live_conf = _live_confidence(side, bull, bear)
        return _lifecycle_from_active(
            new_active, live_price, live_conf, [], is_new=True, telegram_events=tg_events
        )

    return LifecycleResult(
        action="WAIT",
        confidence_pct=max(bull, bear),
        signal_status="INVALIDATED ⚪",
        health="invalidated",
        is_active=False,
        live_confidence=max(bull, bear),
        closed_event=reason,
        telegram_events=tg_events,
    )


def _build_lifecycle_view(
    active: dict,
    live_price: float,
    live_conf: float,
    weakening: list[str],
    monitor: dict | None = None,
) -> dict:
    from dynamic_exit import evaluate_profit_exit

    side = active["side"]
    entry = float(active["entry"])
    sl = float(active["stop_loss"])
    health = _health_status(active["entry_confidence"], live_conf, weakening)

    exit_intel: dict = {}
    if monitor is not None:
        exit_intel = evaluate_profit_exit(active, live_price, monitor)
        tm_health = exit_intel.get("trade_health", "")
        if tm_health == "exit_risk" and float(active.get("current_pnl_points", 0) or 0) >= config.EXIT_MIN_PROFIT_POINTS:
            health = "exit_risk"
        elif tm_health == "weakening" and health == "strong":
            health = "weakening"

    active["health"] = health

    if health == "exit_risk":
        signal_status = f"{side} ACTIVE — EXIT RISK 🔴"
        signal_running = f"{side} ACTIVE — EXIT RISK"
    elif health == "weakening":
        signal_status = f"{side} WEAKENING 🟡"
        signal_running = f"{side} ACTIVE — WEAKENING"
    else:
        signal_status = f"{side} ACTIVE ✅"
        signal_running = f"{side} ACTIVE"

    health_emoji = {
        "strong": "🟢",
        "weakening": "🟡",
        "invalidated": "🔴",
        "exit_risk": "🔴",
    }.get(health, "⚪")

    view = {
        "signal_running": signal_running,
        "signal_status": signal_status,
        "health": health,
        "health_emoji": health_emoji,
        "entry_confidence": active["entry_confidence"],
        "live_confidence": round(live_conf, 1),
        "current_pnl_points": active.get("current_pnl_points", 0),
        "max_profit_points": active.get("max_profit_points", 0),
        "max_drawdown_points": active.get("max_drawdown_points", 0),
        "sl_distance": _sl_distance_label(side, entry, sl, live_price),
        "tp1_status": "✅ HIT" if active.get("tp1_hit") else "⏳ RUNNING",
        "tp2_status": "✅ HIT" if active.get("tp2_hit") else "⏳ RUNNING",
        "weakening_reasons": weakening,
        "entry_candle_time": active.get("entry_candle_time"),
        "signal_created_at": active.get("signal_created_at"),
    }
    if exit_intel:
        view["trade_management"] = exit_intel
        view["reversal_probability_pct"] = exit_intel.get("reversal_probability_pct", 0)
        view["profit_protection"] = exit_intel.get("profit_protection", "Not needed")
        view["momentum_status"] = exit_intel.get("momentum_status", "—")
        view["liquidity_context"] = exit_intel.get("liquidity_context", [])
        view["trade_health_label"] = exit_intel.get("trade_health_label", "Strong")

    from signal_evolution import evaluate_signal_evolution

    evo = evaluate_signal_evolution(active, live_price, monitor or {}, monitor.get("research") if monitor else {})
    view["signal_evolution"] = evo
    if evo.get("alerts"):
        view["evolution_alerts"] = evo["alerts"]
        view["evolution_recommendation"] = evo.get("recommendation", "")
    return view


def apply_lifecycle(
    closed_candle_time: str,
    raw_action: str,
    raw_snapshot: dict,
    live_price: float,
    monitor: dict,
) -> LifecycleResult:
    active = _load()
    bull = float(monitor.get("bull_score", 0))
    bear = float(monitor.get("bear_score", 0))
    closed_row = monitor.get("closed_row")
    candle = monitor.get("candle") or {}
    structure = monitor.get("structure") or {}

    if active.get("active") and active.get("entry"):
        close_reason, active, price_events = _check_price_events(active, live_price)
        side = active["side"]
        live_conf = _dynamic_live_confidence(active, side, bull, bear, monitor)
        weakening = _weakening_reasons(side, active["entry_confidence"], live_conf, monitor)
        lifecycle_view = _build_lifecycle_view(active, live_price, live_conf, weakening, monitor)

        if close_reason == "sl_hit":
            return _invalidate_and_maybe_open(
                active,
                "sl_hit",
                live_price,
                closed_candle_time,
                raw_action,
                raw_snapshot,
                monitor,
                bull,
                bear,
                extra_telegram=price_events,
            )

        # Replace with strictly better fresh setup (same or opposite side)
        if _should_replace_with_new(active, raw_action, raw_snapshot, monitor, closed_candle_time):
            return _invalidate_and_maybe_open(
                active,
                "replaced",
                live_price,
                closed_candle_time,
                raw_action,
                raw_snapshot,
                monitor,
                bull,
                bear,
            )

        # Stale / chop / confidence invalidation (every minute)
        inv, inv_reason = _should_invalidate_stale(
            active, live_conf, weakening, monitor, closed_candle_time
        )
        if inv:
            return _invalidate_and_maybe_open(
                active,
                inv_reason,
                live_price,
                closed_candle_time,
                raw_action,
                raw_snapshot,
                monitor,
                bull,
                bear,
            )

        new_candle = closed_candle_time != active.get("entry_candle_time")
        if new_candle and closed_row is not None:
            if _opposite_invalidation(side, closed_row, candle, structure, bull, bear):
                inv, inv_reason = _invalidate_if_allowed(
                    active, live_conf, weakening, monitor, "structure_changed"
                )
                if inv:
                    return _invalidate_and_maybe_open(
                        active,
                        inv_reason or "invalidated",
                        live_price,
                        closed_candle_time,
                        raw_action,
                        raw_snapshot,
                        monitor,
                        bull,
                        bear,
                    )

        _save(active)
        health = lifecycle_view["health"]
        tg_weak = None
        if health == "weakening" and weakening:
            alert_key = str(monitor.get("forming_candle_time", closed_candle_time))
            if active.get("weakening_alert_candle") != alert_key:
                active["weakening_alert_candle"] = alert_key
                _save(active)
                tg_weak = {
                    "side": side,
                    "entry_confidence": active["entry_confidence"],
                    "live_confidence": live_conf,
                    "reasons": weakening,
                }

        tg_exit = None
        tm = lifecycle_view.get("trade_management") or {}
        if tm.get("should_alert"):
            exit_key = str(monitor.get("forming_candle_time", closed_candle_time))
            if active.get("exit_alert_candle") != exit_key:
                active["exit_alert_candle"] = exit_key
                _save(active)
                tg_exit = tm.get("telegram_payload")

        return _lifecycle_from_active(
            active,
            live_price,
            live_conf,
            weakening,
            monitor=monitor,
            telegram_weakening=tg_weak,
            telegram_exit=tg_exit,
        )

    if _is_trade(raw_action):
        can_open, cooldown_note = _can_open_new_signal(raw_action, raw_snapshot, active, monitor)
        if not can_open:
            return LifecycleResult(
                action="WAIT",
                confidence_pct=raw_snapshot.get("confidence_pct", max(bull, bear)),
                signal_status="WAIT ⚪",
                health="neutral",
                is_active=False,
                live_confidence=max(bull, bear),
                weakening_reasons=[cooldown_note] if cooldown_note else [],
            )
        active = _start_active(raw_action, closed_candle_time, raw_snapshot, monitor)
        _save(active)
        from backtest import open_active_trade

        open_active_trade(
            active,
            closed_candle_time,
            market_state=monitor.get("market_state", ""),
        )
        side = active["side"]
        live_conf = _live_confidence(side, bull, bear)
        return _lifecycle_from_active(
            active, live_price, live_conf, [], is_new=True, monitor=monitor
        )

    return LifecycleResult(
        action="WAIT",
        confidence_pct=raw_snapshot.get("confidence_pct", max(bull, bear)),
        signal_status="WAIT ⚪",
        health="neutral",
        is_active=False,
        live_confidence=max(bull, bear),
    )


def _lifecycle_from_active(
    active: dict,
    live_price: float,
    live_conf: float,
    weakening: list[str],
    is_new: bool = False,
    monitor: dict | None = None,
    telegram_weakening: Optional[dict] = None,
    telegram_exit: Optional[dict] = None,
    telegram_events: list[dict] | None = None,
) -> LifecycleResult:
    lifecycle_view = _build_lifecycle_view(active, live_price, live_conf, weakening, monitor)
    side = active["side"]
    action = active["action"]
    return LifecycleResult(
        action=action,
        confidence_pct=active["entry_confidence"],
        entry=active.get("entry"),
        stop_loss=active.get("stop_loss"),
        take_profit=active.get("take_profit"),
        take_profit_2=active.get("take_profit_2"),
        risk_reward=active.get("risk_reward"),
        signal_locked=True,
        signal_status=lifecycle_view["signal_status"],
        health=lifecycle_view["health"],
        is_active=True,
        live_confidence=round(live_conf, 1),
        entry_confidence=active["entry_confidence"],
        weakening_reasons=weakening,
        lifecycle=lifecycle_view,
        telegram_weakening=telegram_weakening,
        telegram_exit=telegram_exit,
        telegram_events=telegram_events or [],
        smart_money=(monitor or {}).get("smart_money", {}),
        trade_management=lifecycle_view.get("trade_management", {}),
    )


def get_active_for_dashboard() -> dict:
    return _load()
