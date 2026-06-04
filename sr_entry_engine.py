"""
Support / Resistance entry engine — institutional zone entries only.

- 6h / 12h / 24h structure + historical rejection memory
- Mid-range block (WATCHLIST only unless breakout+retest)
- Rejection confirmation (min 2 factors)
- Zone-aware stop loss context for risk_levels
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from market_memory import _analyze_window, _slice_hours


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _pattern_has(patterns: list[str], needle: str) -> bool:
    n = needle.lower()
    return any(n in (p or "").lower() for p in patterns)


def _band(price: float, atr: float) -> float:
    return max(atr * 0.22, price * (getattr(config, "SR_ZONE_TOLERANCE_PCT", 0.35) / 100))


def _distance_pct(price: float, level: float) -> float:
    if level <= 0:
        return 999.0
    return abs(price - level) / level * 100


def _cluster_price_into(bucket: dict[float, dict], p: float, touches: int, strength: str) -> None:
    tol = getattr(config, "MEMORY_ZONE_TOLERANCE_PCT", 0.35) / 100
    key = p
    for k in list(bucket.keys()):
        if abs(k - p) / p <= tol:
            key = k
            break
    if key not in bucket or touches > bucket[key].get("touches", 0):
        bucket[key] = {
            "price": round(p, 2),
            "touches": touches,
            "strength": strength if touches >= 3 else "medium",
        }


def _merge_zone_lists(*zone_lists: list[list[dict]]) -> tuple[list[dict], list[dict]]:
    supports: dict[float, dict] = {}
    resistances: dict[float, dict] = {}

    for zones in zone_lists:
        for z in zones:
            p = float(z.get("price", 0) or 0)
            if p <= 0:
                continue
            touches = int(z.get("touches", 1) or 1)
            kind = (z.get("kind") or z.get("zone_type") or z.get("label", "")).lower()
            if "buyer" in kind or "support" in kind:
                _cluster_price_into(supports, p, touches, "strong" if touches >= 2 else "medium")
            if "seller" in kind or "resist" in kind:
                _cluster_price_into(resistances, p, touches, "strong" if touches >= 2 else "medium")

    sup = sorted(supports.values(), key=lambda x: (-x["touches"], x["price"]))
    res = sorted(resistances.values(), key=lambda x: (-x["touches"], x["price"]))
    return sup, res


def _window_zones(df: pd.DataFrame, live_price: float, band: float) -> tuple[list[dict], list[dict]]:
    if len(df) < 20:
        return [], []
    w = _analyze_window(df, live_price, band)
    buyer = [
        {**z, "kind": "support", "window": "custom"}
        for z in w.get("buyer_zones", [])
    ]
    seller = [
        {**z, "kind": "resistance", "window": "custom"}
        for z in w.get("seller_zones", [])
    ]
    return buyer, seller


def analyze_sr_structure(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    live_price: float,
    market_memory: dict | None = None,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    market_type: dict | None = None,
    structure: dict | None = None,
) -> dict[str, Any]:
    """
    Deep S/R analysis: 6h, 12h, 24h + memory + position in range.
    """
    price = live_price or _f(row, "close")
    atr = _f(row, "atr") or price * 0.012
    band = _band(price, atr)
    closed = df.iloc[:-1] if df is not None and len(df) > 2 else (df if df is not None else pd.DataFrame())

    mem = market_memory or {}
    sm = smart_money or {}
    mt = market_type or {}
    st = structure or {}

    win_6h = _analyze_window(_slice_hours(closed, 6), price, band) if len(closed) else {}
    win_12h = _analyze_window(_slice_hours(closed, 12), price, band) if len(closed) else {}
    win_24h = _analyze_window(_slice_hours(closed, 24), price, band) if len(closed) else {}

    zones_6b, zones_6s = _window_zones(_slice_hours(closed, 6), price, band) if len(closed) else ([], [])
    zones_12b, zones_12s = _window_zones(_slice_hours(closed, 12), price, band) if len(closed) else ([], [])
    zones_24b, zones_24s = _window_zones(_slice_hours(closed, 24), price, band) if len(closed) else ([])

    mem_buyer = mem.get("strong_buyer_zones") or []
    mem_seller = mem.get("strong_seller_zones") or []
    for z in mem_buyer:
        z.setdefault("kind", "support")
    for z in mem_seller:
        z.setdefault("kind", "resistance")

    all_support, all_resist = _merge_zone_lists(
        zones_6b,
        zones_12b,
        zones_24b,
        mem_buyer,
        zones_6s,
        zones_12s,
        zones_24s,
        mem_seller,
    )

    range_low = float(win_24h.get("range_low") or win_12h.get("range_low") or _f(row, "support") or price * 0.99)
    range_high = float(win_24h.get("range_high") or win_12h.get("range_high") or _f(row, "resistance") or price * 1.01)
    span = max(range_high - range_low, price * 0.002)
    position_pct = (price - range_low) / span

    tol_pct = getattr(config, "SR_ZONE_TOLERANCE_PCT", 0.35)
    near_support = any(_distance_pct(price, z["price"]) <= tol_pct for z in all_support[:6])
    near_resistance = any(_distance_pct(price, z["price"]) <= tol_pct for z in all_resist[:6])

    nearest_sup = min(all_support, key=lambda z: abs(z["price"] - price)) if all_support else None
    nearest_res = min(all_resist, key=lambda z: abs(z["price"] - price)) if all_resist else None

    mid_lo = float(getattr(config, "SR_MID_RANGE_LOW_PCT", 0.32))
    mid_hi = float(getattr(config, "SR_MID_RANGE_HIGH_PCT", 0.68))
    in_mid_range = mid_lo <= position_pct <= mid_hi and not near_support and not near_resistance

    state = (st.get("market_state") or "").lower()
    type_id = mt.get("market_type_id", "")
    is_range = (
        type_id in ("range", "choppy", "range_bound")
        or mt.get("is_choppy")
        or not mt.get("is_trending", True)
        or win_24h.get("trend") == "ranging"
    )

    historical_rejection: list[dict] = []
    for z in all_resist:
        if z.get("touches", 0) >= 2:
            historical_rejection.append(
                {
                    "price": z["price"],
                    "touches": z["touches"],
                    "side": "resistance",
                    "active": _distance_pct(price, z["price"]) <= tol_pct * 1.5,
                }
            )
    for z in all_support:
        if z.get("touches", 0) >= 2:
            historical_rejection.append(
                {
                    "price": z["price"],
                    "touches": z["touches"],
                    "side": "support",
                    "active": _distance_pct(price, z["price"]) <= tol_pct * 1.5,
                }
            )

    active_hist = [h for h in historical_rejection if h.get("active")]

    return {
        "price": price,
        "range_low": round(range_low, 2),
        "range_high": round(range_high, 2),
        "position_pct": round(position_pct, 3),
        "in_mid_range": in_mid_range,
        "near_support": near_support,
        "near_resistance": near_resistance,
        "nearest_support": nearest_sup,
        "nearest_resistance": nearest_res,
        "major_support_zones": all_support[:8],
        "major_resistance_zones": all_resist[:8],
        "historical_rejections": historical_rejection[:12],
        "active_historical_rejection": active_hist[:4],
        "is_range_regime": is_range,
        "windows": {"6h": win_6h, "12h": win_12h, "24h": win_24h},
        "memory_rejected_level": mem.get("most_rejected_level"),
        "memory_defended_level": mem.get("most_defended_level"),
    }


def _rejection_confirmations(
    side: str,
    row: pd.Series,
    candle: dict,
    sr: dict,
    derivatives: dict | None,
    smart_money: dict | None,
) -> tuple[list[str], int]:
    """Return (labels, count) for rejection confirmation at zone."""
    confirms: list[str] = []
    patterns = candle.get("patterns") or []
    vol = _f(row, "volume_ratio", 1)
    delta = float((derivatives or {}).get("delta_imbalance_pct", 0) or 0)
    sm = smart_money or {}
    upper = _f(row, "upper_wick_ratio", 0)
    lower = _f(row, "lower_wick_ratio", 0)

    if side == "sell":
        if candle.get("confirms_sell") or _pattern_has(patterns, "bearish rejection"):
            confirms.append("bearish_rejection_wick")
        if _pattern_has(patterns, "shooting star"):
            confirms.append("shooting_star")
        if _pattern_has(patterns, "bearish engulfing"):
            confirms.append("bearish_engulfing")
        if upper >= config.REJECTION_WICK_RATIO and sr.get("near_resistance"):
            confirms.append("upper_wick_at_resistance")
        if vol >= 1.05 and not candle.get("confirms_buy"):
            confirms.append("volume_rejection")
        if delta <= -5:
            confirms.append("delta_weakness")
        if sm.get("institutional_bias") == "Bearish":
            confirms.append("whale_absorption")
        if candle.get("fake_breakout") or (candle.get("fake_trap_type") or "").lower() in (
            "bull_trap",
            "longs_trap",
        ):
            confirms.append("failed_breakout")
        hist = sr.get("active_historical_rejection") or []
        if any(h.get("side") == "resistance" for h in hist):
            confirms.append("historical_rejection_memory")
    else:
        if candle.get("confirms_buy") or _pattern_has(patterns, "bullish rejection"):
            confirms.append("bullish_rejection_wick")
        if _pattern_has(patterns, "hammer"):
            confirms.append("hammer")
        if _pattern_has(patterns, "bullish engulfing"):
            confirms.append("bullish_engulfing")
        if lower >= config.REJECTION_WICK_RATIO and sr.get("near_support"):
            confirms.append("lower_wick_at_support")
        if vol >= 1.05 and not candle.get("confirms_sell"):
            confirms.append("volume_recovery")
        if delta >= 5:
            confirms.append("delta_reversal")
        if sm.get("institutional_bias") == "Bullish":
            confirms.append("whale_support")
        if (candle.get("fake_trap_type") or "").lower() in ("bear_trap", "shorts_trap"):
            confirms.append("failed_breakdown")
        hist = sr.get("active_historical_rejection") or []
        if any(h.get("side") == "support" for h in hist):
            confirms.append("historical_rejection_memory")

    return confirms, len(set(confirms))


def _breakout_retest_ok(side: str, structure: dict, research: dict, row: pd.Series) -> bool:
    state = (structure.get("market_state") or "").lower()
    vol = _f(row, "volume_ratio", 1)
    pb = research.get("pullback_bull") if side == "bull" else research.get("pullback_bear") or {}
    if vol < 1.1:
        return False
    if state.startswith("breakout") or "continuation" in state:
        return bool(pb.get("confirmed"))
    return bool(research.get("pullback_confirmation", {}).get("confirmed"))


def apply_sr_entry_gate_full(
    action: str,
    confidence: float,
    bull: float,
    bear: float,
    sr: dict,
    row: pd.Series,
    candle: dict,
    *,
    structure: dict | None = None,
    research: dict | None = None,
    range_intel: dict | None = None,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
) -> tuple[str, float, float, float, dict[str, Any]]:
    """Full gate with candle/row for rejection scoring."""
    meta: dict[str, Any] = {
        "applied": True,
        "notes": [],
        "sl_zone_price": None,
        "sl_side": None,
        "entry_allowed": True,
        "rejection_confirmations": [],
    }
    if not getattr(config, "SR_ENTRY_ENABLED", True):
        meta["applied"] = False
        return action, confidence, bull, bear, meta

    if not action or action == "WAIT" or "WATCHLIST" in action:
        return action, confidence, bull, bear, meta

    st = structure or {}
    rs = research or {}
    min_conf = int(getattr(config, "SR_REJECTION_MIN_CONFIRMATIONS", 2))
    is_buy = "BUY" in action
    reversal_risk = float(rs.get("reversal_risk_pct", 0) or 0)
    key_dist = float(getattr(config, "SR_LOCATION_BLOCK_DISTANCE_PCT", 0.4))
    nearest_sup = (sr.get("nearest_support") or {}).get("price") or 0.0
    nearest_res = (sr.get("nearest_resistance") or {}).get("price") or 0.0
    dist_sup = _distance_pct(_f(row, "close"), float(nearest_sup)) if nearest_sup else 999.0
    dist_res = _distance_pct(_f(row, "close"), float(nearest_res)) if nearest_res else 999.0
    sm = smart_money or {}
    rsi = _f(row, "rsi", 50)
    downside_extended = bool("overextended to the downside" in " ".join((rs.get("scan_notes") or [])).lower())
    upside_extended = bool("overextended" in " ".join((rs.get("scan_notes") or [])).lower() and "downside" not in " ".join((rs.get("scan_notes") or [])).lower())

    if sr.get("in_mid_range"):
        if not _breakout_retest_ok("bull" if is_buy else "bear", st, research or {}, row):
            meta["notes"].append("Range mid-zone — WATCHLIST only (support/resistance fade rule)")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return (
                    f"WATCHLIST {'BUY' if is_buy else 'SELL'}",
                    min(confidence, config.CONFIDENCE_TRADE - 1),
                    bull,
                    bear,
                    meta,
                )
            return "WAIT", min(max(bull, bear), config.CONFIDENCE_WAIT_MAX), bull, bear, meta

    if is_buy:
        # Location-first institutional block: do not buy into nearby resistance/reversal zone.
        if (
            sr.get("near_resistance")
            or dist_res <= key_dist
            or reversal_risk >= float(getattr(config, "REVERSAL_RISK_STRONG_BLOCK", 65))
            or sm.get("institutional_bias") == "Bearish"
            or candle.get("confirms_sell")
            or (candle.get("fake_trap_type") or "").lower() in ("bull_trap", "longs_trap")
            or rsi >= float(getattr(config, "RSI_SELL_BLOCK_MIN", 75))
            or upside_extended
        ):
            meta["notes"].append("BUY blocked — resistance/reversal risk context")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return "WATCHLIST BUY", min(confidence, config.CONFIDENCE_TRADE - 1), bull, bear, meta
            return "WAIT", min(bull, config.CONFIDENCE_WAIT_MAX), bull, bear, meta
        if not sr.get("near_support") and not _breakout_retest_ok("bull", st, research or {}, row):
            meta["notes"].append("BUY away from support zone")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return "WATCHLIST BUY", min(confidence, config.CONFIDENCE_TRADE - 1), bull, bear, meta
            return "WAIT", min(bull, config.CONFIDENCE_WAIT_MAX), bull, bear, meta
        labels, n = _rejection_confirmations("buy", row, candle, sr, derivatives, smart_money)
        meta["rejection_confirmations"] = labels
        if n < min_conf and not _breakout_retest_ok("bull", st, research or {}, row):
            meta["notes"].append(f"Support entry needs {min_conf}+ rejection confirms ({n}/{min_conf})")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return "WATCHLIST BUY", min(confidence, config.CONFIDENCE_TRADE - 1), bull, bear, meta
            return "WAIT", min(bull, config.CONFIDENCE_WAIT_MAX), bull, bear, meta
        z = sr.get("nearest_support") or {}
        meta["sl_zone_price"] = z.get("price") or sr.get("range_low")
        meta["sl_side"] = "support"
        meta["notes"].append(f"Support BUY — {n} rejection confirms: {', '.join(labels[:3])}")
        if z.get("touches", 0) >= 2:
            meta["notes"].append(f"Defended level ${z.get('price', 0):,.0f} ({z['touches']} tests)")
    else:
        # Location-first institutional block: do not sell into nearby support/reversal zone.
        if (
            sr.get("near_support")
            or dist_sup <= key_dist
            or reversal_risk >= float(getattr(config, "REVERSAL_RISK_STRONG_BLOCK", 65))
            or sm.get("institutional_bias") == "Bullish"
            or candle.get("confirms_buy")
            or (candle.get("fake_trap_type") or "").lower() in ("bear_trap", "shorts_trap")
            or rsi <= float(getattr(config, "RSI_BUY_BLOCK_MAX", 25))
            or downside_extended
        ):
            meta["notes"].append("SELL blocked — support/reversal risk context")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return "WATCHLIST SELL", min(confidence, config.CONFIDENCE_TRADE - 1), bull, bear, meta
            return "WAIT", min(bear, config.CONFIDENCE_WAIT_MAX), bull, bear, meta
        if not sr.get("near_resistance") and not _breakout_retest_ok("bear", st, research or {}, row):
            meta["notes"].append("SELL away from resistance zone")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return "WATCHLIST SELL", min(confidence, config.CONFIDENCE_TRADE - 1), bull, bear, meta
            return "WAIT", min(bear, config.CONFIDENCE_WAIT_MAX), bull, bear, meta
        labels, n = _rejection_confirmations("sell", row, candle, sr, derivatives, smart_money)
        meta["rejection_confirmations"] = labels
        if n < min_conf and not _breakout_retest_ok("bear", st, research or {}, row):
            meta["notes"].append(f"Resistance SELL needs {min_conf}+ rejection confirms ({n}/{min_conf})")
            meta["entry_allowed"] = False
            if confidence >= config.CONFIDENCE_WATCHLIST:
                return "WATCHLIST SELL", min(confidence, config.CONFIDENCE_TRADE - 1), bull, bear, meta
            return "WAIT", min(bear, config.CONFIDENCE_WAIT_MAX), bull, bear, meta
        z = sr.get("nearest_resistance") or {}
        meta["sl_zone_price"] = z.get("price") or sr.get("range_high")
        meta["sl_side"] = "resistance"
        meta["notes"].append(f"Resistance SELL — {n} rejection confirms: {', '.join(labels[:3])}")
        if z.get("touches", 0) >= 2:
            meta["notes"].append(f"Rejected level ${z.get('price', 0):,.0f} ({z['touches']} times)")

    if sr.get("is_range_regime"):
        meta["notes"].append("Range regime — fade S/R extremes only")

    return action, confidence, bull, bear, meta


def zone_stop_loss(
    entry: float,
    is_buy: bool,
    sr_meta: dict,
    row: pd.Series,
) -> float | None:
    """SL beyond rejection zone with ATR/points buffer."""
    zone = sr_meta.get("sl_zone_price")
    if not zone:
        return None
    atr = _f(row, "atr") or entry * 0.012
    pts_min = float(getattr(config, "SR_SL_BUFFER_POINTS_MIN", 100))
    pts_max = float(getattr(config, "SR_SL_BUFFER_POINTS_MAX", 200))
    buf = max(pts_min, min(pts_max, atr * float(getattr(config, "SR_SL_BUFFER_ATR_MULT", 0.45))))
    if is_buy:
        return round(float(zone) - buf, 2)
    return round(float(zone) + buf, 2)


def explain_sr_decision(sr: dict, action: str, meta: dict) -> str:
    """Human-readable proof line for dashboard/logs."""
    parts = [
        f"Range ${sr.get('range_low', 0):,.0f}–${sr.get('range_high', 0):,.0f}",
        f"Position {sr.get('position_pct', 0) * 100:.0f}% of range",
    ]
    if sr.get("nearest_resistance"):
        r = sr["nearest_resistance"]
        parts.append(f"Resistance ${r['price']:,.0f} ({r.get('touches', 0)} rejections)")
    if sr.get("nearest_support"):
        s = sr["nearest_support"]
        parts.append(f"Support ${s['price']:,.0f} ({s.get('touches', 0)} defends)")
    if meta.get("rejection_confirmations"):
        parts.append("Confirms: " + ", ".join(meta["rejection_confirmations"][:4]))
    parts.extend(meta.get("notes", [])[:2])
    return " · ".join(parts)
