"""
Flatten TradingSignal + analysis row into a dashboard-safe JSON view.
All values are JSON-native (no numpy); missing fields get defaults.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config


def _num(v, default: float = 0.0) -> float:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _str(v, default: str = "—") -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    s = str(v).strip()
    return s if s else default


def _market_state_label(state: str) -> str:
    mapping = {
        "trend_continuation_bull": "Trending Bullish",
        "trend_continuation_bear": "Trending Bearish",
        "bull_pullback_retest": "Pullback Retest (Bull)",
        "bear_pullback_retest": "Pullback Retest (Bear)",
        "range_chop": "Ranging / Chop",
        "panic_dump_oversold": "Panic Dump / Oversold",
        "overbought_extension": "Overbought Extension",
        "overbought_rejection_setup": "Rejection Setup",
        "oversold_bounce_setup": "Oversold Bounce",
        "breakout_bull": "Breakout Bullish",
        "breakout_bear": "Breakout Bearish",
    }
    return mapping.get(state, state.replace("_", " ").title() if state else "Unclear")


def _structure_meaning(row: pd.Series, structure_bias: str, market_state: str) -> str:
    if _num(row.get("hh")) and _num(row.get("hl")):
        return "Bullish continuation (HH + HL)"
    if _num(row.get("lh")) and _num(row.get("ll")):
        return "Bearish continuation (LH + LL)"
    if structure_bias == "bullish":
        return "Bullish structure building"
    if structure_bias == "bearish":
        return "Bearish structure building"
    if "range" in market_state or market_state == "range_chop":
        return "Ranging — no clear direction"
    if "retest" in market_state:
        return "Pullback retest in progress"
    if "reversal" in market_state or "rejection" in market_state:
        return "Potential reversal zone"
    return "Structure unclear — wait for confirmation"


def _smc_alerts(row: pd.Series, candle: dict) -> list[str]:
    alerts: list[str] = []
    trap = _str(candle.get("fake_trap_type"), "")
    if trap == "bear_trap" or trap == "shorts_trap":
        alerts.append("Shorts trap detected")
    if trap == "bull_trap" or trap == "longs_trap":
        alerts.append("Longs trap detected")
    if bool(row.get("fake_breakout")) or candle.get("fake_breakout"):
        if trap in ("bull_trap", "longs_trap"):
            alerts.append("Fake breakout (bull trap)")
        elif trap in ("bear_trap", "shorts_trap"):
            alerts.append("Fake breakdown (bear trap)")
        else:
            alerts.append("Fake breakout / breakdown")
    patterns = candle.get("patterns") or []
    pstr = " ".join(patterns).lower()
    if "liquidity" in pstr or "sweep" in pstr:
        alerts.append("Liquidity grab / sweep")
    if "rejection" in pstr or "pin" in pstr:
        alerts.append("Stop hunt / rejection wick")
    if not alerts:
        alerts.append("No active SMC trap on last closed candle")
    return alerts


def _format_reasons(reasons: list[str]) -> list[str]:
    out: list[str] = []
    for r in reasons:
        line = r.strip()
        if not line:
            continue
        if line.startswith(("✓", "✗", "✅", "❌", "⚠")):
            out.append(line)
            continue
        if ": ✓" in line or line.endswith("✓"):
            out.append("✅ " + line.replace(": ✓", "").replace("✓", "").strip())
        elif ": ✗" in line or line.endswith("✗"):
            out.append("❌ " + line.replace(": ✗", "").replace("✗", "").strip())
        elif "conflict" in line.lower() or "blocked" in line.lower():
            out.append("⚠ " + line)
        elif "News" in line and "bearish" in line.lower():
            out.append("⚠ " + line)
        else:
            out.append("• " + line)
    return out[:12]


def build_dashboard_payload(signal, row: pd.Series | None = None, candle: dict | None = None) -> dict[str, Any]:
    """Single dashboard object — frontend reads `dashboard` first."""
    row = row if row is not None else pd.Series(dtype=float)
    candle = candle or {}

    action = _str(signal.action, "WAIT")
    conf = _num(signal.confidence_pct, 0)
    vol = _num(signal.volume_ratio, 0)
    news_sent = _str(signal.news_sentiment, "neutral")
    news_score = _num(signal.news_score, 0)
    mstate = _str(signal.market_state, "unclear")

    def _flag(key: str) -> bool:
        if len(row) == 0:
            return False
        v = row.get(key, False)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return False
        return bool(v)

    hh, hl, lh, ll = _flag("hh"), _flag("hl"), _flag("lh"), _flag("ll")

    structure_pts = []
    if hh:
        structure_pts.append("HH")
    if hl:
        structure_pts.append("HL")
    if lh:
        structure_pts.append("LH")
    if ll:
        structure_pts.append("LL")
    structure_display = " · ".join(structure_pts) if structure_pts else "No fresh pivot flag"

    smc = _smc_alerts(row, {
        "fake_breakout": signal.fake_breakout,
        "fake_trap_type": signal.fake_trap_type,
        "patterns": signal.candle_patterns,
    })

    research = getattr(signal, "research", None) or {}
    patterns = signal.candle_patterns or []
    candle_txt = research.get("pattern_display") or (
        ", ".join(patterns) if patterns else _str(signal.candle_reason, "None detected")
    )

    is_trade = "BUY" in action or "SELL" in action
    is_wait = action == "WAIT"
    wait_why = _str(signal.wait_explanation, "")
    if is_wait and not wait_why:
        wait_why = "Setup incomplete — see reasons below"

    lc = getattr(signal, "lifecycle", None) or {}
    health = getattr(signal, "signal_health", "neutral")
    status_label = getattr(signal, "signal_status", action)
    smart_money = getattr(signal, "smart_money", None) or {}
    trade_mgmt = getattr(signal, "trade_management", None) or lc.get("trade_management") or {}
    mem = getattr(signal, "market_memory", None) or research.get("market_memory") or {}
    mtf = research.get("multi_timeframe") or getattr(signal, "_mtf", None) or {}
    mtype = research.get("market_type") or getattr(signal, "_market_type", None) or {}
    bp = research.get("balanced_pro") or {}
    mtf_conflict = bp.get("mtf_conflict") or {}
    if not mtf_conflict.get("active"):
        from multi_timeframe import build_mtf_conflict_banner

        mtf_conflict = build_mtf_conflict_banner(action, mtf)

    def _fmt_zone(z) -> str:
        if not z:
            return "—"
        return f"${float(z.get('price', 0)):,.0f} ({z.get('touches', 0)}×)"

    def _fmt_zones(zones: list) -> list[str]:
        return [_fmt_zone(z) for z in (zones or [])[:4]] or ["—"]

    live_px = _num(signal.live_price)

    def _nearest_zone_payload(z: dict | None) -> dict[str, Any]:
        if not z:
            return {"label": "—", "price": None, "distance_pct": None}
        price = float(z.get("price", 0) or 0)
        dist = None
        if live_px > 0 and price > 0:
            dist = round(abs(price - live_px) / live_px * 100.0, 2)
        return {"label": _fmt_zone(z), "price": price, "distance_pct": dist}

    def _px_band(lo, hi) -> str:
        if not lo and not hi:
            return "—"
        try:
            return f"${float(lo):,.0f} – ${float(hi):,.0f}"
        except (TypeError, ValueError):
            return "—"

    return {
        "signal": {
            "action": action,
            "mtf_conflict": mtf_conflict,
            "confidence_pct": conf,
            "strength_pct": conf,
            "live_confidence": _num(getattr(signal, "live_confidence", conf)),
            "entry_confidence": _num(getattr(signal, "entry_confidence", conf)),
            "locked": bool(signal.signal_locked),
            "status_label": status_label,
            "health": health,
            "health_emoji": {
                "strong": "🟢",
                "weakening": "🟡",
                "invalidated": "🔴",
                "exit_risk": "🔴",
            }.get(health, "⚪"),
            "is_active": bool(getattr(signal, "is_active_signal", False)),
        },
        "lifecycle": lc,
        "prices": {
            "current_live_price": _num(signal.live_price),
            "latest_candle_close_price": _num(signal.candle_close_price),
        },
        "market": {
            "market_state": mstate,
            "market_state_label": _market_state_label(mstate),
            "trend": _str(signal.trend, "Neutral"),
            "news_sentiment": f"{news_sent.title()} ({news_score:+.0f})",
            "news_score": news_score,
            "candle_pattern": candle_txt,
            "volume_strength": (
                f"{vol:.2f}× Strong" if vol >= 1.5
                else f"{vol:.2f}× OK" if vol >= 1.15
                else f"{vol:.2f}× Weak"
            ),
            "volume_ratio": vol,
        },
        "indicators": {
            "ema20": _num(signal.ema_fast),
            "ema50": _num(signal.ema_slow),
            "ema200": _num(signal.ema_200),
            "rsi": _num(signal.rsi, 50),
            "atr": _num(signal.atr),
            "atr_pct": _num(signal.atr_pct),
            "volume_ratio": vol,
            "macd": _num(row.get("macd", 0)) if len(row) else 0,
            "macd_hist": _num(row.get("macd_hist", 0)) if len(row) else 0,
            "momentum_score": research.get("momentum_score")
            or (research.get("indicator_research") or {}).get("momentum_score", 0),
            "role": "confirm_only",
        },
        "structure": {
            "hh": hh,
            "hl": hl,
            "lh": lh,
            "ll": ll,
            "points": structure_display,
            "bias": _str(signal.structure_bias, "neutral"),
            "meaning": _structure_meaning(row, _str(signal.structure_bias), mstate),
        },
        "smc": {
            "alerts": smc,
            "fake_breakout": bool(signal.fake_breakout),
            "trap_type": _str(signal.fake_trap_type, "none"),
            "details": _str(signal.fake_breakout_details, ""),
        },
        "smart_money": {
            "whale_long_zone": _px_band(
                smart_money.get("whale_long_zone_low"),
                smart_money.get("whale_long_zone_high"),
            ),
            "whale_short_zone": _px_band(
                smart_money.get("whale_short_zone_low"),
                smart_money.get("whale_short_zone_high"),
            ),
            "long_liquidation_zone": _px_band(
                smart_money.get("long_liquidation_zone_low"),
                smart_money.get("long_liquidation_zone_high"),
            ),
            "short_liquidation_zone": _px_band(
                smart_money.get("short_liquidation_zone_low"),
                smart_money.get("short_liquidation_zone_high"),
            ),
            "order_block_bull": _px_band(
                smart_money.get("order_block_bull_low"),
                smart_money.get("order_block_bull_high"),
            ),
            "order_block_bear": _px_band(
                smart_money.get("order_block_bear_low"),
                smart_money.get("order_block_bear_high"),
            ),
            "liquidity_sweep_risk_pct": smart_money.get("liquidity_sweep_risk_pct", 0),
            "stop_hunt_risk_pct": smart_money.get("stop_hunt_risk_pct", 0),
            "retail_trap_probability": smart_money.get("retail_trap_probability", "Low"),
            "institutional_bias": smart_money.get("institutional_bias", "Neutral"),
            "market_maker_trap": smart_money.get("market_maker_trap", "None"),
            "rejection_zone": smart_money.get("rejection_zone", "None"),
            "trapped_longs": bool(smart_money.get("trapped_longs")),
            "trapped_shorts": bool(smart_money.get("trapped_shorts")),
            "compression": bool(smart_money.get("compression")),
            "momentum_trap": bool(smart_money.get("momentum_trap")),
            "reason_summary": smart_money.get("reason_summary", ""),
            "liquidity_context": smart_money.get("liquidity_context", []),
            "smc_alerts": smart_money.get("smc_alerts", []),
        },
        "multi_timeframe": {
            "macro_bias": mtf.get("macro_bias_label", mtf.get("macro_bias", "—")),
            "alignment_score": mtf.get("alignment_score", 0),
            "summary": mtf.get("summary", "—"),
            "15m": (mtf.get("timeframes") or {}).get("15m", {}),
            "1h": (mtf.get("timeframes") or {}).get("1h", {}),
            "4h": (mtf.get("timeframes") or {}).get("4h", {}),
            "1d": (mtf.get("timeframes") or {}).get("1d", {}),
            "major_support_4h": mtf.get("major_support_4h", 0),
            "major_resistance_4h": mtf.get("major_resistance_4h", 0),
            "notes": mtf.get("notes", []),
        },
        "market_type_panel": {
            "market_type": mtype.get("market_type", "—"),
            "type_id": mtype.get("market_type_id", ""),
            "strategy_hint": mtype.get("strategy_hint", bp.get("strategy_hint", "—")),
            "prefer_wait": mtype.get("prefer_wait", False),
            "is_choppy": mtype.get("is_choppy", False),
            "is_trending": mtype.get("is_trending", False),
        },
        "balanced_pro": bp,
        "market_intel": research.get("market_intel") or {},
        "session_context": research.get("session") or {},
        "news_deep": research.get("news_deep") or {},
        "quality_gate": research.get("quality_gate") or {},
        "probabilities": {
            "breakout_probability_pct": mem.get("breakout_probability_pct", 0),
            "reversal_probability_pct": research.get("reversal_risk_pct", 0)
            or mem.get("reversal_probability_pct", 0),
            "fake_breakout_risk_pct": research.get("fake_breakout_risk_pct", 0),
            "buyer_zone": _fmt_zones(mem.get("strong_buyer_zones"))[0]
            if mem.get("strong_buyer_zones")
            else "—",
            "seller_zone": _fmt_zones(mem.get("strong_seller_zones"))[0]
            if mem.get("strong_seller_zones")
            else "—",
        },
        "market_memory": {
            "lookback_days": mem.get("lookback_days", 7),
            "nearest_to_price": {
                "support": _nearest_zone_payload(mem.get("nearest_buyer_zone")),
                "resistance": _nearest_zone_payload(mem.get("nearest_seller_zone")),
                "live_price": live_px if live_px > 0 else None,
            },
            "historical_levels": {
                "most_defended": _fmt_zone(mem.get("most_defended_level")),
                "most_rejected": _fmt_zone(mem.get("most_rejected_level")),
            },
            "strong_buyer_zones": _fmt_zones(mem.get("strong_buyer_zones")),
            "strong_seller_zones": _fmt_zones(mem.get("strong_seller_zones")),
            "most_defended": _fmt_zone(mem.get("most_defended_level")),
            "most_rejected": _fmt_zone(mem.get("most_rejected_level")),
            "current_range": mem.get("current_range_label", "—"),
            "breakout_probability_pct": mem.get("breakout_probability_pct", 0),
            "reversal_probability_pct": mem.get("reversal_probability_pct", 0),
            "memory_bull_bias": mem.get("memory_bull_bias", 50),
            "memory_bear_bias": mem.get("memory_bear_bias", 50),
            "insight": mem.get("market_memory_insight", "—"),
            "insights": mem.get("insights", []),
            "trend_5d": mem.get("trend_5d", "—"),
            "trend_7d": mem.get("trend_7d", "—"),
        },
        "trade_management": {
            "trade_health": trade_mgmt.get("trade_health", health),
            "trade_health_label": trade_mgmt.get("trade_health_label")
            or lc.get("trade_health_label", "—"),
            "trade_health_emoji": trade_mgmt.get("trade_health_emoji")
            or lc.get("health_emoji", "⚪"),
            "reversal_probability_pct": trade_mgmt.get("reversal_probability_pct")
            or lc.get("reversal_probability_pct", 0),
            "profit_protection": trade_mgmt.get("profit_protection")
            or lc.get("profit_protection", "Not needed"),
            "momentum_status": trade_mgmt.get("momentum_status")
            or lc.get("momentum_status", "—"),
            "liquidity_context": trade_mgmt.get("liquidity_context")
            or lc.get("liquidity_context", []),
            "confirmation_count": trade_mgmt.get("confirmation_count", 0),
            "confirmation_labels": trade_mgmt.get("confirmation_labels", []),
        },
        "trade": {
            "entry": signal.entry,
            "stop_loss": signal.stop_loss,
            "take_profit_1": signal.take_profit,
            "take_profit_2": signal.take_profit_2,
            "risk_reward": signal.risk_reward,
            "is_active": bool(getattr(signal, "is_active_signal", False)) or is_trade,
            "wait_reason": wait_why if is_wait and not getattr(signal, "is_active_signal", False) else "",
        },
        "reasons": _format_reasons(list(signal.reasons or [])),
        "research": {
            "quality": research.get("research_quality", "low"),
            "decision_model": research.get("decision_model", "price_action_first"),
            "why_signal": research.get("why_signal", []),
            "bullish_factors": research.get("bullish_factors", []),
            "bearish_factors": research.get("bearish_factors", []),
            "confluence_count": research.get("confluence_count", 0),
            "confluence_max": 6,
            "strength_score": conf,
            "bullish_probability_pct": research.get("bullish_probability_pct", 0),
            "bearish_probability_pct": research.get("bearish_probability_pct", 0),
            "fake_trap_probability": research.get("fake_trap_probability", 0),
            "fake_breakout_risk_pct": research.get("fake_breakout_risk_pct", 0),
            "reversal_probability": research.get("reversal_probability", 0),
            "reversal_risk_pct": research.get("reversal_risk_pct", 0),
            "momentum_score": (research.get("indicator_research") or {}).get("momentum_score", 0),
            "market_risk": research.get("market_risk", 0),
            "technical_analysis_summary": research.get("technical_analysis_summary", ""),
            "pattern_display": research.get("pattern_display", candle_txt),
            "pattern_confidence": research.get("pattern_confidence", 0),
            "structure_label": (research.get("structure_research") or {}).get("structure_label", ""),
            "structure_reasoning": (research.get("structure_research") or {}).get("structure_reasoning", []),
            "indicator_confirm_bull": (research.get("indicator_research") or {}).get("confirm_bull", False),
            "indicator_confirm_bear": (research.get("indicator_research") or {}).get("confirm_bear", False),
            "scan_notes": research.get("scan_notes", []),
            "blocks": research.get("blocks", []),
            "chart_reading": research.get("chart_reading", []),
            "layer_scores": research.get("layer_scores", {}),
            "momentum_score": research.get("momentum_score")
            or (research.get("indicator_research") or {}).get("momentum_score", 0),
        },
    }


def merge_into_api_payload(payload: dict, signal, row: pd.Series | None = None, candle: dict | None = None) -> dict:
    """Attach dashboard + guarantee top-level fields for legacy JS."""
    from connection_health import get_connection_health

    dash = build_dashboard_payload(signal, row, candle)
    payload["dashboard"] = dash
    payload["connection"] = get_connection_health()
    payload["status"] = payload.get("status", "ok")

    p = dash["prices"]
    s = dash["signal"]
    m = dash["market"]
    ind = dash["indicators"]
    st = dash["structure"]
    tr = dash["trade"]

    payload.update({
        "action": s["action"],
        "mtf_conflict": dash["signal"].get("mtf_conflict", {}),
        "balanced_pro": dash.get("balanced_pro", {}),
        "confidence_pct": s["confidence_pct"],
        "confidence": s["confidence_pct"],
        "signal_locked": s["locked"],
        "live_price": p["current_live_price"],
        "current_live_price": p["current_live_price"],
        "candle_close_price": p["latest_candle_close_price"],
        "latest_candle_close_price": p["latest_candle_close_price"],
        "price": p["current_live_price"],
        "market_state": m["market_state"],
        "market_state_label": m["market_state_label"],
        "trend": m["trend"],
        "news_sentiment": m["news_sentiment"],
        "news_score": m["news_score"],
        "candle_patterns": signal.candle_patterns or [],
        "candle_reason": m["candle_pattern"],
        "volume_ratio": ind["volume_ratio"],
        "volume_strength": m["volume_strength"],
        "ema_fast": ind["ema20"],
        "ema_slow": ind["ema50"],
        "ema_200": ind["ema200"],
        "rsi": ind["rsi"],
        "atr": ind["atr"],
        "atr_pct": ind["atr_pct"],
        "structure_bias": st["bias"],
        "structure_points": st["points"],
        "structure_meaning": st["meaning"],
        "structure_hh": st["hh"],
        "structure_hl": st["hl"],
        "structure_lh": st["lh"],
        "structure_ll": st["ll"],
        "smc_alerts": st_smc if (st_smc := dash["smc"]["alerts"]) else [],
        "fake_breakout": dash["smc"]["fake_breakout"],
        "fake_trap_type": dash["smc"]["trap_type"],
        "fake_breakout_details": dash["smc"]["details"],
        "entry": tr["entry"],
        "stop_loss": tr["stop_loss"],
        "take_profit": tr["take_profit_1"],
        "take_profit_2": tr["take_profit_2"],
        "risk_reward": tr["risk_reward"],
        "wait_explanation": tr["wait_reason"],
        "reasons": dash["reasons"],
        "reasons_raw": list(signal.reasons or []),
        "signal_status": getattr(signal, "signal_status", s["action"]),
        "signal_health": getattr(signal, "signal_health", "neutral"),
        "live_confidence": getattr(signal, "live_confidence", s["confidence_pct"]),
        "entry_confidence": getattr(signal, "entry_confidence", s["confidence_pct"]),
        "lifecycle": getattr(signal, "lifecycle", {}),
        "weakening_reasons": getattr(signal, "weakening_reasons", []),
        "is_active_signal": bool(getattr(signal, "is_active_signal", False)),
        "research": dash.get("research", {}),
        "smart_money": dash.get("smart_money", {}),
        "trade_management": dash.get("trade_management", {}),
        "market_memory": dash.get("market_memory", {}),
        "multi_timeframe": dash.get("multi_timeframe", {}),
        "market_type_panel": dash.get("market_type_panel", {}),
        "balanced_pro": dash.get("balanced_pro", {}),
        "probabilities": dash.get("probabilities", {}),
        "connection": payload.get("connection", {}),
    })
    return payload
