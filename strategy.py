"""
Professional BTCUSDT 15m signal engine.

Technicals (75%) > News (25%). Signals lock per closed candle.
"""

from __future__ import annotations

import pandas as pd

import config
from backtest import record_signal
from candle_patterns import is_bearish_reversal, is_bullish_reversal, summarize_row
from market_structure import summarize_structure
from models import TradingSignal
from news_sentiment import analyze_news, news_conflict
from deep_research import run_deep_research
from risk_levels import compute_trade_levels


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    return default if pd.isna(v) else float(v)


def _b(row: pd.Series, key: str) -> bool:
    return bool(row.get(key, False))


def _volume_spike(row: pd.Series) -> bool:
    return _f(row, "volume_ratio") >= config.VOLUME_SPIKE_MULTIPLIER


def _volume_ok(row: pd.Series) -> bool:
    return _f(row, "volume_ratio") >= 1.15


def _news_component(sentiment: str, side: str) -> float:
    """Map news to 0–100 for blending."""
    if side == "bull":
        if sentiment == "bullish":
            return 90.0
        if sentiment == "bearish":
            return 20.0
        return 50.0
    if sentiment == "bullish":
        return 20.0
    if sentiment == "bearish":
        return 90.0
    return 50.0


def _blend_technical_news(tech: float, news_comp: float) -> float:
    return round(
        tech * config.TECHNICAL_WEIGHT + news_comp * config.NEWS_WEIGHT,
        1,
    )


def _strong_technical_bull(row: pd.Series, structure: dict, candle: dict) -> bool:
    """Technicals override bearish news when structure is clearly bullish."""
    trap = candle.get("fake_trap_type", "")
    smc_bull = trap in ("bear_trap", "shorts_trap") or (
        _b(row, "fake_breakout") and trap == "bear_trap"
    )
    return sum(
        [
            _b(row, "ema_stack_bull") or (_b(row, "trend_bull") and _b(row, "price_above_ema200")),
            _b(row, "structure_bullish") or structure["market_state"]
            in (
                "trend_continuation_bull",
                "bull_pullback_retest",
                "oversold_bounce_setup",
            ),
            smc_bull or structure["market_state"] in ("bull_pullback_retest",),
            candle["confirms_buy"] or candle["bull_score"] >= 35,
            _volume_ok(row),
        ]
    ) >= 4


def _strong_technical_bear(row: pd.Series, structure: dict, candle: dict) -> bool:
    trap = candle.get("fake_trap_type", "")
    smc_bear = trap in ("bull_trap", "longs_trap") or (
        _b(row, "fake_breakout") and trap == "bull_trap"
    )
    return sum(
        [
            _b(row, "ema_stack_bear") or (_b(row, "trend_bear") and _b(row, "price_below_ema200")),
            _b(row, "structure_bearish") or structure["market_state"]
            in (
                "trend_continuation_bear",
                "bear_pullback_retest",
                "overbought_rejection_setup",
            ),
            smc_bear or _b(row, "fake_breakout"),
            candle["confirms_sell"] or candle["bear_score"] >= 35,
            _volume_ok(row),
        ]
    ) >= 4


def _score_side(row: pd.Series, side: str, structure: dict, candle: dict) -> tuple[float, dict[str, bool]]:
    rsi = _f(row, "rsi")
    trend_str = _f(row, "trend_strength")

    bull_states = (
        "trend_continuation_bull",
        "bull_pullback_retest",
        "oversold_bounce_setup",
        "panic_dump_oversold",
        "breakout_bull",
    )
    bear_states = (
        "trend_continuation_bear",
        "bear_pullback_retest",
        "overbought_rejection_setup",
        "overbought_extension",
        "breakout_bear",
    )

    if side == "bull":
        checks = {
            "EMA stack (20>50>200)": _b(row, "ema_stack_bull"),
            "EMA uptrend": _b(row, "trend_bull"),
            "HH/HL structure": _b(row, "structure_bullish"),
            "RSI momentum": config.RSI_BULL_MIN <= rsi <= config.RSI_BULL_MAX,
            "Volume confirm": _volume_spike(row),
            "Trend strength": trend_str >= config.TREND_STRENGTH_MIN,
            "Market structure": structure["market_state"] in bull_states,
            "Candle confirms": candle["confirms_buy"],
            "No fake trap": not _b(row, "fake_breakout") or candle.get("fake_trap_type") == "bear_trap",
            "Above EMA200": _b(row, "price_above_ema200"),
        }
        strength = candle["bull_score"]
    else:
        checks = {
            "EMA stack (20<50<200)": _b(row, "ema_stack_bear"),
            "EMA downtrend": _b(row, "trend_bear"),
            "LH/LL structure": _b(row, "structure_bearish"),
            "RSI momentum": config.RSI_BEAR_MIN <= rsi <= config.RSI_BEAR_MAX,
            "Volume confirm": _volume_spike(row),
            "Trend strength": trend_str >= config.TREND_STRENGTH_MIN,
            "Market structure": structure["market_state"] in bear_states,
            "Candle confirms": candle["confirms_sell"],
            "No fake trap": not _b(row, "fake_breakout") or candle.get("fake_trap_type") == "bull_trap",
            "Below EMA200": _b(row, "price_below_ema200"),
        }
        strength = candle["bear_score"]

    weights = [12, 10, 12, 10, 10, 8, 12, 14, 8, 4]
    earned = sum(w for c, w in zip(checks.values(), weights) if c)
    base = earned / sum(weights) * 100

    if checks.get("Candle confirms"):
        base += min(10, (strength / config.PATTERN_SCORE_MAX) * 10)
    elif strength >= 30:
        base -= 5

    return round(min(100, max(0, base)), 1), checks


def _apply_news_blend(
    tech_score: float,
    side: str,
    news: dict,
    strong_technical: bool,
) -> tuple[float, bool]:
    sentiment = news["sentiment"]
    news_comp = _news_component(sentiment, side)
    blended = _blend_technical_news(tech_score, news_comp)
    conflict = news_conflict(sentiment, "BUY" if side == "bull" else "SELL")

    if conflict and not strong_technical:
        blended = max(0, blended - config.NEWS_CONFLICT_PENALTY)
    elif strong_technical:
        blended = tech_score

    return round(min(100, blended), 1), conflict


def _classify_action(side: str, score: float) -> str:
    if side == "bull":
        if score >= config.CONFIDENCE_STRONG:
            return "STRONG BUY"
        if score >= config.CONFIDENCE_TRADE:
            return "BUY"
        if score >= config.CONFIDENCE_WATCHLIST:
            return "WATCHLIST BUY"
    else:
        if score >= config.CONFIDENCE_STRONG:
            return "STRONG SELL"
        if score >= config.CONFIDENCE_TRADE:
            return "SELL"
        if score >= config.CONFIDENCE_WATCHLIST:
            return "WATCHLIST SELL"
    return "WAIT"


def _wait_explanation(
    row: pd.Series,
    structure: dict,
    bull_score: float,
    bear_score: float,
    blocks: list[str],
) -> str:
    rsi = _f(row, "rsi")
    parts: list[str] = []

    if rsi < config.RSI_EXTREME_OVERSOLD:
        parts.append("Extreme oversold — wait for confirmation")
    elif rsi > config.RSI_EXTREME_OVERBOUGHT:
        parts.append("Extreme overbought — avoid chasing")
    elif structure["market_state"] == "range_chop":
        parts.append("Ranging market — wait for breakout + retest")
    elif bull_score >= config.CONFIDENCE_WATCHLIST:
        parts.append("Bullish watchlist — setup building, not full entry yet")
    elif bear_score >= config.CONFIDENCE_WATCHLIST:
        parts.append("Bearish watchlist — setup building, not full entry yet")
    else:
        parts.append("Mixed signals — no edge")

    if structure["late_entry_warning"]:
        parts.append(structure["late_entry_warning"])
    if blocks:
        parts.append(blocks[0])
    return " · ".join(parts[:3])


def _fake_breakout_details(row: pd.Series, candle: dict) -> str:
    if not candle["fake_breakout"]:
        return ""
    trap = candle.get("fake_trap_type", "")
    vol = _f(row, "volume_ratio")
    parts = [f"Trap: {trap}" if trap else "Wick rejection at key level"]
    if vol < config.VOLUME_SPIKE_MULTIPLIER:
        parts.append("breakout lacked volume")
    return " · ".join(parts)


def _trend_label(row: pd.Series) -> str:
    if _b(row, "ema_stack_bull"):
        return "Bullish (EMA20>50>200)"
    if _b(row, "ema_stack_bear"):
        return "Bearish (EMA20<50<200)"
    if _b(row, "trend_bull"):
        return "Bullish"
    if _b(row, "trend_bear"):
        return "Bearish"
    return "Neutral"


def _is_trade_action(action: str) -> bool:
    return "BUY" in action or "SELL" in action


def analyze(
    df: pd.DataFrame,
    live_price: float,
    closed_row: pd.Series,
    forming_row: pd.Series | None = None,
) -> TradingSignal:
    from engine_profile import stage as profile_stage

    monitor: dict = {"forming_row": forming_row}
    row = closed_row
    candle_close = _f(row, "close")
    candle = summarize_row(row)
    structure = summarize_structure(row)

    with profile_stage("news_session"):
        news = analyze_news()
        news_deep = __import__("news_sentiment", fromlist=["analyze_news_deep"]).analyze_news_deep()
        from session_context import analyze_session

        session = analyze_session()

    bull_tech, bull_checks = _score_side(row, "bull", structure, candle)
    bear_tech, bear_checks = _score_side(row, "bear", structure, candle)

    strong_bull = _strong_technical_bull(row, structure, candle)
    strong_bear = _strong_technical_bear(row, structure, candle)

    bull_score, bull_news_conflict = _apply_news_blend(bull_tech, "bull", news, strong_bull)
    bear_score, bear_news_conflict = _apply_news_blend(bear_tech, "bear", news, strong_bear)

    blocks: list[str] = []
    block_sell_rev = _f(row, "rsi") < config.RSI_OVERSOLD + 3 and is_bullish_reversal(row)
    block_buy_rev = _f(row, "rsi") > config.RSI_OVERBOUGHT - 3 and is_bearish_reversal(row)

    if _f(row, "rsi") < config.RSI_EXTREME_OVERSOLD and not structure["strong_bear_continuation"]:
        if not strong_bear:
            bear_score = min(bear_score, config.CONFIDENCE_WATCHLIST - 1)

    if _f(row, "rsi") > config.RSI_EXTREME_OVERBOUGHT and not structure["strong_bull_continuation"]:
        if not strong_bull:
            bull_score = min(bull_score, config.CONFIDENCE_WATCHLIST - 1)

    if structure["block_late_sell"] and not strong_bear:
        early_pre = _f(row, "volume_ratio") >= 1.2 and _b(row, "trend_bear")
        if not early_pre:
            bear_score = min(bear_score, 62)
    if structure["block_late_buy"] and not strong_bull:
        early_pre = _f(row, "volume_ratio") >= 1.2 and _b(row, "trend_bull")
        if not early_pre:
            bull_score = min(bull_score, 62)

    from live_candle import analyze_forming_candle

    forming_intel: dict = {}
    if config.LIVE_CANDLE_ANALYSIS and forming_row is not None:
        forming_intel = analyze_forming_candle(df, forming_row, live_price, closed_row)

    with profile_stage("smart_money_memory"):
        closed_key = str(row.name)
        try:
            from engine_cache import get_market_memory

            market_memory = get_market_memory(df, live_price, closed_key)
        except Exception:
            from market_memory import analyze_market_memory

            market_memory = analyze_market_memory(df, live_price)

        active_pre = None
        try:
            from signal_lifecycle import get_active_for_dashboard

            active_pre = get_active_for_dashboard()
        except Exception:
            pass
        trade_side = active_pre.get("side") if active_pre and active_pre.get("active") else None
        from smart_money import analyze_smart_money

        smart_money_pre = analyze_smart_money(df, row, candle, structure, live_price, trade_side)

    with profile_stage("deep_research"):
        research = run_deep_research(
        df,
        row,
        candle,
        structure,
        news,
        bull_score,
        bear_score,
        bull_checks,
        bear_checks,
        strong_bull,
        strong_bear,
        bull_news_conflict,
        bear_news_conflict,
        market_memory=market_memory,
        live_price=live_price,
        smart_money=smart_money_pre,
        forming_intel=forming_intel,
        )

    with profile_stage("mtf_balanced_pro"):
        from multi_timeframe import analyze_multi_timeframe
        from market_type import detect_market_type
        from balanced_pro import apply_balanced_pro

        mtf = analyze_multi_timeframe(df)
        market_type = detect_market_type(row, structure, news, mtf, research)
        research = apply_balanced_pro(research, row, structure, news, mtf, market_type)

    with profile_stage("confidence_realism"):
        from confidence_realism import apply_confidence_realism

        pa_bull, pa_bear, realism_action, realism_notes, realism_meta = apply_confidence_realism(
        float(research.get("bull_score", bull_score)),
        float(research.get("bear_score", bear_score)),
        row,
        candle,
        research,
        mtf,
        market_type,
        news_bull_conflict=bull_news_conflict,
        news_bear_conflict=bear_news_conflict,
        smart_money=smart_money_pre,
    )
    research["bull_score"] = pa_bull
    research["bear_score"] = pa_bear
    research["raw_action"] = realism_action
    research["confidence_pct"] = round(
        pa_bull if "BUY" in realism_action else pa_bear if "SELL" in realism_action else max(pa_bull, pa_bear),
        1,
    )
    research["confidence_realism"] = {"notes": realism_notes, **realism_meta}
    for n in realism_notes[:4]:
        if n not in (research.get("scan_notes") or []):
            research.setdefault("scan_notes", []).append(n)

    try:
        from trade_learning import get_learning_penalty

        learn_pen = get_learning_penalty(
            structure.get("market_state", ""),
            ", ".join(candle.get("patterns") or [])[:80],
            extra_tags=["pullback_unconfirmed"] if structure.get("market_state", "").endswith("retest") else None,
        )
        if learn_pen > 0:
            research["bull_score"] = max(0, research["bull_score"] - learn_pen)
            research["bear_score"] = max(0, research["bear_score"] - learn_pen)
            research.setdefault("scan_notes", []).append(f"Learning penalty −{learn_pen:.0f}% (past mistakes)")
    except Exception:
        pass

    derivatives: dict = {}
    try:
        from engine_cache import get_derivatives_intel

        derivatives = get_derivatives_intel()
        if len(df) and "delta_imbalance_pct" in df.columns:
            derivatives["delta_imbalance_pct"] = float(df.iloc[-2].get("delta_imbalance_pct", 0))
    except Exception:
        try:
            from binance_data import fetch_derivatives_intel

            derivatives = fetch_derivatives_intel()
            if len(df) and "delta_imbalance_pct" in df.columns:
                derivatives["delta_imbalance_pct"] = float(df.iloc[-2].get("delta_imbalance_pct", 0))
        except Exception:
            pass

    from market_intel import analyze_market_intel

    with profile_stage("market_intel_pullback"):
        market_intel = analyze_market_intel(
            df, row, candle, structure, smart_money_pre, derivatives, session, news_deep
        )
        research["market_intel"] = market_intel
        research["session"] = session
        research["news_deep"] = news_deep

        from pullback_confirmation import analyze_pullback_confirmation
        from range_intelligence import analyze_range_intelligence

        pb_bull = analyze_pullback_confirmation(
            df, row, candle, structure, derivatives, smart_money_pre, "bull"
        )
        pb_bear = analyze_pullback_confirmation(
            df, row, candle, structure, derivatives, smart_money_pre, "bear"
        )
        range_intel = analyze_range_intelligence(
            row, candle, structure, smart_money_pre, live_price, market_type
        )
        research["pullback_confirmation"] = pb_bull if pb_bull.get("confirmation_score", 0) >= pb_bear.get("confirmation_score", 0) else pb_bear
        research["pullback_bull"] = pb_bull
        research["pullback_bear"] = pb_bear
        research["range_intelligence"] = range_intel

        from sr_entry_engine import analyze_sr_structure

        sr_struct = analyze_sr_structure(
            df,
            row,
            candle,
            live_price,
            market_memory=market_memory,
            derivatives=derivatives,
            smart_money=smart_money_pre,
            market_type=market_type,
            structure=structure,
        )
        research["sr_entry"] = sr_struct

        from regime_intelligence import analyze_regime_intelligence

        regime_intel = analyze_regime_intelligence(row, structure, market_type, candle, range_intel)
        research["regime_intelligence"] = regime_intel

    from quality_gate import apply_quality_gate, update_watchlist_state

    wl_state = {}
    try:
        import json
        import os

        wf = config.WATCHLIST_STATE_FILE
        if os.path.exists(wf):
            with open(wf, encoding="utf-8") as f:
                wl_state = json.load(f)
    except Exception:
        pass

    pa_bull = research.get("bull_score", bull_score)
    pa_bear = research.get("bear_score", bear_score)
    trap = research.get("trap_filter") or {}

    action = research["raw_action"]
    confidence = research["confidence_pct"]
    sr_struct = research.get("sr_entry") or {}
    sr_meta: dict = {}

    with profile_stage("signal_filters"):
        action, confidence, qmeta = apply_quality_gate(
            action,
            confidence,
            pa_bull,
            pa_bear,
            research,
            market_intel,
            trap,
            session,
            wl_state,
        )
        research["quality_gate"] = qmeta

        try:
            import json
            import os

            os.makedirs(os.path.dirname(config.WATCHLIST_STATE_FILE) or ".", exist_ok=True)
            with open(config.WATCHLIST_STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(update_watchlist_state(action, str(row.name)), f)
        except Exception:
            pass

        research["raw_action"] = action
        research["confidence_pct"] = confidence
        if qmeta.get("notes"):
            for n in qmeta.get("notes", []):
                blocks.append(n)
        checks = bull_checks if "BUY" in action else bear_checks if "SELL" in action else bull_checks
        news_conf = bull_news_conflict or bear_news_conflict

        for b in research.get("blocks", []):
            if b not in blocks:
                blocks.append(b)

        pa_bull = research.get("bull_score", bull_score)
        pa_bear = research.get("bear_score", bear_score)
        early_ok = (
            len(research.get("early_bull_confirmations") or []) >= config.MIN_EARLY_CONFIRMATIONS
            or len(research.get("early_bear_confirmations") or []) >= config.MIN_EARLY_CONFIRMATIONS
        )
        if (
            block_buy_rev
            and not strong_bull
            and "BUY" in action
            and pa_bull < config.CONFIDENCE_STRONG
            and not research.get("execution_core_bull")
            and not early_ok
            and pa_bull < config.CONFIDENCE_TRADE
        ):
            action = "WAIT"
            blocks.append("Blocked BUY — overbought + bearish reversal candle")
        if (
            block_sell_rev
            and not strong_bear
            and "SELL" in action
            and pa_bear < config.CONFIDENCE_STRONG
            and not research.get("execution_core_bear")
            and not early_ok
            and pa_bear < config.CONFIDENCE_TRADE
        ):
            action = "WAIT"
            blocks.append("Blocked SELL — oversold + bullish reversal candle")

        from signal_classifier import enforce_score_action

        trap = research.get("trap_filter") or {}
        action, confidence, _ = enforce_score_action(
            pa_bull,
            pa_bear,
            action,
            trap_block_bull=trap.get("block_bull", False) and not early_ok,
            trap_block_bear=trap.get("block_bear", False) and not early_ok,
            early_bull_ok=len(research.get("early_bull_confirmations") or []) >= config.MIN_EARLY_CONFIRMATIONS,
            early_bear_ok=len(research.get("early_bear_confirmations") or []) >= config.MIN_EARLY_CONFIRMATIONS,
            momentum_expansion_bull=bool(forming_intel.get("momentum_expansion_bull")),
            momentum_expansion_bear=bool(forming_intel.get("momentum_expansion_bear")),
        )

        from trend_filter_engine import apply_trend_filter_engine

        action, confidence, pa_bull, pa_bear, trend_meta = apply_trend_filter_engine(
            action,
            confidence,
            pa_bull,
            pa_bear,
            df=df,
            row=row,
            candle=candle,
            structure=structure,
            research=research,
            derivatives=derivatives,
            smart_money=smart_money_pre,
            market_type=market_type,
            regime_intel=regime_intel,
            forming_intel=forming_intel,
        )
        research["trend_filter"] = trend_meta
        research["bull_score"] = pa_bull
        research["bear_score"] = pa_bear
        research["raw_action"] = action
        research["confidence_pct"] = confidence
        if trend_meta.get("notes"):
            for n in trend_meta["notes"]:
                blocks.append(n)

        from pullback_precision_engine import apply_pullback_precision_engine

        action, confidence, pa_bull, pa_bear, pb_meta = apply_pullback_precision_engine(
            action,
            confidence,
            pa_bull,
            pa_bear,
            df=df,
            row=row,
            candle=candle,
            structure=structure,
            derivatives=derivatives,
            smart_money=smart_money_pre,
            market_type=market_type,
        )
        research["pullback_precision"] = pb_meta
        research["bull_score"] = pa_bull
        research["bear_score"] = pa_bear
        research["raw_action"] = action
        research["confidence_pct"] = confidence
        if pb_meta.get("notes"):
            for n in pb_meta["notes"]:
                blocks.append(n)

        from sr_entry_engine import apply_sr_entry_gate_full, explain_sr_decision

        action, confidence, pa_bull, pa_bear, sr_meta = apply_sr_entry_gate_full(
            action,
            confidence,
            pa_bull,
            pa_bear,
            sr_struct,
            row,
            candle,
            structure=structure,
            research=research,
            range_intel=range_intel,
            derivatives=derivatives,
            smart_money=smart_money_pre,
        )
        research["sr_entry_gate"] = sr_meta
        research["bull_score"] = pa_bull
        research["bear_score"] = pa_bear
        research["raw_action"] = action
        research["confidence_pct"] = confidence
        if sr_meta.get("applied") and sr_meta.get("notes"):
            for n in sr_meta["notes"]:
                blocks.append(n)
            research.setdefault("scan_notes", []).append(
                explain_sr_decision(sr_struct, action, sr_meta)
            )

        from signal_quality_filter import apply_signal_quality_filter

        side_pb = pb_bull if "BUY" in action else pb_bear if "SELL" in action else pb_bull
        action, confidence, sqmeta = apply_signal_quality_filter(
            action,
            confidence,
            pa_bull,
            pa_bear,
            row,
            candle,
            structure,
            research,
            side_pb,
            range_intel,
            market_type,
        )
        research["signal_quality"] = sqmeta
        research["raw_action"] = action
        research["confidence_pct"] = confidence
        if sqmeta.get("notes"):
            for n in sqmeta["notes"]:
                blocks.append(n)

        from confidence_realism import finalize_confidence

        action, confidence, fin_notes = finalize_confidence(
            action, confidence, pa_bull, pa_bear, row, candle, research
        )
        if "BUY" in action:
            pa_bull = min(pa_bull, confidence)
        elif "SELL" in action:
            pa_bear = min(pa_bear, confidence)
        research["bull_score"] = pa_bull
        research["bear_score"] = pa_bear
        research["raw_action"] = action
        research["confidence_pct"] = confidence
        if fin_notes:
            research.setdefault("confidence_realism", {}).setdefault("notes", []).extend(fin_notes[:3])

    if strong_bull and news_conf and _is_trade_action(action):
        blocks.append("News bearish but strong technicals override (15m priority)")
        news_conf = False
    if strong_bear and news_conf and _is_trade_action(action):
        blocks.append("News bullish but strong technicals override (15m priority)")
        news_conf = False

    wait_explanation = ""
    entry = stop_loss = take_profit = take_profit_2 = rr = None
    if action == "WAIT":
        wait_explanation = research.get("technical_analysis_summary") or _wait_explanation(
            row, structure, research.get("bull_score", bull_score), research.get("bear_score", bear_score), blocks
        )
    elif action.startswith("WATCHLIST"):
        wait_explanation = "Watchlist — confidence 60–74, monitor for full entry"
        entry, stop_loss, take_profit, take_profit_2, rr = compute_trade_levels(
            row,
            action.replace("WATCHLIST ", ""),
            candle_close,
            structure,
            market_type,
            sr_entry=sr_meta,
        )
    else:
        entry, stop_loss, take_profit, take_profit_2, rr = compute_trade_levels(
            row, action, candle_close, structure, market_type, sr_entry=sr_meta
        )

    closed_candle_time = str(row.name)
    raw_snapshot = {
        "action": action,
        "confidence_pct": round(confidence, 1),
        "entry": entry,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "take_profit_2": take_profit_2,
        "risk_reward": rr,
        "entry_quality_tier": sqmeta.get("tier", "medium"),
        "continuation_confirmed": sqmeta.get("continuation_confirmed", False),
    }
    from signal_lifecycle import apply_lifecycle

    smart_money = smart_money_pre

    forming_row = forming_row if forming_row is not None else monitor.get("forming_row")
    forming_candle = (
        summarize_row(forming_row) if forming_row is not None and len(forming_row) else candle
    )

    final_bull = float(research.get("bull_score", pa_bull))
    final_bear = float(research.get("bear_score", pa_bear))

    lifecycle_monitor = {
        "bull_score": final_bull,
        "bear_score": final_bear,
        "pipeline_confidence": round(confidence, 1),
        "live_price": live_price,
        "closed_row": row,
        "candle": candle,
        "structure": structure,
        "forming_row": forming_row,
        "forming_candle": forming_candle,
        "forming_intel": forming_intel,
        "forming_candle_time": str(forming_row.name) if forming_row is not None else closed_candle_time,
        "market_state": structure.get("market_state", ""),
        "smart_money": smart_money,
        "derivatives": derivatives,
        "research": research,
    }

    with profile_stage("lifecycle"):
        lc = apply_lifecycle(
            closed_candle_time,
            action,
            raw_snapshot,
            live_price,
            lifecycle_monitor,
        )

    action = lc.action
    confidence = lc.confidence_pct
    entry = lc.entry
    stop_loss = lc.stop_loss
    take_profit = lc.take_profit
    take_profit_2 = lc.take_profit_2
    rr = lc.risk_reward
    is_locked = lc.signal_locked
    signal_status = lc.signal_status
    signal_health = lc.health
    lifecycle_data = lc.lifecycle
    weakening_reasons = lc.weakening_reasons
    live_confidence = lc.live_confidence
    entry_confidence = lc.entry_confidence

    if lc.telegram_weakening:
        from telegram_alerts import send_weakening_alert

        send_weakening_alert(lc.telegram_weakening)

    if lc.telegram_exit:
        from telegram_alerts import send_profit_exit_alert

        send_profit_exit_alert(lc.telegram_exit)

    if lc.telegram_events:
        from telegram_alerts import send_lifecycle_event

        for ev in lc.telegram_events:
            send_lifecycle_event(ev)

    reasons: list[str] = []
    if research.get("technical_analysis_summary"):
        reasons.append(research["technical_analysis_summary"])
    reasons.append(
        f"Bull {research.get('bullish_probability_pct', 0):.0f}% · "
        f"Bear {research.get('bearish_probability_pct', 0):.0f}% · "
        f"Fake breakout {research.get('fake_breakout_risk_pct', 0):.0f}% · "
        f"Reversal {research.get('reversal_risk_pct', 0):.0f}%"
    )
    ind_conf = research.get("indicator_research") or {}
    reasons.append(
        f"Indicator confirm (support only): BUY={'yes' if ind_conf.get('confirm_bull') else 'no'} · "
        f"SELL={'yes' if ind_conf.get('confirm_bear') else 'no'}"
    )
    reasons.append(f"Quality: {research.get('research_quality', 'low')} · price-action-first")
    if research.get("why_signal"):
        reasons.extend(research["why_signal"][:2])
    if research.get("bullish_factors"):
        reasons.append("Bullish: " + ", ".join(research["bullish_factors"][:4]))
    if research.get("bearish_factors"):
        reasons.append("Bearish: " + ", ".join(research["bearish_factors"][:4]))
    for note in research.get("scan_notes", [])[:2]:
        reasons.append(note)
    if market_memory.get("market_memory_insight"):
        reasons.append(f"Memory: {market_memory['market_memory_insight']}")
    for mn in research.get("memory_notes", [])[:2]:
        reasons.append(mn)
    bp = research.get("balanced_pro") or {}
    if bp.get("enabled"):
        reasons.append(f"Balanced Pro · {bp.get('market_type', '')}")
        if bp.get("mtf_summary"):
            reasons.append(f"MTF: {bp['mtf_summary'][:120]}")
        if bp.get("strategy_hint"):
            reasons.append(bp["strategy_hint"][:100])
    for name, ok in list(checks.items())[:4]:
        reasons.append(f"[confirm] {name}: {'✓' if ok else '✗'}")
    if candle.get("pattern_display"):
        reasons.append(f"Candle: {candle['pattern_display']}")
    elif candle["reason"]:
        reasons.append(f"Candles: {candle['reason']}")
    reasons.append(f"Structure: {row.get('structure_bias', 'neutral')}")
    if structure["market_state"]:
        reasons.append(f"Market: {structure['market_state'].replace('_', ' ')}")
    reasons.append(
        f"Legacy indicator blend (confirm only): bull {bull_tech}% / bear {bear_tech}%"
    )
    ls = research.get("layer_scores") or {}
    if ls:
        reasons.append(
            f"PA layers — structure {ls.get('structure_bull', 0):.0f}/{ls.get('structure_bear', 0):.0f} · "
            f"price action {ls.get('price_action_bull', 0):.0f}/{ls.get('price_action_bear', 0):.0f}"
        )
    if market_intel.get("summary"):
        reasons.append(f"Institutional edge: {market_intel['summary'][:100]}")
    if session.get("summary"):
        reasons.append(f"Session ({session.get('session')}): {session['summary'][:80]}")
    nd = research.get("news_deep") or {}
    if nd.get("themes"):
        reasons.append(f"Macro: {', '.join(nd['themes'][:3])} · {nd.get('macro_bias', 'neutral')}")
    if news["headlines"]:
        reasons.append(f"News ({config.NEWS_WEIGHT:.0%} weight): {news['sentiment']} ({news['score']:+.0f})")
    for b in blocks:
        reasons.append(b)
    if wait_explanation and action == "WAIT":
        reasons.append(wait_explanation)
    if lc.is_active:
        reasons.insert(
            0,
            f"🟢 {signal_status} — monitored every minute; invalidates if momentum/structure fails",
        )
    elif lc.closed_event:
        reasons.insert(0, f"Signal {lc.closed_event.replace('_', ' ')} — fresh analysis active")
        if weakening_reasons:
            reasons.insert(1, f"⚠ Weakening: live confidence {entry_confidence:.0f}% → {live_confidence:.0f}%")
            for w in weakening_reasons[:3]:
                reasons.insert(2, f"  · {w}")

    reason = f"{action} — " + " | ".join(reasons[:8])

    from market_data import get_last_provider

    signal = TradingSignal(
        action=action,
        confidence_pct=round(confidence, 1),
        reason=reason,
        reasons=reasons,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        take_profit_2=take_profit_2,
        risk_reward=rr,
        live_price=round(live_price, 2),
        candle_close_price=round(candle_close, 2),
        price=round(live_price, 2),
        trend=_trend_label(row),
        signal_locked=is_locked,
        signal_status=signal_status,
        signal_health=signal_health,
        live_confidence=live_confidence,
        entry_confidence=entry_confidence,
        lifecycle=lifecycle_data,
        weakening_reasons=weakening_reasons,
        is_active_signal=lc.is_active,
        closed_candle_time=closed_candle_time,
        data_provider=get_last_provider(),
        ema_fast=round(_f(row, "ema_fast"), 2),
        ema_slow=round(_f(row, "ema_slow"), 2),
        ema_200=round(_f(row, "ema_200"), 2),
        rsi=round(_f(row, "rsi"), 2),
        atr=round(_f(row, "atr"), 2),
        atr_pct=round(_f(row, "atr_pct"), 3),
        volume_ratio=round(_f(row, "volume_ratio"), 2),
        trend_strength=round(_f(row, "trend_strength"), 3),
        structure_bias=str(row.get("structure_bias", "neutral")),
        support=round(_f(row, "support"), 2),
        resistance=round(_f(row, "resistance"), 2),
        swing_high=round(_f(row, "swing_high"), 2),
        swing_low=round(_f(row, "swing_low"), 2),
        market_state=structure["market_state"],
        late_entry_risk=structure["late_entry_risk"],
        late_entry_warning=structure["late_entry_warning"],
        wait_explanation=wait_explanation,
        fake_breakout=candle["fake_breakout"],
        fake_trap_type=candle.get("fake_trap_type", ""),
        fake_breakout_details=_fake_breakout_details(row, candle),
        candle_patterns=candle["patterns"],
        candle_reason=candle["reason"],
        candle_strength=candle["strength"],
        candle_confirms_buy=candle["confirms_buy"],
        candle_confirms_sell=candle["confirms_sell"],
        news_sentiment=news["sentiment"],
        news_score=news["score"],
        news_headlines=news["headlines"],
        news_conflict=news_conf,
        block_buy_reversal=block_buy_rev,
        block_sell_reversal=block_sell_rev,
        technical_bull_score=bull_tech,
        technical_bear_score=bear_tech,
        strong_technical_bull=strong_bull,
        strong_technical_bear=strong_bear,
        research=research,
        smart_money=smart_money,
        trade_management=lc.trade_management or lifecycle_data.get("trade_management", {}),
        market_memory=market_memory,
    )

    signal._mtf = mtf  # noqa: SLF001
    signal._market_type = market_type  # noqa: SLF001
    signal._analysis_row = row  # noqa: SLF001 — for dashboard payload
    signal._candle_summary = candle
    record_signal(signal, live_price, closed_candle_time)
    return signal


def run_analysis() -> TradingSignal:
    from engine_cache import prefetch_scan_data, _last_prefetch_ms
    from engine_profile import clear as profile_clear, stage as profile_stage, merge_prefetch

    profile_clear()
    with profile_stage("prefetch_bundle"):
        bundle = prefetch_scan_data()

    live = bundle.get("live_price")
    if live is None:
        from market_data import fetch_live_price

        live = fetch_live_price()

    with profile_stage("enrich_dataframe"):
        from engine_cache import get_enriched_klines

        df = get_enriched_klines()

    closed = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
    forming = df.iloc[-1]

    with profile_stage("analyze_pipeline"):
        signal = analyze(df, live, closed, forming_row=forming)

    prof = merge_prefetch(_last_prefetch_ms)
    signal._engine_profile = prof  # noqa: SLF001
    return signal
