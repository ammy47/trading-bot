"""
Deep market research — professional price-action first, indicators confirm only.

Execution priority: capture quality trends on BTC 15m without over-filtering.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from early_entry import (
    apply_structure_confidence_boost,
    count_early_bear_confirmations,
    count_early_bull_confirmations,
)
from market_memory import apply_memory_to_scores
from price_action import run_professional_analysis
from signal_classifier import enforce_score_action
from trap_filter import evaluate_trap_filter


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def _b(row: pd.Series, key: str) -> bool:
    v = row.get(key, False)
    return bool(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else False


def _indicator_confirm_flags(
    row: pd.Series,
    bull_checks: dict[str, bool],
    bear_checks: dict[str, bool],
) -> tuple[bool, bool]:
    """Indicators as confirm layer — relaxed for BTC 15m (2 of 3 or EMA+trend)."""
    bull_hits = sum(
        [
            bull_checks.get("EMA uptrend", False) or bull_checks.get("EMA stack (20>50>200)", False),
            bull_checks.get("RSI momentum", False) or bull_checks.get("Trend strength", False),
            bull_checks.get("Volume confirm", False) or _f(row, "volume_ratio") >= config.VOLUME_MIN_EXECUTION,
        ]
    )
    bear_hits = sum(
        [
            bear_checks.get("EMA downtrend", False) or bear_checks.get("EMA stack (20<50<200)", False),
            bear_checks.get("RSI momentum", False) or bear_checks.get("Trend strength", False),
            bear_checks.get("Volume confirm", False) or _f(row, "volume_ratio") >= config.VOLUME_MIN_EXECUTION,
        ]
    )
    ind_bull = bull_hits >= 2
    ind_bear = bear_hits >= 2
    return ind_bull, ind_bear


def _execution_core_bull(
    row: pd.Series,
    structure: dict,
    bull_checks: dict[str, bool],
    pa: dict,
) -> bool:
    """EMA + structure + momentum + volume + clear trend — candle not required."""
    ms = structure.get("market_state", "")
    bull_states = (
        "trend_continuation_bull",
        "bull_pullback_retest",
        "oversold_bounce_setup",
        "breakout_bull",
        "panic_dump_oversold",
    )
    vol_ok = _f(row, "volume_ratio") >= config.VOLUME_MIN_EXECUTION
    ema_ok = (
        bull_checks.get("EMA stack (20>50>200)", False)
        or bull_checks.get("EMA uptrend", False)
        or _b(row, "trend_bull")
    )
    struct_ok = (
        bull_checks.get("Market structure", False)
        or ms in bull_states
        or _b(row, "trend_bull")
        or (pa.get("layers") or {}).get("market_structure", {}).get("bull_score", 0) >= 20
    )
    momentum_ok = (
        bull_checks.get("Trend strength", False)
        or bull_checks.get("RSI momentum", False)
        or _f(row, "momentum_score", 50) >= 42
    )
    trend_clear = ms in bull_states or ema_ok
    return ema_ok and struct_ok and momentum_ok and vol_ok and trend_clear


def _execution_core_bear(
    row: pd.Series,
    structure: dict,
    bear_checks: dict[str, bool],
    pa: dict,
) -> bool:
    ms = structure.get("market_state", "")
    bear_states = (
        "trend_continuation_bear",
        "bear_pullback_retest",
        "overbought_rejection_setup",
        "breakout_bear",
        "overbought_extension",
    )
    vol_ok = _f(row, "volume_ratio") >= config.VOLUME_MIN_EXECUTION
    ema_ok = (
        bear_checks.get("EMA stack (20<50<200)", False)
        or bear_checks.get("EMA downtrend", False)
        or _b(row, "trend_bear")
    )
    struct_ok = (
        bear_checks.get("Market structure", False)
        or ms in bear_states
        or _b(row, "trend_bear")
        or (pa.get("layers") or {}).get("market_structure", {}).get("bear_score", 0) >= 20
    )
    momentum_ok = (
        bear_checks.get("Trend strength", False)
        or bear_checks.get("RSI momentum", False)
        or _f(row, "momentum_score", 50) <= 58
    )
    trend_clear = ms in bear_states or ema_ok
    return ema_ok and struct_ok and momentum_ok and vol_ok and trend_clear


def run_deep_research(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    structure: dict,
    news: dict,
    bull_score: float,
    bear_score: float,
    bull_checks: dict[str, bool],
    bear_checks: dict[str, bool],
    strong_bull: bool,
    strong_bear: bool,
    news_bull_conflict: bool,
    news_bear_conflict: bool,
    market_memory: dict | None = None,
    live_price: float | None = None,
    smart_money: dict | None = None,
    forming_intel: dict | None = None,
) -> dict[str, Any]:
    ind_bull_ok, ind_bear_ok = _indicator_confirm_flags(row, bull_checks, bear_checks)

    professional = run_professional_analysis(
        df,
        row,
        candle,
        structure,
        news,
        indicator_bull_score=bull_score,
        indicator_bear_score=bear_score,
        indicator_bull_ok=ind_bull_ok,
        indicator_bear_ok=ind_bear_ok,
    )

    pa = professional
    bull_pa = pa["bull_score"]
    bear_pa = pa["bear_score"]
    blocks = list(pa.get("blocks", []))
    fake_risk = pa.get("fake_breakout_risk_pct", 0)

    try:
        from trade_learning import get_learning_penalty

        pattern = candle.get("pattern_display") or candle.get("primary_pattern", "")
        penalty = get_learning_penalty(structure.get("market_state", ""), pattern)
        if penalty > 0:
            bull_pa = max(0, bull_pa - penalty)
            bear_pa = max(0, bear_pa - penalty)
            blocks.append(f"Learning penalty −{penalty:.0f}% (past SL patterns)")
    except Exception:
        pass

    memory_notes: list[str] = []
    if market_memory and live_price:
        bull_pa, bear_pa, memory_notes = apply_memory_to_scores(
            bull_pa, bear_pa, market_memory, live_price, candle
        )

    structure_notes: list[str] = []
    bull_pa, bear_pa, structure_notes = apply_structure_confidence_boost(
        bull_pa, bear_pa, row, bull_checks, bear_checks, pa
    )

    fi = forming_intel or {}
    if fi.get("available"):
        bull_pa = min(96, bull_pa + float(fi.get("bull_score_boost", 0)))
        bear_pa = min(96, bear_pa + float(fi.get("bear_score_boost", 0)))
        for n in fi.get("notes", [])[:2]:
            structure_notes.append(n)

    price = float(live_price or _f(row, "close"))

    trap = evaluate_trap_filter(row, candle, structure, smart_money, pa, fi)

    def _classify(side: str, score: float) -> str:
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

    core_bull = _execution_core_bull(row, structure, bull_checks, pa)
    core_bear = _execution_core_bear(row, structure, bear_checks, pa)

    tech = pa.get("indicator_confirm_only", {})
    min_pillars = config.MIN_CONFLUENCE_PILLARS
    min_early = config.MIN_EARLY_CONFIRMATIONS
    edge = config.MIN_EDGE_MARGIN

    early_bull_keys, early_bull_labels = count_early_bull_confirmations(
        row, structure, candle, bull_checks, market_memory, smart_money, pa, price
    )
    early_bear_keys, early_bear_labels = count_early_bear_confirmations(
        row, structure, candle, bear_checks, market_memory, smart_money, pa, price
    )
    early_bull_ok = len(early_bull_keys) >= min_early
    early_bear_ok = len(early_bear_keys) >= min_early

    # 4+ early factors + decent PA edge → trade at 70% floor (do not wait for lagging HH/HL)
    early_floor = config.CONFIDENCE_TRADE
    early_min_raw = 50.0
    if early_bull_ok and bull_pa > bear_pa + edge and bull_pa >= early_min_raw:
        bull_pa = max(bull_pa, early_floor)
        structure_notes.append(f"Early entry floor {early_floor:.0f}% ({len(early_bull_keys)} confirms)")
    if early_bear_ok and bear_pa > bull_pa + edge and bear_pa >= early_min_raw:
        bear_pa = max(bear_pa, early_floor)
        structure_notes.append(f"Early entry floor {early_floor:.0f}% ({len(early_bear_keys)} confirms)")

    def _side_allowed(side: str) -> bool:
        """Structure/SR never hard-block — trap filter only."""
        if side == "bull":
            if trap.get("block_bull") and not early_bull_ok:
                return False
            if fake_risk >= config.MAX_FAKE_TRAP_PCT + 12 and not core_bull and not early_bull_ok:
                return False
            return True
        if trap.get("block_bear") and not early_bear_ok:
            return False
        if fake_risk >= config.MAX_FAKE_TRAP_PCT + 12 and not core_bear and not early_bear_ok:
            return False
        return True

    def _can_trade_bull() -> bool:
        if not _side_allowed("bull"):
            return False
        if news_bull_conflict and not strong_bull and not early_bull_ok:
            return False
        confirm_ok = (
            ind_bull_ok
            or tech.get("technical_confirm_bull")
            or core_bull
            or early_bull_ok
            or fi.get("momentum_expansion_bull")
        )
        score_ok = bull_pa >= config.CONFIDENCE_TRADE - 1 or (
            early_bull_ok and bull_pa >= config.EARLY_SIGNAL_MIN_SCORE
        )
        return (
            bull_pa > bear_pa + max(2, edge - 1)
            and score_ok
            and confirm_ok
        )

    def _can_trade_bear() -> bool:
        if not _side_allowed("bear"):
            return False
        if news_bear_conflict and not strong_bear and not early_bear_ok:
            return False
        confirm_ok = (
            ind_bear_ok
            or tech.get("technical_confirm_bear")
            or core_bear
            or early_bear_ok
            or fi.get("momentum_expansion_bear")
        )
        score_ok = bear_pa >= config.CONFIDENCE_TRADE - 1 or (
            early_bear_ok and bear_pa >= config.EARLY_SIGNAL_MIN_SCORE
        )
        return (
            bear_pa > bull_pa + max(2, edge - 1)
            and score_ok
            and confirm_ok
        )

    raw_action = "WAIT"
    confidence = max(bull_pa, bear_pa)
    confluence_count = 0

    can_bull = _can_trade_bull()
    can_bear = _can_trade_bear()

    if strong_bull and news_bull_conflict and bull_pa >= config.CONFIDENCE_TRADE - 4:
        can_bull = can_bull or (core_bull and pa["bull_pillars"] >= min_pillars)
    if strong_bear and news_bear_conflict and bear_pa >= config.CONFIDENCE_TRADE - 4:
        can_bear = can_bear or (core_bear and pa["bear_pillars"] >= min_pillars)

    if can_bull and (not can_bear or bull_pa >= bear_pa):
        raw_action = _classify("bull", bull_pa)
        confidence = bull_pa
        confluence_count = max(pa["bull_pillars"], len(early_bull_keys))
        if early_bull_ok:
            blocks.append(f"Early entry — {len(early_bull_keys)} confirmations (structure not required)")
        elif core_bull and not candle.get("confirms_buy"):
            blocks.append("Trend capture — candle confirm optional")
    elif can_bear:
        raw_action = _classify("bear", bear_pa)
        confidence = bear_pa
        confluence_count = max(pa["bear_pillars"], len(early_bear_keys))
        if early_bear_ok:
            blocks.append(f"Early entry — {len(early_bear_keys)} confirmations (structure not required)")
        elif core_bear and not candle.get("confirms_sell"):
            blocks.append("Trend capture — candle confirm optional")
    elif bull_pa >= config.CONFIDENCE_WATCHLIST and bull_pa > bear_pa:
        raw_action = "WATCHLIST BUY"
        confidence = bull_pa
        confluence_count = pa["bull_pillars"]
    elif bear_pa >= config.CONFIDENCE_WATCHLIST and bear_pa > bull_pa:
        raw_action = "WATCHLIST SELL"
        confidence = bear_pa
        confluence_count = pa["bear_pillars"]
    else:
        if pa["bull_pillars"] < min_pillars and pa["bear_pillars"] < min_pillars:
            blocks.append("Building alignment — early path available with 4+ confirms")

    raw_action, confidence, class_meta = enforce_score_action(
        bull_pa,
        bear_pa,
        raw_action,
        trap_block_bull=trap.get("block_bull", False),
        trap_block_bear=trap.get("block_bear", False),
        early_bull_ok=early_bull_ok,
        early_bear_ok=early_bear_ok,
        momentum_expansion_bull=bool(fi.get("momentum_expansion_bull")),
        momentum_expansion_bear=bool(fi.get("momentum_expansion_bear")),
    )
    if class_meta.get("forced"):
        blocks.append(class_meta.get("reason", "Score-based classification"))
    if class_meta.get("is_early"):
        blocks.append(f"⚡ {class_meta.get('risk_tag', 'medium risk early entry')}")

    why: list[str] = []
    if raw_action not in ("WAIT",) and not raw_action.startswith("WATCHLIST"):
        why.append(pa["technical_analysis_summary"])
        why.append(f"PA score {confidence:.0f}% · {confluence_count}/6 pillars")
        if early_bull_ok or early_bear_ok:
            why.append(
                f"Early BTC entry — {len(early_bull_keys if 'BUY' in raw_action else early_bear_keys)} factor confirm"
            )
            for lbl in (early_bull_labels if "BUY" in raw_action else early_bear_labels)[:3]:
                why.append(lbl)
        if structure_notes:
            why.extend(structure_notes[:1])
        if core_bull or core_bear:
            why.append("Trend-aligned execution")
        if candle.get("pattern_display"):
            why.append(candle["pattern_display"])
    elif raw_action.startswith("WATCHLIST"):
        why.append("Watchlist — setup building; full entry at 70%+ with alignment")
    else:
        why.append(pa["technical_analysis_summary"])
        if blocks:
            why.append(blocks[0])

    layers = pa.get("layers", {})
    ms = layers.get("market_structure", {})

    return {
        "raw_action": raw_action,
        "confidence_pct": round(confidence, 1),
        "bull_score": round(bull_pa, 1),
        "bear_score": round(bear_pa, 1),
        "legacy_indicator_bull": bull_score,
        "legacy_indicator_bear": bear_score,
        "bull_confluence": pa["bull_pillars"],
        "bear_confluence": pa["bear_pillars"],
        "confluence_count": confluence_count,
        "confluence_max": 6,
        "execution_core_bull": core_bull,
        "execution_core_bear": core_bear,
        "bullish_factors": pa["bullish_factors"],
        "bearish_factors": pa["bearish_factors"],
        "blocks": blocks,
        "why_signal": why,
        "scan_notes": [
            f"Structure: {ms.get('bias', 'neutral')} · execution-first",
            f"Bull {pa['bullish_probability_pct']:.0f}% / Bear {pa['bearish_probability_pct']:.0f}%",
            f"Core aligned: bull={core_bull} bear={core_bear}",
        ]
        + memory_notes[:2]
        + structure_notes[:1],
        "market_memory": market_memory or {},
        "memory_notes": memory_notes,
        "structure_boost_notes": structure_notes,
        "early_bull_confirmations": early_bull_keys,
        "early_bear_confirmations": early_bear_keys,
        "early_bull_labels": early_bull_labels,
        "early_bear_labels": early_bear_labels,
        "structure_research": {
            "structure_label": structure.get("market_state", "").replace("_", " "),
            "structure_reasoning": ms.get("notes", []),
            "is_choppy": structure.get("market_state") == "range_chop",
            "late_entry_risk": structure.get("late_entry_risk", False),
        },
        "indicator_research": {
            "confirm_bull": ind_bull_ok or tech.get("technical_confirm_bull", False),
            "confirm_bear": ind_bear_ok or tech.get("technical_confirm_bear", False),
            "legacy_bull": bull_score,
            "legacy_bear": bear_score,
            "momentum_score": pa.get("momentum_score", 0),
        },
        "layer_scores": pa.get("layer_scores", {}),
        "fake_trap_probability": pa["fake_breakout_risk_pct"],
        "reversal_probability": pa["reversal_risk_pct"],
        "market_risk": pa["market_risk_pct"],
        "bullish_probability_pct": pa["bullish_probability_pct"],
        "bearish_probability_pct": pa["bearish_probability_pct"],
        "fake_breakout_risk_pct": pa["fake_breakout_risk_pct"],
        "reversal_risk_pct": pa["reversal_risk_pct"],
        "technical_analysis_summary": pa["technical_analysis_summary"],
        "pattern_display": candle.get("pattern_display", ""),
        "pattern_confidence": candle.get("pattern_confidence", 0),
        "primary_pattern": candle.get("primary_pattern", ""),
        "price_action_layers": layers,
        "chart_reading": professional.get("chart_reading", []),
        "research_quality": (
            "high"
            if confluence_count >= 5 and confidence >= config.CONFIDENCE_STRONG
            else "good"
            if confluence_count >= min_pillars and confidence >= config.CONFIDENCE_TRADE
            else "low"
        ),
        "decision_model": "early_execution_live",
        "momentum_score": pa.get("momentum_score", 0),
        "trap_filter": trap,
        "forming_intel": fi,
        "classification_meta": class_meta,
        "live_candle_analysis": fi.get("available", False),
    }
