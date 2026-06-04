"""
Balanced Pro Mode — regime boosts + score-based classification (never WAIT >70%).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config
from multi_timeframe import build_mtf_conflict_banner
from signal_classifier import enforce_score_action


def _is_trade(action: str) -> bool:
    return "BUY" in action or "SELL" in action


def _early_count(research: dict) -> int:
    return max(
        len(research.get("early_bull_confirmations") or []),
        len(research.get("early_bear_confirmations") or []),
    )


def _strong_allowed(
    side: str,
    research: dict,
    mtf: dict,
    market_type: dict,
    row: pd.Series,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    pillars = research.get("confluence_count", 0)
    fake = research.get("fake_breakout_risk_pct", 0) or research.get("fake_trap_probability", 0)
    vol = float(row.get("volume_ratio", 1) or 1)
    is_trending = market_type.get("is_trending", False)
    min_pillars = max(2, config.STRONG_MIN_MTF_ALIGN - (1 if is_trending else 0))

    if pillars < min_pillars:
        reasons.append(f"Need {min_pillars}+ pillars")
    if fake > config.STRONG_MAX_FAKE_TRAP:
        reasons.append(f"Fake trap {fake:.0f}%")
    if vol < config.VOLUME_MIN_EXECUTION:
        reasons.append("Volume weak")
    if market_type.get("market_type_id") == "volatile_news":
        reasons.append("Volatile news")

    early = len(
        research.get("early_bull_confirmations") or research.get("early_bear_confirmations") or []
    )
    ind = research.get("indicator_research") or {}
    ind_ok = ind.get("confirm_bull") if side == "bull" else ind.get("confirm_bear")
    aligned = sum(
        [
            pillars >= min_pillars,
            fake <= config.STRONG_MAX_FAKE_TRAP,
            vol >= config.VOLUME_MIN_EXECUTION,
            early >= config.MIN_EARLY_CONFIRMATIONS or ind_ok,
            mtf.get("align_bull") if side == "bull" else mtf.get("align_bear"),
            market_type.get("market_type_id") != "choppy",
        ]
    )
    if aligned < 4:
        reasons.append(f"Alignment {aligned}/6")

    return len(reasons) == 0, reasons


def apply_balanced_pro(
    research: dict[str, Any],
    row: pd.Series,
    structure: dict,
    news: dict,
    mtf: dict,
    market_type: dict,
) -> dict[str, Any]:
    if not config.BALANCED_PRO_MODE:
        research["balanced_pro"] = {"enabled": False}
        return research

    bull = float(research.get("bull_score", 0))
    bear = float(research.get("bear_score", 0))
    notes: list[str] = list(research.get("scan_notes", []))
    action = research.get("raw_action", "WAIT")
    type_id = market_type.get("market_type_id", "range")
    is_trending = market_type.get("is_trending", False)
    is_choppy = market_type.get("is_choppy", False) or type_id == "choppy"
    fi = research.get("forming_intel") or {}
    trap = research.get("trap_filter") or {}
    early_bull_ok = len(research.get("early_bull_confirmations") or []) >= config.MIN_EARLY_CONFIRMATIONS
    early_bear_ok = len(research.get("early_bear_confirmations") or []) >= config.MIN_EARLY_CONFIRMATIONS

    conflict_penalty = config.MTF_CONFLICT_PENALTY_TRENDING if is_trending else config.MTF_CONFLICT_PENALTY

    if mtf.get("align_bull") and not mtf.get("conflict_bull"):
        bull += config.MTF_BULL_BOOST
    if mtf.get("align_bear") and not mtf.get("conflict_bear"):
        bear += config.MTF_BEAR_BOOST

    if is_trending:
        if type_id == "trending_bull":
            bull += config.TRENDING_ENTRY_BOOST
            if "BUY" in action:
                bull += config.TRENDING_ALIGNED_BOOST
        elif type_id == "trending_bear":
            bear += config.TRENDING_ENTRY_BOOST
            if "SELL" in action:
                bear += config.TRENDING_ALIGNED_BOOST

    if mtf.get("conflict_bull"):
        bull -= conflict_penalty * (0.6 if early_bull_ok else 1.0)
    if mtf.get("conflict_bear"):
        bear -= conflict_penalty * (0.6 if early_bear_ok else 1.0)

    if is_choppy:
        bull -= config.CHOPPY_WAIT_BIAS
        bear -= config.CHOPPY_WAIT_BIAS
        notes.append(f"Choppy trim −{config.CHOPPY_WAIT_BIAS:.0f}%")

    bull = max(0, min(96, bull))
    bear = max(0, min(96, bear))

    if "STRONG BUY" in action:
        ok, reasons = _strong_allowed("bull", research, mtf, market_type, row)
        if not ok:
            action = "BUY" if bull >= config.CONFIDENCE_TRADE else action
            notes.append(f"STRONG→BUY: {reasons[0]}")
    elif "STRONG SELL" in action:
        ok, reasons = _strong_allowed("bear", research, mtf, market_type, row)
        if not ok:
            action = "SELL" if bear >= config.CONFIDENCE_TRADE else action
            notes.append(f"STRONG→SELL: {reasons[0]}")

    action, confidence, class_meta = enforce_score_action(
        bull,
        bear,
        action,
        trap_block_bull=trap.get("block_bull", False) and not early_bull_ok,
        trap_block_bear=trap.get("block_bear", False) and not early_bear_ok,
        early_bull_ok=early_bull_ok,
        early_bear_ok=early_bear_ok,
        momentum_expansion_bull=bool(fi.get("momentum_expansion_bull")),
        momentum_expansion_bear=bool(fi.get("momentum_expansion_bear")),
    )
    if class_meta.get("forced"):
        notes.append(class_meta.get("reason", ""))

    conflict_banner = build_mtf_conflict_banner(action, mtf)

    research.update(
        {
            "raw_action": action,
            "confidence_pct": round(confidence, 1),
            "bull_score": round(bull, 1),
            "bear_score": round(bear, 1),
            "scan_notes": notes[:6],
            "multi_timeframe": mtf,
            "market_type": market_type,
            "balanced_pro": {
                "enabled": True,
                "wait_cap": config.CONFIDENCE_WAIT_MAX,
                "mtf_summary": mtf.get("summary", ""),
                "market_type": market_type.get("market_type", ""),
                "strategy_hint": market_type.get("strategy_hint", ""),
                "regime": type_id,
                "mtf_conflict": conflict_banner,
                "classification_meta": class_meta,
            },
            "decision_model": "balanced_pro_live",
        }
    )
    return research
