"""
Signal quality filter — continuation confirmed? or temporary pullback only?

Integrates pullback confirmation + range intelligence before active BUY/SELL.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config


def _is_trade(action: str) -> bool:
    a = action or ""
    return ("BUY" in a or "SELL" in a) and "WATCHLIST" not in a


def apply_signal_quality_filter(
    action: str,
    confidence: float,
    bull: float,
    bear: float,
    row: pd.Series,
    candle: dict,
    structure: dict,
    research: dict,
    pullback: dict,
    range_intel: dict,
    market_type: dict,
) -> tuple[str, float, dict[str, Any]]:
    """
    Gate premature continuation entries. Quality over quantity.
    """
    meta: dict[str, Any] = {
        "passed": True,
        "notes": [],
        "continuation_score": 0,
        "tier": "medium",
    }

    if not _is_trade(action):
        meta["tier"] = "none"
        return action, confidence, meta

    side = "bull" if "BUY" in action else "bear"
    pb = pullback if pullback.get("side") == side else {}
    ri = range_intel or {}

    meta["continuation_score"] = pb.get("confirmation_score", 0)
    meta["continuation_confirmed"] = pb.get("confirmed", False)
    meta["is_pullback"] = pb.get("is_pullback_setup", False)

    # Range trap blocks
    if "BUY" in action and ri.get("block_bull"):
        if ri.get("prefer_support_buy"):
            meta["notes"].append("Range — prefer support buy only")
        else:
            action = "WATCHLIST BUY" if confidence >= config.CONFIDENCE_WATCHLIST else "WAIT"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 2)
            meta["passed"] = False
            meta["notes"].append("Range trap — block breakout BUY")
            meta["tier"] = "low"
            return action, confidence, meta

    if "SELL" in action and ri.get("block_bear"):
        if ri.get("prefer_resistance_sell"):
            meta["notes"].append("Range — prefer resistance sell only")
        else:
            action = "WATCHLIST SELL" if confidence >= config.CONFIDENCE_WATCHLIST else "WAIT"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 2)
            meta["passed"] = False
            meta["notes"].append("Range trap — block breakdown SELL")
            meta["tier"] = "low"
            return action, confidence, meta

    # Pullback or trend continuation confirmation required
    state = (structure.get("market_state") or "").lower()
    is_trend_cont = state.startswith("trend_continuation") or state.startswith("strong_")
    needs_confirm = pb.get("is_pullback_setup") or is_trend_cont

    if needs_confirm and not pb.get("confirmed"):
        label = "Pullback" if pb.get("is_pullback_setup") else "Trend continuation"
        meta["notes"].append(pb.get("summary", f"{label} unconfirmed"))
        if confidence >= config.CONFIDENCE_WATCHLIST:
            action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
        else:
            action = "WAIT"
            confidence = min(max(bull, bear), config.CONFIDENCE_WAIT_MAX)
        meta["passed"] = False
        meta["tier"] = "low"
        return action, confidence, meta

    # Continuation question: confirmed vs temporary pullback
    if pb.get("fake_pullback_risk"):
        meta["notes"].append("Possible fake pullback — watchlist only")
        action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
        confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
        meta["passed"] = False
        meta["tier"] = "low"
        return action, confidence, meta

    # Entry quality tier for invalidation patience
    early_n = max(
        len(research.get("early_bull_confirmations") or []),
        len(research.get("early_bear_confirmations") or []),
    )
    qg = research.get("quality_gate") or {}
    if confidence >= config.CONFIDENCE_STRONG and pb.get("confirmed") and qg.get("passed"):
        meta["tier"] = "high"
    elif confidence >= config.CONFIDENCE_TRADE and pb.get("confirmed"):
        meta["tier"] = "high" if early_n >= 4 else "medium"
    elif confidence >= config.CONFIDENCE_TRADE:
        meta["tier"] = "medium"
    else:
        meta["tier"] = "low"

    meta["notes"].append(
        f"Quality tier {meta['tier']} · continuation {meta['continuation_score']} confirms"
    )
    meta["passed"] = True
    return action, confidence, meta
