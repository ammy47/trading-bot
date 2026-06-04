"""
Professional quality gate — edge required before signal; watchlist promotion.
"""

from __future__ import annotations

from typing import Any

import config


def _is_trade(action: str) -> bool:
    return "BUY" in (action or "") or "SELL" in (action or "")


def apply_quality_gate(
    action: str,
    confidence: float,
    bull: float,
    bear: float,
    research: dict,
    market_intel: dict,
    trap: dict,
    session: dict,
    watchlist_state: dict | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """
    Fewer but higher-quality signals. Promote watchlist when edge builds.
    """
    meta: dict[str, Any] = {"passed": True, "notes": []}
    wl = watchlist_state or {}
    min_edge = config.QUALITY_MIN_EDGE_FACTORS
    min_quality = config.QUALITY_MIN_SCORE

    side = "bull" if bull >= bear else "bear"
    edge_count = market_intel.get("bull_edge_count", 0) if side == "bull" else market_intel.get("bear_edge_count", 0)
    quality = market_intel.get("quality_score", 0)
    early_n = max(
        len(research.get("early_bull_confirmations") or []),
        len(research.get("early_bear_confirmations") or []),
    )

    prev_wl = wl.get("side")
    prev_wl_time = wl.get("candle_time")

    # Watchlist → active promotion
    if action == "WAIT" and prev_wl and confidence >= config.CONFIDENCE_TRADE - 2:
        win = bull if prev_wl == "bull" else bear
        if win >= config.CONFIDENCE_TRADE and edge_count >= min_edge - 1:
            action = f"{'BUY' if prev_wl == 'bull' else 'SELL'}"
            confidence = win
            meta["notes"].append("Watchlist promoted → active (edge confirmed)")
            meta["promoted"] = True

    if action.startswith("WATCHLIST"):
        meta["watchlist_side"] = "bull" if "BUY" in action else "bear"
        if confidence >= config.CONFIDENCE_TRADE and edge_count >= min_edge:
            base = "BUY" if "BUY" in action else "SELL"
            action = base
            meta["notes"].append("Watchlist upgraded — quality edge present")
            meta["promoted"] = True

    if not _is_trade(action):
        meta["passed"] = True
        return action, confidence, meta

    trap_block = (
        trap.get("block_bull") and "BUY" in action
    ) or (trap.get("block_bear") and "SELL" in action)

    strong = confidence >= config.CONFIDENCE_STRONG
    if trap_block and not strong and early_n < config.MIN_EARLY_CONFIRMATIONS:
        action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
        confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
        meta["passed"] = False
        meta["notes"].append("Trap filter — downgraded to watchlist")
        return action, confidence, meta

    need_edge = min_edge if not strong else max(2, min_edge - 1)
    need_quality = min_quality if not strong else min_quality - 8

    if edge_count < need_edge and early_n < config.MIN_EARLY_CONFIRMATIONS:
        if confidence >= config.CONFIDENCE_WATCHLIST:
            action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
            confidence = min(confidence, config.CONFIDENCE_TRADE - 1)
            meta["notes"].append(f"Need {need_edge} edge factors — watchlist")
            meta["passed"] = False
            return action, confidence, meta
        action = "WAIT"
        confidence = min(max(bull, bear), config.CONFIDENCE_WAIT_MAX)
        meta["passed"] = False
        return action, confidence, meta

    if quality < need_quality and not strong:
        if confidence >= config.CONFIDENCE_TRADE:
            action = "WATCHLIST BUY" if "BUY" in action else "WATCHLIST SELL"
            meta["notes"].append(f"Quality {quality:.0f} — watchlist until edge confirms")
        meta["passed"] = False
        return action, min(confidence, config.CONFIDENCE_TRADE - 1), meta

    if session.get("is_asia_range") and confidence < config.CONFIDENCE_STRONG and early_n < 4:
        meta["notes"].append("Asia range — require stronger confluence")

    meta["passed"] = True
    meta["notes"].append(f"Pro edge OK — quality {quality:.0f}, factors {edge_count}")
    return action, confidence, meta


def update_watchlist_state(action: str, candle_time: str) -> dict:
    if action.startswith("WATCHLIST"):
        return {"side": "bull" if "BUY" in action else "bear", "candle_time": candle_time}
    if _is_trade(action):
        return {}
    return {}
