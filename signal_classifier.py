"""
Score-based signal classification — never WAIT above 70%.

70–84  → BUY / SELL (or EARLY BUY / EARLY SELL)
85+    → STRONG BUY / STRONG SELL
60–69  → WATCHLIST
<60    → WAIT
"""

from __future__ import annotations

from typing import Any

import config


def _side_from_action(action: str) -> str | None:
    if "BUY" in action:
        return "bull"
    if "SELL" in action:
        return "bear"
    return None


def classify_from_score(
    side: str,
    score: float,
    *,
    is_early: bool = False,
) -> str:
    if side == "bull":
        if score >= config.CONFIDENCE_STRONG:
            return "STRONG BUY"
        if score >= config.CONFIDENCE_TRADE:
            return "EARLY BUY" if is_early else "BUY"
        if score >= config.CONFIDENCE_WATCHLIST:
            return "WATCHLIST BUY"
        return "WAIT"
    if score >= config.CONFIDENCE_STRONG:
        return "STRONG SELL"
    if score >= config.CONFIDENCE_TRADE:
        return "EARLY SELL" if is_early else "SELL"
    if score >= config.CONFIDENCE_WATCHLIST:
        return "WATCHLIST SELL"
    return "WAIT"


def enforce_score_action(
    bull: float,
    bear: float,
    action: str,
    *,
    trap_block_bull: bool = False,
    trap_block_bear: bool = False,
    early_bull_ok: bool = False,
    early_bear_ok: bool = False,
    momentum_expansion_bull: bool = False,
    momentum_expansion_bear: bool = False,
    edge: float | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """
    Final action from scores. Winning side >= 70% can never remain WAIT.
    """
    edge = edge if edge is not None else max(2, config.MIN_EDGE_MARGIN - 1)
    meta: dict[str, Any] = {"forced": False, "reason": "", "is_early": False, "risk_tag": ""}

    if bull > bear + edge:
        win_side, win_score = "bull", bull
    elif bear > bull + edge:
        win_side, win_score = "bear", bear
    elif bull >= bear and bull >= config.CONFIDENCE_TRADE:
        win_side, win_score = "bull", bull
    elif bear > bull and bear >= config.CONFIDENCE_TRADE:
        win_side, win_score = "bear", bear
    else:
        mx = max(bull, bear)
        if mx >= config.CONFIDENCE_WATCHLIST:
            side = "bull" if bull >= bear else "bear"
            sc = bull if side == "bull" else bear
            act = classify_from_score(side, sc)
            meta["forced"] = act != action
            return act, sc, meta
        return "WAIT", min(mx, config.CONFIDENCE_WATCHLIST - 0.1), meta

    blocked = (win_side == "bull" and trap_block_bull) or (win_side == "bear" and trap_block_bear)
    is_early = False
    if win_side == "bull":
        is_early = (
            momentum_expansion_bull
            or (early_bull_ok and win_score < config.CONFIDENCE_STRONG)
        ) and win_score >= config.EARLY_SIGNAL_MIN_SCORE
    else:
        is_early = (
            momentum_expansion_bear
            or (early_bear_ok and win_score < config.CONFIDENCE_STRONG)
        ) and win_score >= config.EARLY_SIGNAL_MIN_SCORE

    if blocked and win_score < config.CONFIDENCE_STRONG:
        meta["reason"] = "Trap filter — high fake-breakout / liquidity risk"
        if win_score >= config.CONFIDENCE_WATCHLIST:
            act = classify_from_score(win_side, win_score)
            if "WATCHLIST" not in act:
                act = f"WATCHLIST {'BUY' if win_side == 'bull' else 'SELL'}"
            return act, win_score, meta
        return "WAIT", min(win_score, config.CONFIDENCE_WATCHLIST - 0.1), meta

    act = classify_from_score(win_side, win_score, is_early=is_early)
    meta["is_early"] = is_early and act.startswith("EARLY")
    if meta["is_early"]:
        meta["risk_tag"] = "medium risk · live momentum entry"
    if win_score >= config.CONFIDENCE_TRADE and act == "WAIT":
        act = classify_from_score(win_side, win_score, is_early=is_early)
        meta["forced"] = True
        meta["reason"] = "Score ≥70 — forced trade classification"
    elif action == "WAIT" and act != "WAIT":
        meta["forced"] = True
        meta["reason"] = f"Score {win_score:.0f}% — no high-confidence WAIT"

    return act, win_score, meta
