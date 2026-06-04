"""
Continuous learning engine — safe post-mortems, winning patterns, proposals only.

Rules:
- No automatic weight modification
- Proposals require 50+ completed trades and 7-day observation
- Maximum suggested adjustment ±5%
- Balanced Pro remains base model
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import config

_LEARNING_FILE = os.getenv("TRADE_LEARNING_FILE", "data/trade_learning.json")
_MIN_TRADES = int(getattr(config, "LEARNING_MIN_TRADES", 50))
_MIN_DAYS = int(getattr(config, "LEARNING_MIN_DAYS", 7))
_MAX_PROPOSAL_PCT = float(getattr(config, "LEARNING_MAX_ADJUST_PCT", 5.0))
_PENALTY_PER_COUNT = 2.0
_MAX_TOTAL_PENALTY = 12.0

_CAUSE_LABELS = {
    "entry_too_early": "Entry too early — pullback not confirmed",
    "entry_too_late": "Entry too late — trend exhaustion",
    "weak_volume": "Weak volume at entry",
    "fake_breakout": "Fake breakout / liquidity trap",
    "liquidity_trap": "Liquidity sweep / stop hunt",
    "whale_fakeout": "Whale fakeout / absorption",
    "trend_conflict": "Trend / MTF conflict",
    "news_conflict": "News conflict",
    "session_issue": "Wrong session (Asia chop / low liquidity)",
    "low_volatility": "Low ATR / tight range TP miss",
    "choppy_range": "Choppy range market",
    "pullback_unconfirmed": "Pullback retest without confirmation",
    "rejection_failed": "Rejection setup failed",
    "structure_misread": "Structure misread",
    "general_stop_loss": "Stop hit — review confluence",
    "confidence_lost": "Invalidated — confidence lost",
    "structure_changed": "Invalidated — structure changed",
    "chop": "Invalidated — chop detected",
}

_WIN_FACTOR_LABELS = {
    "strong_volume": "Strong volume expansion",
    "liquidity_sweep": "Liquidity sweep success",
    "oi_build": "Open interest building",
    "momentum": "Momentum expansion",
    "funding_edge": "Funding / positioning edge",
    "session_edge": "High-vol session (London/NY)",
    "trend_regime": "Trending regime aligned",
    "whale_confirm": "Whale / institutional confirm",
    "pullback_confirmed": "Pullback confirmation present",
    "mtf_aligned": "Multi-timeframe aligned",
}


def _ensure_dir() -> None:
    folder = os.path.dirname(_LEARNING_FILE)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _load() -> dict:
    _ensure_dir()
    if not os.path.exists(_LEARNING_FILE):
        return _empty_store()
    try:
        with open(_LEARNING_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else _empty_store()
    except (json.JSONDecodeError, OSError):
        return _empty_store()


def _empty_store() -> dict:
    return {
        "mistakes": [],
        "lessons": [],
        "post_mortems": [],
        "win_patterns": [],
        "proposals": [],
        "total_sl": 0,
        "total_invalidated": 0,
        "total_wins": 0,
        "observation_started": None,
    }


def _save(data: dict) -> None:
    _ensure_dir()
    with open(_LEARNING_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _record_context(record: dict, active: dict | None) -> dict:
    active = active or {}
    research = active.get("research") or record.get("research") or {}
    return {
        "action": record.get("action"),
        "market_state": record.get("market_state") or active.get("market_state", ""),
        "pattern": record.get("candle_pattern") or active.get("candle_pattern", ""),
        "confidence": record.get("confidence") or active.get("entry_confidence"),
        "volume_ratio": record.get("volume_ratio") or research.get("confidence_realism", {}).get("volume_ratio"),
        "entry_tier": active.get("entry_quality_tier") or research.get("signal_quality", {}).get("tier"),
        "continuation_confirmed": active.get("continuation_confirmed")
        or research.get("pullback_confirmation", {}).get("confirmed"),
        "points": record.get("points"),
        "exit_reason": record.get("exit_reason"),
        "at": record.get("timestamp") or datetime.now(timezone.utc).isoformat(),
    }


def analyze_failure_causes(record: dict, active: dict | None = None, reason: str = "") -> list[str]:
    """Deep post-mortem for SL / INVALIDATED."""
    causes: list[str] = []
    active = active or {}
    ctx = _record_context(record, active)
    research = active.get("research") or {}
    market = (ctx["market_state"] or "").lower()
    vol = float(ctx.get("volume_ratio") or record.get("volume_ratio") or 1)
    exit_r = reason or record.get("exit_reason") or active.get("close_reason") or ""

    pb = research.get("pullback_confirmation") or {}
    if pb.get("is_pullback_setup") and not pb.get("confirmed"):
        causes.append("pullback_unconfirmed")
    if pb.get("fake_pullback_risk"):
        causes.append("entry_too_early")

    if vol < 0.8:
        causes.append("weak_volume")
    if vol < 0.5:
        causes.append("entry_too_early")

    if record.get("fake_breakout") or active.get("fake_breakout"):
        causes.append("fake_breakout")
    trap = str(record.get("fake_trap_type") or active.get("fake_trap_type") or "")
    if trap:
        causes.append("liquidity_trap")

    sm = research.get("smart_money") or {}
    if sm.get("market_maker_trap") == "Detected":
        causes.append("whale_fakeout")

    if "range" in market or "chop" in market:
        causes.append("choppy_range")

    nd = research.get("news_deep") or {}
    if nd.get("macro_bias") == "risk_off" and "BUY" in str(ctx.get("action", "")):
        causes.append("news_conflict")

    sess = research.get("session") or {}
    if sess.get("is_asia_range") and vol < 1.0:
        causes.append("session_issue")

    atr_pct = research.get("atr_pct") or record.get("atr_pct")
    if atr_pct and float(atr_pct) < 0.6:
        causes.append("low_volatility")

    mtf = research.get("multi_timeframe") or {}
    if mtf.get("conflict_bull") or mtf.get("conflict_bear"):
        causes.append("trend_conflict")

    if exit_r in ("confidence_lost", "invalidated"):
        causes.append("confidence_lost")
    if exit_r == "structure_changed":
        causes.append("structure_misread")
    if exit_r == "chop":
        causes.append("chop")
    if exit_r == "sl_hit" and not causes:
        causes.append("general_stop_loss")

    return list(dict.fromkeys(causes))[:8]


def analyze_winning_factors(record: dict, active: dict | None = None) -> list[str]:
    """What aligned on TP1/TP2 winners."""
    factors: list[str] = []
    active = active or {}
    research = active.get("research") or {}
    vol = float(record.get("volume_ratio") or research.get("confidence_realism", {}).get("volume_ratio") or 1)

    if vol >= 1.25:
        factors.append("strong_volume")
    if research.get("pullback_confirmation", {}).get("confirmed"):
        factors.append("pullback_confirmed")
    if research.get("multi_timeframe", {}).get("align_bull") or research.get("multi_timeframe", {}).get("align_bear"):
        factors.append("mtf_aligned")
    if research.get("market_type", {}).get("is_trending"):
        factors.append("trend_regime")
    sm = research.get("smart_money") or {}
    if sm.get("institutional_bias") in ("Bullish", "Bearish"):
        factors.append("whale_confirm")
    if float(sm.get("liquidity_sweep_risk_pct", 50) or 50) < 35:
        factors.append("liquidity_sweep")
    fi = research.get("forming_intel") or {}
    if fi.get("momentum_expansion_bull") or fi.get("momentum_expansion_bear"):
        factors.append("momentum")
    der = research.get("market_intel", {}).get("derivatives") or {}
    if der.get("oi_change_pct") and float(der["oi_change_pct"]) > 0:
        factors.append("oi_build")
    if der.get("funding_rate_pct") is not None:
        factors.append("funding_edge")
    sess = research.get("session") or {}
    if sess.get("is_high_vol_window"):
        factors.append("session_edge")

    return list(dict.fromkeys(factors))[:8]


def record_failure_postmortem(record: dict, active: dict | None = None, reason: str = "") -> dict:
    data = _load()
    causes = analyze_failure_causes(record, active, reason)
    ctx = _record_context(record, active)

    pm = {
        "at": datetime.now(timezone.utc).isoformat(),
        "outcome": "loss" if reason == "sl_hit" or record.get("outcome") == "loss" else "invalidated",
        "exit_reason": reason or record.get("exit_reason"),
        "causes": causes,
        "cause_labels": [_CAUSE_LABELS.get(c, c) for c in causes],
        "summary": "; ".join(_CAUSE_LABELS.get(c, c) for c in causes[:3]),
        "context": ctx,
    }
    pms = data.get("post_mortems") or []
    pms.append(pm)
    data["post_mortems"] = pms[-300:]

    mistakes: dict[str, dict] = {m["tag"]: m for m in data.get("mistakes", [])}
    for tag in causes:
        if tag not in mistakes:
            mistakes[tag] = {"tag": tag, "count": 0, "penalty": 0, "last_seen": None, "examples": []}
        mistakes[tag]["count"] = int(mistakes[tag].get("count", 0)) + 1
        mistakes[tag]["penalty"] = min(10, round(mistakes[tag]["count"] * _PENALTY_PER_COUNT, 1))
        mistakes[tag]["last_seen"] = pm["at"]
        ex = mistakes[tag].get("examples") or []
        ex.append(ctx)
        mistakes[tag]["examples"] = ex[-5:]

    if reason == "sl_hit" or record.get("exit_reason") == "sl_hit":
        data["total_sl"] = int(data.get("total_sl", 0)) + 1
    else:
        data["total_invalidated"] = int(data.get("total_invalidated", 0)) + 1

    if not data.get("observation_started"):
        data["observation_started"] = pm["at"]

    data["mistakes"] = sorted(mistakes.values(), key=lambda x: -x.get("count", 0))[:50]
    _save(data)
    return pm


def record_winning_pattern(record: dict, active: dict | None = None) -> dict:
    data = _load()
    factors = analyze_winning_factors(record, active)
    ctx = _record_context(record, active)

    wp = {
        "at": datetime.now(timezone.utc).isoformat(),
        "factors": factors,
        "factor_labels": [_WIN_FACTOR_LABELS.get(f, f) for f in factors],
        "summary": "; ".join(_WIN_FACTOR_LABELS.get(f, f) for f in factors[:4]),
        "context": ctx,
        "tp2": bool(record.get("tp2_hit")),
    }
    wins = data.get("win_patterns") or []
    wins.append(wp)
    data["win_patterns"] = wins[-300:]
    data["total_wins"] = int(data.get("total_wins", 0)) + 1

    win_counts: dict[str, dict] = {w["tag"]: w for w in data.get("win_factor_counts", [])}
    for f in factors:
        if f not in win_counts:
            win_counts[f] = {"tag": f, "count": 0, "examples": []}
        win_counts[f]["count"] = int(win_counts[f].get("count", 0)) + 1
        win_counts[f]["examples"] = (win_counts[f].get("examples") or [])[-3:] + [ctx]
    data["win_factor_counts"] = sorted(win_counts.values(), key=lambda x: -x.get("count", 0))[:30]

    if not data.get("observation_started"):
        data["observation_started"] = wp["at"]
    _save(data)
    return wp


def record_sl_lesson(record: dict, active: dict | None = None) -> dict[str, Any]:
    """Back-compat wrapper — full post-mortem."""
    return record_failure_postmortem(record, active, "sl_hit")


def _observation_ready(data: dict, completed_trades: int) -> bool:
    if completed_trades < _MIN_TRADES:
        return False
    start = _parse_ts(data.get("observation_started") or "")
    if not start:
        return False
    return datetime.now(timezone.utc) - start >= timedelta(days=_MIN_DAYS)


def generate_learning_proposals(completed_trades: int = 0) -> list[dict]:
    """Proposals only — user approval required. No auto-apply."""
    data = _load()
    if not _observation_ready(data, completed_trades):
        return []

    proposals: list[dict] = []
    mistakes = sorted(data.get("mistakes", []), key=lambda x: -x.get("count", 0))
    wins = data.get("win_factor_counts") or []

    for m in mistakes[:5]:
        cnt = int(m.get("count", 0))
        if cnt < 3:
            continue
        pct = min(_MAX_PROPOSAL_PCT, round(cnt * 0.4, 1))
        proposals.append(
            {
                "id": f"penalty_{m['tag']}",
                "type": "confidence_penalty",
                "tag": m["tag"],
                "title": f"Increase caution on {_CAUSE_LABELS.get(m['tag'], m['tag'])}",
                "suggestion": f"Apply up to +{pct}% stricter filter when pattern detected",
                "max_adjustment_pct": pct,
                "evidence_count": cnt,
                "status": "pending_approval",
                "auto_apply": False,
            }
        )

    for w in wins[:3]:
        cnt = int(w.get("count", 0))
        if cnt < 3:
            continue
        pct = min(_MAX_PROPOSAL_PCT, round(cnt * 0.3, 1))
        proposals.append(
            {
                "id": f"boost_{w['tag']}",
                "type": "confidence_boost",
                "tag": w["tag"],
                "title": f"Favor setups with {_WIN_FACTOR_LABELS.get(w['tag'], w['tag'])}",
                "suggestion": f"Allow up to +{pct}% confidence when factor present (proposal only)",
                "max_adjustment_pct": pct,
                "evidence_count": cnt,
                "status": "pending_approval",
                "auto_apply": False,
            }
        )

    data["proposals"] = proposals[:10]
    _save(data)
    return proposals


def get_learning_penalty(
    market_state: str = "",
    candle_pattern: str = "",
    extra_tags: list[str] | None = None,
) -> float:
    data = _load()
    mistakes = {m["tag"]: m for m in data.get("mistakes", [])}
    penalty = 0.0
    market_l = (market_state or "").lower()
    checks: list[str] = list(extra_tags or [])
    if "range" in market_l or "chop" in market_l:
        checks.append("choppy_range")
    for tag in checks:
        m = mistakes.get(tag)
        if m:
            penalty += float(m.get("penalty", 0))
    return min(_MAX_TOTAL_PENALTY, round(penalty, 1))


def get_learning_dashboard(completed_trades: int = 0, win_rate_pct: float = 0.0) -> dict[str, Any]:
    data = _load()
    mistakes = sorted(data.get("mistakes", []), key=lambda x: -x.get("count", 0))
    wins = sorted(data.get("win_factor_counts") or [], key=lambda x: -x.get("count", 0))
    pms = data.get("post_mortems") or []
    wps = data.get("win_patterns") or []

    regime_loss: Counter = Counter()
    regime_win: Counter = Counter()
    for pm in pms:
        ms = (pm.get("context") or {}).get("market_state") or "unknown"
        regime_loss[ms] += 1
    for wp in wps:
        ms = (wp.get("context") or {}).get("market_state") or "unknown"
        regime_win[ms] += 1

    sl_breakdown: Counter = Counter()
    inv_breakdown: Counter = Counter()
    tp2_factors: Counter = Counter()
    for pm in pms:
        for c in pm.get("causes") or []:
            if pm.get("outcome") == "loss":
                sl_breakdown[c] += 1
            else:
                inv_breakdown[c] += 1
    for wp in wps:
        if wp.get("tp2"):
            for f in wp.get("factors") or []:
                tp2_factors[f] += 1

    top_loss = mistakes[0] if mistakes else None
    top_win = wins[0] if wins else None
    best_regime = regime_win.most_common(1)[0][0] if regime_win else "—"
    worst_regime = regime_loss.most_common(1)[0][0] if regime_loss else "—"

    proposals = generate_learning_proposals(completed_trades) if completed_trades else data.get("proposals", [])

    return {
        "safe_mode": True,
        "auto_apply_disabled": True,
        "min_trades_required": _MIN_TRADES,
        "min_days_required": _MIN_DAYS,
        "observation_ready": _observation_ready(data, completed_trades),
        "completed_trades": completed_trades,
        "total_sl": data.get("total_sl", 0),
        "total_invalidated": data.get("total_invalidated", 0),
        "total_wins": data.get("total_wins", 0),
        "engine_performance_pct": win_rate_pct,
        "top_winning_setup": {
            "tag": top_win["tag"] if top_win else None,
            "label": _WIN_FACTOR_LABELS.get(top_win["tag"], top_win["tag"]) if top_win else "—",
            "count": top_win.get("count", 0) if top_win else 0,
        },
        "top_losing_setup": {
            "tag": top_loss["tag"] if top_loss else None,
            "label": _CAUSE_LABELS.get(top_loss["tag"], top_loss["tag"]) if top_loss else "—",
            "count": top_loss.get("count", 0) if top_loss else 0,
        },
        "most_failed_setup": top_loss,
        "best_regime": best_regime.replace("_", " "),
        "worst_regime": worst_regime.replace("_", " "),
        "sl_reason_breakdown": [
            {"cause": c, "label": _CAUSE_LABELS.get(c, c), "count": n}
            for c, n in sl_breakdown.most_common(8)
        ],
        "invalidated_breakdown": [
            {"cause": c, "label": _CAUSE_LABELS.get(c, c), "count": n}
            for c, n in inv_breakdown.most_common(8)
        ],
        "tp2_reason_breakdown": [
            {"factor": f, "label": _WIN_FACTOR_LABELS.get(f, f), "count": n}
            for f, n in tp2_factors.most_common(8)
        ],
        "learning_proposals": proposals,
        "recent_post_mortems": pms[-5:],
        "recent_win_patterns": wps[-5:],
        "top_mistakes": mistakes[:5],
        "top_win_factors": wins[:5],
    }


def get_learning_summary() -> dict[str, Any]:
    dash = get_learning_dashboard()
    return {
        "total_sl": dash["total_sl"],
        "total_invalidated": dash["total_invalidated"],
        "total_wins": dash["total_wins"],
        "top_mistakes": dash["top_mistakes"],
        "recent_lessons": dash["recent_post_mortems"],
        "active_penalty_tags": [m["tag"] for m in dash["top_mistakes"] if m.get("count", 0) >= 2],
        "learning_dashboard": dash,
    }
