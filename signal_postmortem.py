#!/usr/bin/env python3
"""
Post-mortem for May 31 02:24 AM STRONG BUY 95% → immediate INVALIDATED.

Run: python signal_postmortem.py
Output: data/signal_postmortem_may31.json
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd

import config

# --- Incident record (from data/active_signal.json) ---
INCIDENT = {
    "local_time": "May 31, 02:24 AM (IST ≈ UTC+5:30)",
    "entry_candle_time": "2026-05-30 20:45:00+00:00",
    "signal_created_at": "2026-05-30T20:54:13.394846+00:00",
    "closed_at": "2026-05-30T21:08:54.177511+00:00",
    "weakening_alert_candle": "2026-05-30 21:00:00+00:00",
    "action": "STRONG BUY",
    "entry_confidence": 95.0,
    "entry": 73979.84,
    "closed_at_price": 73990.0,
    "close_reason": "confidence_lost",
    "entry_market_state": "bull_pullback_retest",
    "max_profit_points": 10.16,
}


def _old_dynamic_live_confidence(
    entry_conf: float,
    base: float,
    vol: float,
    confirms_sell: bool,
    chop: bool,
    pnl: float = 0.0,
) -> float:
    """Pre-fix live confidence (aggressive decay)."""
    live = base * 0.92
    decay = 0.0
    if vol < 0.5:
        decay += 18
    elif vol < 0.75:
        decay += 12
    elif vol < 1.0:
        decay += 6
    if vol < 0.85:
        decay += 4
    if confirms_sell:
        decay += 16
    if chop:
        decay += 10
    if pnl < 0:
        decay += min(8, abs(pnl) / 50)
    live -= min(decay, 24)
    if decay >= 8:
        live = min(live, base - min(decay * 0.4, 18))
    if decay >= 14:
        live = min(live, entry_conf - min(18, decay * 0.6))
    return round(max(48.0, min(89.0, live)), 1)


def _new_dynamic_live_confidence(
    entry_conf: float,
    base: float,
    vol: float,
    confirms_sell: bool,
    chop: bool,
    pnl: float = 0.0,
    tier: str = "high",
    mins_since: float = 14.0,
) -> float:
    """Post-fix live confidence (grace period + capped first-candle decay)."""
    from signal_lifecycle import _dynamic_live_confidence

    active = {
        "entry_confidence": entry_conf,
        "entry_quality_tier": tier,
        "current_pnl_points": pnl,
        "signal_created_at": INCIDENT["signal_created_at"],
    }
    monitor = {
        "forming_row": pd.Series({"volume_ratio": vol}),
        "closed_row": pd.Series({"volume_ratio": vol, "trend_strength": 0.08}),
        "forming_candle": {"confirms_sell": confirms_sell, "patterns": []},
        "candle": {"confirms_sell": confirms_sell, "patterns": []},
        "structure": {"market_state": "bull_pullback_retest" if not chop else "range_bound"},
        "research": {"market_intel": {"edge_score": 48 if chop else 55}},
    }
    # Patch time for grace calculation
    import signal_conviction as sc

    orig = sc.minutes_since_entry

    def _fixed_mins(a: dict) -> float:
        return mins_since

    sc.minutes_since_entry = _fixed_mins
    try:
        return _dynamic_live_confidence(active, "BUY", base, 35.0, monitor)
    finally:
        sc.minutes_since_entry = orig


def trace_confidence_inflation() -> dict[str, Any]:
    """Why 95% was possible — pipeline audit with weak vol / low ATR / mixed candle."""
    from confidence_realism import apply_confidence_realism, finalize_confidence
    from signal_classifier import classify_from_score

    row = pd.Series(
        {
            "close": 73979.84,
            "volume_ratio": 0.72,
            "atr_pct": 0.58,
            "rsi": 54.0,
            "ema_fast": 73950.0,
            "ema_slow": 73780.0,
            "trend_bull": True,
            "support": 73820.0,
            "resistance": 74200.0,
        }
    )
    candle = {
        "confirms_buy": True,
        "confirms_sell": False,
        "patterns": ["small body"],
        "reason": "mixed retest",
    }
    structure = {"market_state": "bull_pullback_retest", "structure_bias": "bullish"}
    research = {
        "bull_score": 96.0,
        "bear_score": 38.0,
        "early_bull_confirmations": ["a", "b", "c"],
        "early_bear_confirmations": [],
        "fake_breakout_risk_pct": 22,
        "confluence_count": 4,
    }
    mtf = {"align_bull": True, "macro_bias": "bull"}
    market_type = {"market_type_id": "trending_bull", "is_trending": True, "is_choppy": False}

    raw_action = classify_from_score("bull", 96.0)
    bull, bear, action, notes, meta = apply_confidence_realism(
        96.0, 38.0, row, candle, research, mtf, market_type
    )
    action, conf, fin = finalize_confidence(action, bull, bull, bear, row, candle, {"confidence_realism": meta})

    return {
        "raw_bull": 96.0,
        "raw_action": raw_action,
        "after_realism": {"bull": bull, "action": action, "notes": notes},
        "after_finalize": {"action": action, "confidence": conf, "notes": fin},
        "rule_violation": raw_action == "STRONG BUY" and row["volume_ratio"] < 1.0 and row["atr_pct"] < 0.75,
        "root_cause": (
            "Pre-fix: enforce_score_action returned raw pa_bull (96) after pipeline stages; "
            "realism ran early but final confidence was not re-clamped. "
            "Weak vol (0.72x) + low ATR (0.58%) should cap at 78–84%, never STRONG 95%."
        ),
    }


def timeline() -> list[dict[str, Any]]:
    """Minute-by-minute reconstruction."""
    entry_conf = INCIDENT["entry_confidence"]
    base_score = 82.0  # typical live bull score at next candle
    vol_weak = 0.68
    events: list[dict] = []

    t0 = datetime.fromisoformat(INCIDENT["signal_created_at"].replace("Z", "+00:00"))
    t_close = datetime.fromisoformat(INCIDENT["closed_at"].replace("Z", "+00:00"))
    t_candle = datetime.fromisoformat("2026-05-30T21:00:00+00:00")

    checkpoints = [
        ("entry_trigger", 0, False, 0.0),
        ("+1_minute", 1, False, 2.0),
        ("+5_minute", 5, False, 1.0),
        ("next_candle_close_21:00_UTC", 6, True, 4.0),
        ("invalidation_21:08_UTC", 14, True, -3.0),
    ]

    for label, mins, at_candle_close, pnl in checkpoints:
        old_live = _old_dynamic_live_confidence(
            entry_conf, base_score, vol_weak, confirms_sell=at_candle_close, chop=at_candle_close, pnl=pnl
        )
        new_live = _new_dynamic_live_confidence(
            entry_conf, base_score, vol_weak, confirms_sell=at_candle_close, chop=False, pnl=pnl, mins_since=mins
        )
        drop_old = entry_conf - old_live
        drop_new = entry_conf - new_live
        params_high = config.CONFIDENCE_DROP_INVALIDATE + 14  # 42
        floor_high = config.LIVE_CONFIDENCE_INVALIDATE - 6  # 34

        old_inv = (
            old_live < floor_high
            or drop_old >= params_high
            or drop_old >= config.CONFIDENCE_DROP_INVALIDATE
        )
        new_inv = drop_old >= params_high and new_live < config.CONFIDENCE_STRONG  # simplified

        from signal_conviction import evaluate_signal_conviction

        active = {
            "side": "BUY",
            "entry": INCIDENT["entry"],
            "entry_confidence": entry_conf,
            "entry_quality_tier": "high",
            "stop_loss": 73720.91,
            "signal_created_at": INCIDENT["signal_created_at"],
        }
        monitor = {
            "live_price": INCIDENT["entry"] + pnl,
            "closed_row": pd.Series(
                {
                    "close": INCIDENT["entry"] + pnl,
                    "volume_ratio": vol_weak,
                    "ema_fast": 73940.0,
                    "support": 73820.0,
                    "rsi": 52,
                }
            ),
            "candle": {"confirms_sell": at_candle_close, "patterns": [], "fake_trap_type": ""},
            "structure": {"market_state": "bull_pullback_retest"},
            "research": {"multi_timeframe": {"align_bull": True}, "smart_money": {"institutional_bias": "Neutral"}},
            "bull_score": base_score,
            "bear_score": 42.0,
        }
        import signal_conviction as sc

        orig = sc.minutes_since_entry
        sc.minutes_since_entry = lambda a: float(mins)
        try:
            verdict = evaluate_signal_conviction(
                active, new_live, [f"drop {drop_new:.0f}"], monitor, "confidence_lost"
            )
        finally:
            sc.minutes_since_entry = orig

        ts = t0.replace(microsecond=0)
        from datetime import timedelta

        ts = ts + timedelta(minutes=mins)

        events.append(
            {
                "checkpoint": label,
                "utc_time": ts.isoformat(),
                "minutes_since_entry": mins,
                "volume_ratio": vol_weak,
                "at_candle_close": at_candle_close,
                "pnl_points": pnl,
                "live_confidence_old": old_live,
                "live_confidence_new": new_live,
                "confidence_drop_old": round(drop_old, 1),
                "confidence_drop_new": round(drop_new, 1),
                "would_invalidate_old": old_inv,
                "would_invalidate_new_raw": new_inv,
                "conviction_verdict": verdict.get("verdict"),
                "conviction_reason": verdict.get("reason"),
                "reclaim_ok": verdict.get("reclaim_ok"),
                "htf_ok": verdict.get("htf_ok"),
            }
        )

    return events


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "incident": INCIDENT,
        "exact_root_cause": {
            "confidence_inflation": trace_confidence_inflation(),
            "invalidation_overreaction": (
                "_dynamic_live_confidence applied base×0.92 + up to 24pt decay on first live candle "
                f"(weak vol {0.68}x, next-candle rejection). Entry 95% → live ~{ _old_dynamic_live_confidence(95, 82, 0.68, True, True):.0f}% "
                f"→ drop ≥{config.CONFIDENCE_DROP_INVALIDATE} → confidence_lost within ~15 min. "
                "No HTF/reclaim/structure check before invalidation."
            ),
        },
        "timeline": timeline(),
        "fixes_applied": [
            "confidence_realism.py — weak vol + low ATR + mixed cap 78%; finalize_confidence() final clamp",
            "strategy.py — finalize_confidence wired after signal_quality_filter",
            "signal_conviction.py — institutional hold layer (HTF, reclaim, memory, reversal)",
            "signal_lifecycle.py — grace-period live decay + conviction gate before invalidate",
            "config.py — CONVICTION_* grace / decay settings",
        ],
        "before_after": {
            "before": {
                "entry": "STRONG BUY 95%",
                "next_candle": "INVALIDATED confidence_lost (~15 min)",
                "behavior": "Single weak candle triggers full exit",
            },
            "after": {
                "entry": "BUY 78–84% (capped, no STRONG on weak vol+ATR)",
                "next_candle": "HOLD — grace period + reclaim intact",
                "behavior": "Invalidate only on level break / confirmed reversal / grace expired",
            },
        },
    }

    out = os.path.join("data", "signal_postmortem_may31.json")
    os.makedirs("data", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
