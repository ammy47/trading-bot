#!/usr/bin/env python3
"""
Runtime verification — live test cases, confidence trace, config, backtest OLD vs NEW.
Run: python verify_runtime_proof.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any

import pandas as pd

import config
from confidence_realism import apply_confidence_realism
from pullback_confirmation import analyze_pullback_confirmation
from quality_gate import apply_quality_gate
from range_intelligence import analyze_range_intelligence
from signal_classifier import classify_from_score
from signal_quality_filter import apply_signal_quality_filter
from trade_learning import (
    analyze_failure_causes,
    analyze_winning_factors,
    get_learning_dashboard,
    record_failure_postmortem,
    record_winning_pattern,
)
from trap_filter import evaluate_trap_filter


def _row(**kwargs) -> pd.Series:
    defaults = {
        "close": 74000.0,
        "open": 73950.0,
        "high": 74100.0,
        "low": 73800.0,
        "volume_ratio": 1.0,
        "rsi": 55.0,
        "ema_fast": 73900.0,
        "ema_slow": 73700.0,
        "atr": 500.0,
        "atr_pct": 0.68,
        "trend_bull": False,
        "trend_bear": False,
        "hl": False,
        "ll": False,
        "structure_bullish": False,
        "structure_bearish": False,
        "fake_breakout": False,
        "support": 73500.0,
        "resistance": 74500.0,
        "upper_wick_ratio": 0.2,
        "lower_wick_ratio": 0.2,
    }
    defaults.update(kwargs)
    return pd.Series(defaults)


def trace_pipeline(
    raw_bull: float,
    raw_bear: float,
    row: pd.Series,
    candle: dict,
    structure: dict,
    *,
    mtf: dict | None = None,
    market_type: dict | None = None,
    derivatives: dict | None = None,
    smart_money: dict | None = None,
    session: dict | None = None,
    trap: dict | None = None,
    market_intel: dict | None = None,
    research_base: dict | None = None,
    skip_new_filters: bool = False,
) -> dict[str, Any]:
    """Step-by-step confidence trace (NEW pipeline). OLD = classify raw only."""
    log: list[dict] = []
    mtf = mtf or {"align_bull": False, "align_bear": False}
    market_type = market_type or {"market_type_id": "trending_bull", "is_trending": True, "is_choppy": False}
    derivatives = derivatives or {}
    smart_money = smart_money or {}
    session = session or {}
    research = dict(research_base or {})
    research.setdefault("early_bull_confirmations", ["a", "b", "c", "d"])
    research.setdefault("early_bear_confirmations", [])
    research.setdefault("fake_breakout_risk_pct", 25)
    research["bull_score"] = raw_bull
    research["bear_score"] = raw_bear

    def step(name: str, bull: float, bear: float, action: str, notes: list | None = None):
        log.append(
            {
                "step": name,
                "bull": round(bull, 1),
                "bear": round(bear, 1),
                "action": action,
                "notes": notes or [],
            }
        )

    old_action = classify_from_score("bull", raw_bull) if raw_bull >= raw_bear else classify_from_score("bear", raw_bear)
    step("0_raw_score", raw_bull, raw_bear, old_action)

    if skip_new_filters:
        step("OLD_final", raw_bull, raw_bear, old_action, ["No realism / pullback / quality filter"])
        return {"log": log, "final_action": old_action, "final_confidence": raw_bull, "old_action": old_action}

    bull, bear, action, notes, meta = apply_confidence_realism(
        raw_bull, raw_bear, row, candle, research, mtf, market_type, smart_money=smart_money
    )
    research["bull_score"] = bull
    research["bear_score"] = bear
    step("1_confidence_realism", bull, bear, action, notes)

    pb = analyze_pullback_confirmation(pd.DataFrame(), row, candle, structure, derivatives, smart_money, "bull")
    pb_bear = analyze_pullback_confirmation(pd.DataFrame(), row, candle, structure, derivatives, smart_money, "bear")
    ri = analyze_range_intelligence(row, candle, structure, smart_money, float(row["close"]), market_type)
    research["pullback_bull"] = pb
    research["range_intelligence"] = ri

    trap = trap or evaluate_trap_filter(row, candle, structure, smart_money, research)
    mi = market_intel or {
        "bull_edge_count": 4,
        "bear_edge_count": 1,
        "quality_score": 72,
    }

    action = research.get("raw_action", action)
    conf = bull if "BUY" in action else bear if "SELL" in action else max(bull, bear)
    action, conf, qmeta = apply_quality_gate(action, conf, bull, bear, research, mi, trap, session, {})
    research["quality_gate"] = qmeta
    step("2_quality_gate", bull, bear, action, qmeta.get("notes", []))

    side_pb = pb if "BUY" in action or bull >= bear else pb_bear
    action, conf, sq = apply_signal_quality_filter(
        action, conf, bull, bear, row, candle, structure, research, side_pb, ri, market_type
    )
    step("3_signal_quality_filter", bull, bear, action, sq.get("notes", []))

    return {
        "log": log,
        "final_action": action,
        "final_confidence": conf,
        "old_action": old_action,
        "pullback": pb,
        "range_intel": ri,
        "trap": trap,
        "signal_quality": sq,
    }


def run_live_cases() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # CASE 1: weak volume bull pullback
    for vol in (0.37, 0.55, 0.68):
        r = trace_pipeline(
            88,
            38,
            _row(volume_ratio=vol, trend_bull=True, rsi=52, ema_fast=73950, ema_slow=73800),
            {"confirms_sell": True, "patterns": ["Bearish rejection wick"], "confirms_buy": False, "fake_breakout": False},
            {"market_state": "bull_pullback_retest"},
            market_type={"market_type_id": "range", "is_trending": False, "is_choppy": False},
        )
        key = f"CASE1_vol_{vol}"
        results[key] = {
            "expected": "WATCHLIST (NOT STRONG BUY)",
            "final_action": r["final_action"],
            "old_action": r["old_action"],
            "pass": "STRONG" not in r["final_action"] and ("WATCHLIST" in r["final_action"] or r["final_action"] == "WAIT"),
            "confidence_trace": r["log"],
        }

    # CASE 2: strong volume + reclaim + liquidity sweep
    r2 = trace_pipeline(
        86,
        40,
        _row(volume_ratio=1.35, trend_bull=True, rsi=58, hl=True, structure_bullish=True, ema_fast=74100, ema_slow=73900),
        {"confirms_buy": True, "patterns": ["Bullish rejection wick", "Hammer"], "confirms_sell": False},
        {"market_state": "bull_pullback_retest"},
        mtf={"align_bull": True, "conflict_bull": False},
        market_type={"market_type_id": "trending_bull", "is_trending": True, "is_choppy": False},
        derivatives={"delta_imbalance_pct": 10, "oi_change_pct": 2.5},
        smart_money={"institutional_bias": "Bullish", "liquidity_sweep_risk_pct": 28},
        research_base={
            "early_bull_confirmations": ["a", "b", "c", "d", "e"],
            "forming_intel": {"momentum_expansion_bull": True},
            "fake_breakout_risk_pct": 20,
        },
    )
    results["CASE2_strong_continuation"] = {
        "expected": "BUY or STRONG BUY",
        "final_action": r2["final_action"],
        "final_confidence": r2["final_confidence"],
        "pass": "BUY" in r2["final_action"],
        "pullback_confirmed": r2["pullback"].get("confirmed"),
        "confidence_trace": r2["log"],
    }

    # CASE 3: range fake breakout
    row3 = _row(volume_ratio=0.95, close=74480, resistance=74500, fake_breakout=True, upper_wick_ratio=0.65)
    candle3 = {"fake_breakout": True, "fake_trap_type": "bull_trap", "patterns": ["Liquidity sweep"], "confirms_sell": True}
    trap3 = evaluate_trap_filter(row3, candle3, {"market_state": "range_chop"}, {"liquidity_sweep_risk_pct": 60})
    ri3 = analyze_range_intelligence(
        row3, candle3, {"market_state": "range_chop"}, {"liquidity_sweep_risk_pct": 60}, 74480,
        {"market_type_id": "range", "is_choppy": True, "is_trending": False},
    )
    r3 = trace_pipeline(
        82, 45, row3, candle3, {"market_state": "range_chop"},
        market_type={"market_type_id": "range", "is_choppy": True, "is_trending": False},
        trap=trap3,
        market_intel={"bull_edge_count": 2, "bear_edge_count": 3, "quality_score": 55},
    )
    results["CASE3_range_fake_breakout"] = {
        "expected": "trap detected, blocked/downgraded",
        "trap_flags": trap3.get("flags"),
        "block_bull": ri3.get("block_bull") or trap3.get("block_bull"),
        "final_action": r3["final_action"],
        "pass": "STRONG" not in r3["final_action"] and r3["final_action"] in ("WAIT", "WATCHLIST BUY", "WATCHLIST SELL"),
        "confidence_trace": r3["log"],
    }

    # CASE 4: weak Asia session breakout
    r4 = trace_pipeline(
        84, 42,
        _row(volume_ratio=0.72, trend_bull=True),
        {"patterns": ["Outside bar"], "confirms_buy": False},
        {"market_state": "breakout_bull"},
        session={"is_asia_range": True, "session": "Asia"},
        market_type={"market_type_id": "range", "is_trending": False},
    )
    realism_notes = [x for x in r4["log"] if x["step"] == "1_confidence_realism"][0]["notes"]
    results["CASE4_asia_weak_breakout"] = {
        "expected": "confidence penalty applied",
        "final_action": r4["final_action"],
        "final_confidence": r4["final_confidence"],
        "raw_bull": 84,
        "realism_notes": realism_notes,
        "pass": r4["final_confidence"] < 84 and any("volume" in n.lower() or "asia" in n.lower() or "cap" in n.lower() for n in realism_notes),
        "confidence_trace": r4["log"],
    }

    # CASE 5: TP2 winner learning
    win_rec = {
        "action": "SELL",
        "market_state": "trend_continuation_bear",
        "volume_ratio": 1.4,
        "tp2_hit": True,
        "tp1_hit": True,
        "outcome": "win",
        "exit_reason": "tp2_hit",
        "points": 195.91,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    win_active = {
        "research": {
            "multi_timeframe": {"align_bear": True},
            "market_type": {"is_trending": True},
            "pullback_confirmation": {"confirmed": True},
            "smart_money": {"institutional_bias": "Bearish", "liquidity_sweep_risk_pct": 30},
            "forming_intel": {"momentum_expansion_bear": True},
            "session": {"is_high_vol_window": True},
            "market_intel": {"derivatives": {"oi_change_pct": 3.2, "funding_rate_pct": 0.02}},
        }
    }
    wp = record_winning_pattern(win_rec, win_active)
    results["CASE5_tp2_learning"] = {
        "expected": "winning pattern stored",
        "win_factors": analyze_winning_factors(win_rec, win_active),
        "stored_pattern": wp,
        "pass": len(wp.get("factors", [])) >= 2,
    }

    # CASE 6: SL deep failure analysis
    sl_rec = {
        "action": "STRONG BUY",
        "market_state": "bull_pullback_retest",
        "volume_ratio": 0.37,
        "fake_breakout": True,
        "fake_trap_type": "bull_trap",
        "outcome": "loss",
        "exit_reason": "sl_hit",
        "points": -257.0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    sl_active = {
        "research": {
            "pullback_confirmation": {"is_pullback_setup": True, "confirmed": False},
            "session": {"is_asia_range": True},
            "news_deep": {"macro_bias": "risk_off"},
            "multi_timeframe": {"conflict_bull": True},
            "smart_money": {"market_maker_trap": "Detected"},
        },
        "entry_confidence": 94,
    }
    pm = record_failure_postmortem(sl_rec, sl_active, "sl_hit")
    results["CASE6_sl_postmortem"] = {
        "expected": "deep failure analysis",
        "causes": analyze_failure_causes(sl_rec, sl_active, "sl_hit"),
        "stored_postmortem": pm,
        "pass": len(pm.get("causes", [])) >= 3,
    }

    return results


def print_config() -> dict[str, Any]:
    base = config.CONFIDENCE_DROP_INVALIDATE
    cfg = {
        "PULLBACK_MIN_CONFIRMATIONS": config.PULLBACK_MIN_CONFIRMATIONS,
        "QUALITY_MIN_EDGE_FACTORS": config.QUALITY_MIN_EDGE_FACTORS,
        "QUALITY_MIN_SCORE": config.QUALITY_MIN_SCORE,
        "WAIT_threshold": f"< {config.CONFIDENCE_WATCHLIST} (max {config.CONFIDENCE_WAIT_MAX})",
        "BUY_threshold": f">= {config.CONFIDENCE_TRADE}",
        "STRONG_threshold": f">= {config.CONFIDENCE_STRONG}",
        "INVALIDATION_DROP_HIGH": base + 14,
        "INVALIDATION_DROP_MEDIUM": base + 6,
        "INVALIDATION_DROP_LOW": max(18, base - 4),
        "LIVE_CONFIDENCE_INVALIDATE": config.LIVE_CONFIDENCE_INVALIDATE,
        "SCAN_INTERVAL_SECONDS": config.SCAN_INTERVAL_SECONDS,
        "env_file_overrides": {
            k: v
            for k, v in {
                "PULLBACK_MIN_CONFIRMATIONS": __import__("os").getenv("PULLBACK_MIN_CONFIRMATIONS"),
                "QUALITY_MIN_EDGE_FACTORS": __import__("os").getenv("QUALITY_MIN_EDGE_FACTORS"),
                "QUALITY_MIN_SCORE": __import__("os").getenv("QUALITY_MIN_SCORE"),
            }.items()
            if v is not None
        },
    }
    return cfg


def run_backtest_comparison() -> dict[str, Any]:
    from backtest import _compute_performance, _load_history, _trades_only

    history = _trades_only(_load_history())
    new_perf = _compute_performance(history)

    # OLD simulator: raw scores would have fired without new filters
    old_strong_count = 0
    old_trade_count = 0
    new_would_block = 0
    scenarios_replayed = 0

    try:
        from market_data import fetch_klines
        from indicators import enrich_dataframe
        from candle_patterns import summarize_row
        from market_structure import summarize_structure

        df = enrich_dataframe(fetch_klines())
        # Last 7 days = 672 bars; sample every 8 bars (~2h) for speed
        start = max(200, len(df) - 672)
        samples = list(range(start, len(df) - 1, 8))[-84:]  # up to 84 samples

        for i in samples:
            row = df.iloc[i]
            candle = summarize_row(row)
            structure = summarize_structure(row)
            vol = float(row.get("volume_ratio", 1) or 1)
            # Estimate raw bull from row features
            raw_bull = 55.0
            if bool(row.get("trend_bull")):
                raw_bull += 12
            if bool(row.get("structure_bullish")):
                raw_bull += 10
            if vol >= 1.2:
                raw_bull += 8
            raw_bull = min(92, raw_bull)
            raw_bear = 45.0

            old = trace_pipeline(
                raw_bull, raw_bear, row, candle, structure,
                market_type={"market_type_id": "range" if "range" in str(structure.get("market_state", "")) else "trending_bull", "is_trending": "trend" in str(structure.get("market_state", "")), "is_choppy": "chop" in str(structure.get("market_state", ""))},
                skip_new_filters=True,
            )
            new = trace_pipeline(
                raw_bull, raw_bear, row, candle, structure,
                market_type={"market_type_id": "range" if "range" in str(structure.get("market_state", "")) else "trending_bull", "is_trending": "trend" in str(structure.get("market_state", "")), "is_choppy": "chop" in str(structure.get("market_state", ""))},
                skip_new_filters=False,
            )
            scenarios_replayed += 1
            if "STRONG" in old["final_action"] or old["final_action"] in ("BUY", "SELL"):
                old_trade_count += 1
            if "STRONG" in old["final_action"]:
                old_strong_count += 1
            if ("STRONG" in old["final_action"] or old["final_action"] in ("BUY", "SELL")) and new["final_action"] in ("WAIT", "WATCHLIST BUY", "WATCHLIST SELL"):
                new_would_block += 1

        replay_source = f"Binance {len(samples)} bar samples (7d window)"
    except Exception as exc:
        replay_source = f"Journal-only (kline replay failed: {exc})"
        scenarios_replayed = len(history)

    invalidated = sum(1 for t in history if t.get("outcome") == "invalidated" or t.get("exit_reason") not in ("tp1_hit", "tp2_hit", "sl_hit", None))
    sl_hits = sum(1 for t in history if t.get("exit_reason") == "sl_hit")

    dash = get_learning_dashboard(new_perf.get("closed_trades", 0), new_perf.get("win_rate_pct", 0))

    return {
        "replay_source": replay_source,
        "scenarios_replayed": scenarios_replayed,
        "journal_trades": len(history),
        "NEW": {
            "win_rate_pct": new_perf.get("win_rate_pct"),
            "closed_trades": new_perf.get("closed_trades"),
            "wins": new_perf.get("wins"),
            "losses": new_perf.get("losses"),
            "tp2_hit_pct": new_perf.get("tp2_hit_pct"),
            "avg_points_proxy": round(new_perf.get("total_points", 0) / max(1, new_perf.get("closed_trades", 1)), 2),
            "total_points": new_perf.get("total_points"),
            "invalidations": invalidated,
            "sl_hits": sl_hits,
            "best_setup": dash.get("top_winning_setup"),
            "worst_setup": dash.get("top_losing_setup"),
        },
        "OLD_simulator": {
            "note": "OLD = raw classify, no realism/pullback/quality filter on replay samples",
            "strong_signals_on_replay": old_strong_count,
            "trade_signals_on_replay": old_trade_count,
            "entries_NEW_would_block": new_would_block,
        },
        "improvement": {
            "blocked_premature_entries": new_would_block,
            "journal_win_rate": new_perf.get("win_rate_pct"),
        },
    }


def run_live_analyze_once() -> dict[str, Any]:
    try:
        from strategy import run_analysis

        sig = run_analysis()
        return {
            "ok": True,
            "action": sig.action,
            "confidence_pct": sig.confidence_pct,
            "volume_ratio": sig.volume_ratio,
            "market_state": sig.market_state,
            "pullback": (sig.research or {}).get("pullback_confirmation", {}).get("summary"),
            "signal_quality_tier": (sig.research or {}).get("signal_quality", {}).get("tier"),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def main() -> int:
    out: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": print_config(),
        "live_cases": run_live_cases(),
        "backtest": run_backtest_comparison(),
        "live_market": run_live_analyze_once(),
    }

    # ASCII-safe stdout
    text = json.dumps(out, indent=2, default=str)
    safe = text.encode("ascii", "backslashreplace").decode("ascii")
    print(safe)

    with open("data/verify_runtime_output.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)

    fails = [
        k for k, v in out["live_cases"].items()
        if isinstance(v, dict) and v.get("pass") is False
    ]
    print("\n=== SUMMARY ===")
    print(f"Config loaded: PULLBACK_MIN={out['config']['PULLBACK_MIN_CONFIRMATIONS']}")
    print(f"Cases passed: {len(out['live_cases']) - len(fails)}/{len(out['live_cases'])}")
    if fails:
        print(f"FAILED: {fails}")
    print(f"Output: data/verify_runtime_output.json")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
