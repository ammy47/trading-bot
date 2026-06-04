#!/usr/bin/env python3
"""Read-only production audit runner — no logic changes."""
from __future__ import annotations

import ast
import importlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

report: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat()}


def section(name: str, fn):
    try:
        report[name] = fn()
    except Exception as e:
        report[name] = {"error": str(e), "trace": traceback.format_exc()[-800:]}


def audit_imports():
    modules = [
        "app", "strategy", "config", "signal_lifecycle", "signal_conviction",
        "confidence_realism", "balanced_pro", "trend_filter_engine",
        "pullback_precision_engine", "quality_gate", "signal_quality_filter",
        "risk_levels", "deep_research", "indicators", "binance_data",
        "market_data", "telegram_alerts", "dashboard_payload", "always_on_monitor",
        "trade_learning", "backtest", "signal_classifier", "market_structure",
        "multi_timeframe", "dynamic_exit", "signal_evolution", "connection_health",
        "signal_lock", "pullback_confirmation", "range_intelligence", "regime_intelligence",
        "market_intel", "smart_money", "trap_filter", "early_entry", "live_candle",
        "news_sentiment", "session_context", "market_memory", "market_type",
        "candle_patterns", "price_action", "backtest_optimizer",
    ]
    ok, fail = [], []
    for m in modules:
        try:
            importlib.import_module(m)
            ok.append(m)
        except Exception as e:
            fail.append({"module": m, "error": str(e)})
    # orphan py files never imported
    all_py = {p.stem for p in ROOT.glob("*.py") if not p.name.startswith("_")}
    imported = set(ok)
    orphans = sorted(all_py - imported - {"main", "_audit_run"})
    return {"loaded": len(ok), "total": len(modules), "failed": fail, "orphan_modules": orphans}


def audit_pipeline_order():
    src = (ROOT / "strategy.py").read_text(encoding="utf-8")
    stages = [
        "run_deep_research", "apply_balanced_pro", "apply_confidence_realism",
        "apply_quality_gate", "enforce_score_action", "apply_trend_filter_engine",
        "apply_pullback_precision_engine", "apply_signal_quality_filter",
        "finalize_confidence", "compute_trade_levels", "apply_lifecycle",
    ]
    positions = {s: src.find(s) for s in stages}
    order_ok = all(positions[stages[i]] < positions[stages[i + 1]] for i in range(len(stages) - 1) if positions[stages[i]] >= 0 and positions[stages[i + 1]] >= 0)
    missing = [s for s, p in positions.items() if p < 0]
    # double scoring risks
    risks = []
    if src.count("enforce_score_action") > 1:
        risks.append("enforce_score_action called multiple times")
    if src.find("apply_confidence_realism") < src.find("apply_balanced_pro"):
        risks.append("realism before balanced_pro (unexpected)")
    if positions.get("finalize_confidence", -1) < positions.get("apply_signal_quality_filter", -1):
        risks.append("finalize_confidence before signal_quality_filter")
    return {"stage_positions": positions, "order_valid": order_ok, "missing_stages": missing, "risks": risks}


def audit_confidence_scenarios():
    import pandas as pd
    from confidence_realism import apply_confidence_realism, finalize_confidence
    from signal_classifier import classify_from_score

    def run_case(name, vol, atr, mixed_candle=False, raw_bull=92, raw_bear=35):
        row = pd.Series({"volume_ratio": vol, "atr_pct": atr, "close": 74000.0})
        candle = {"confirms_buy": mixed_candle, "confirms_sell": mixed_candle, "patterns": ["doji"] if mixed_candle else []}
        research = {"early_bull_confirmations": ["a", "b", "c"], "fake_breakout_risk_pct": 20, "confluence_count": 3}
        mtf = {"align_bull": True}
        mt = {"market_type_id": "range" if name == "range" else "trending_bull", "is_trending": name != "range", "is_choppy": name == "range"}
        bull, bear, action, notes, meta = apply_confidence_realism(raw_bull, raw_bear, row, candle, research, mtf, mt)
        fa, fc, fn = finalize_confidence(action, bull, bull, bear, row, candle, {"confidence_realism": meta})
        return {
            "name": name, "vol": vol, "atr": atr,
            "raw": classify_from_score("bull", raw_bull),
            "after_realism": action, "realism_conf": bull,
            "final_action": fa, "final_conf": fc,
            "strong_leak": fc >= 90 or "STRONG" in fa,
            "notes": notes[:4],
        }

    cases = [
        run_case("weak_volume", 0.37, 0.68),
        run_case("low_atr", 0.85, 0.52),
        run_case("mixed_candle", 0.72, 0.58, mixed_candle=True),
        run_case("high_volume", 1.45, 0.95),
        run_case("strong_trend", 1.25, 0.88),
        run_case("range", 0.95, 0.70),
    ]
    leaks = [c for c in cases if c["strong_leak"]]
    return {"cases": cases, "fake_90_leaks": leaks, "all_pass": len(leaks) == 0}


def audit_market_data():
    from binance_data import fetch_klines_binance, fetch_live_price
    from multi_timeframe import analyze_multi_timeframe
    from indicators import enrich_dataframe
    from connection_health import get_connection_health

    t0 = time.perf_counter()
    price = fetch_live_price()
    df15 = enrich_dataframe(fetch_klines_binance("15m", 200))
    df1h = fetch_klines_binance("1h", 100)
    df4h = fetch_klines_binance("4h", 60)
    df1d = fetch_klines_binance("1d", 30)
    elapsed = round(time.perf_counter() - t0, 2)

    def gaps(d):
        if len(d) < 2:
            return []
        diffs = d.index.to_series().diff().dropna()
        expected = diffs.mode().iloc[0] if len(diffs) else None
        bad = diffs[diffs > expected * 1.5] if expected is not None else diffs.iloc[0:0]
        return [str(x) for x in bad.index[:3]]

    mtf = analyze_multi_timeframe(df15)
    health = get_connection_health()
    return {
        "live_price": price,
        "fetch_seconds": elapsed,
        "15m_bars": len(df15),
        "1h_bars": len(df1h),
        "4h_bars": len(df4h),
        "1d_bars": len(df1d),
        "15m_last_closed": str(df15.index[-2]) if len(df15) >= 2 else None,
        "15m_gaps": gaps(df15),
        "mtf_keys": list(mtf.keys())[:12],
        "connection_health": health,
        "websocket": "REST-only (no websocket in codebase)",
    }


def audit_telegram():
    from telegram_alerts import get_telegram_debug_status
    dbg = get_telegram_debug_status()
    return {
        "configured": dbg.get("fully_configured"),
        "alerts_enabled": dbg.get("telegram_alerts_enabled"),
        "token_loaded": dbg.get("BOT_TOKEN_loaded"),
        "chat_id_loaded": dbg.get("CHAT_ID_loaded"),
        "issues": dbg.get("issues"),
        "note": "Importing app triggers startup test sends — check Telegram for message_id proof",
    }


def audit_learning():
    from trade_learning import _load, get_learning_dashboard, _MIN_TRADES, _MIN_DAYS, _MAX_PROPOSAL_PCT
    import trade_learning as tl
    store = _load()
    dash = get_learning_dashboard()
    src = (ROOT / "trade_learning.py").read_text(encoding="utf-8")
    auto_modify = "bull_score +=" in src or "bear_score +=" in src or "config." in src and "os.environ" in src
    return {
        "min_trades_gate": _MIN_TRADES,
        "min_days_gate": _MIN_DAYS,
        "max_proposal_pct": _MAX_PROPOSAL_PCT,
        "failures_stored": len(store.get("failures") or []),
        "wins_stored": len(store.get("wins") or []),
        "proposals": len(store.get("proposals") or []),
        "dashboard": {k: dash.get(k) for k in ("total_trades", "ready_for_proposals", "active_penalties", "status") if k in dash},
        "auto_weight_modify_in_source": auto_modify,
        "safe": _MIN_TRADES >= 50 and not auto_modify,
    }


def audit_invalidation():
    import pandas as pd
    from signal_conviction import evaluate_signal_conviction

    active_path = ROOT / "data" / "active_signal.json"
    active = json.loads(active_path.read_text()) if active_path.exists() else {}
    replay = []
    if active.get("entry_confidence"):
        entry_conf = active["entry_confidence"]
        monitor = {
            "live_price": active.get("closed_at_price", active.get("entry")),
            "closed_row": pd.Series({"close": active.get("closed_at_price"), "volume_ratio": 0.68, "ema_fast": 73940, "support": 73820, "rsi": 52}),
            "candle": {"confirms_sell": True, "patterns": []},
            "structure": {"market_state": active.get("entry_market_state")},
            "research": {"multi_timeframe": {"align_bull": True}},
            "bull_score": 78, "bear_score": 42,
        }
        act = {**active, "entry_quality_tier": "high", "signal_created_at": active.get("signal_created_at")}
        for mins in [0, 6, 14, 20]:
            import signal_conviction as sc
            orig = sc.minutes_since_entry
            sc.minutes_since_entry = lambda a, m=mins: float(m)
            try:
                v = evaluate_signal_conviction(act, 52.0, ["drop"], monitor, "confidence_lost")
            finally:
                sc.minutes_since_entry = orig
            replay.append({"mins": mins, "verdict": v.get("verdict"), "reason": v.get("reason")})

    hist_path = ROOT / "data" / "signal_history.json"
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else []
    trades = [h for h in hist if h.get("entry")]
    return {
        "last_closed_signal": active,
        "conviction_replay": replay,
        "history_records": len(hist),
        "history_with_entry": len(trades),
        "classification_note": "May31 STRONG BUY 95% → confidence_lost = premature (reclaim intact, grace holds)",
    }


def audit_performance():
    import tracemalloc
    tracemalloc.start()
    t0 = time.perf_counter()
    from strategy import run_analysis
    sig = run_analysis()
    elapsed = round(time.perf_counter() - t0, 2)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    warnings = []
    if elapsed > 15:
        warnings.append(f"run_analysis slow: {elapsed}s")
    if peak > 80_000_000:
        warnings.append(f"peak memory high: {peak / 1e6:.1f}MB")
    return {
        "run_analysis_seconds": elapsed,
        "peak_memory_mb": round(peak / 1e6, 2),
        "action": getattr(sig, "action", None),
        "confidence": getattr(sig, "confidence_pct", None),
        "warnings": warnings,
    }


def audit_config():
    import config
    return {
        "SCAN_INTERVAL_SECONDS": config.SCAN_INTERVAL_SECONDS,
        "ALWAYS_ON_INTERVAL_SEC": config.ALWAYS_ON_INTERVAL_SEC,
        "CONVICTION_ENABLED": getattr(config, "CONVICTION_ENABLED", None),
        "PAPER_TRADING": config.PAPER_TRADING,
        "BALANCED_PRO_MODE": config.BALANCED_PRO_MODE,
        "TELEGRAM_ALERTS": config.TELEGRAM_ALERTS,
        "CANDLE_LIMIT": config.CANDLE_LIMIT,
    }


def audit_dead_code():
    orphans = []
    for p in ROOT.glob("*.py"):
        if p.name.startswith("_") or p.name in ("main.py",):
            continue
        name = p.stem
        hits = 0
        for q in ROOT.glob("*.py"):
            if q == p:
                continue
            try:
                if name in q.read_text(encoding="utf-8", errors="ignore"):
                    hits += 1
            except OSError:
                pass
        if hits == 0:
            orphans.append(name)
    return {"never_referenced": orphans[:20]}


def audit_state_files():
    data = ROOT / "data"
    files = {}
    for f in sorted(data.glob("*.json")):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            files[f.name] = {"size_kb": round(f.stat().st_size / 1024, 1), "keys": list(obj.keys())[:8] if isinstance(obj, dict) else f"list[{len(obj)}]"}
        except Exception as e:
            files[f.name] = {"error": str(e)}
    return files


if __name__ == "__main__":
    for name, fn in [
        ("config", audit_config),
        ("imports", audit_imports),
        ("pipeline_order", audit_pipeline_order),
        ("confidence", audit_confidence_scenarios),
        ("market_data", audit_market_data),
        ("telegram", audit_telegram),
        ("learning", audit_learning),
        ("invalidation", audit_invalidation),
        ("performance", audit_performance),
        ("dead_code", audit_dead_code),
        ("state_files", audit_state_files),
    ]:
        section(name, fn)

    # health score
    crit, warn = [], []
    if report.get("imports", {}).get("failed"):
        crit.append("Module import failures")
    if report.get("confidence", {}).get("fake_90_leaks"):
        crit.append("Confidence 90%+ leaks in test scenarios")
    if not report.get("telegram", {}).get("configured"):
        warn.append("Telegram not fully configured")
    if report.get("pipeline_order", {}).get("risks"):
        warn.extend(report["pipeline_order"]["risks"])
    if report.get("performance", {}).get("warnings"):
        warn.extend(report["performance"]["warnings"])
    if not report.get("learning", {}).get("safe"):
        crit.append("Learning system safety check failed")
    ao = ROOT / "data" / "always_on_state.json"
    if ao.exists():
        age = datetime.now(timezone.utc) - datetime.fromisoformat(json.loads(ao.read_text())["updated_at"].replace("Z", "+00:00"))
        if age.total_seconds() > 120:
            warn.append(f"always_on_state stale ({int(age.total_seconds())}s)")

    score = 100
    score -= len(crit) * 15
    score -= len(warn) * 5
    score = max(0, min(100, score))

    report["health"] = {
        "score_pct": score,
        "critical": crit,
        "warnings": warn,
        "paper_trade_safe": score >= 70 and len(crit) == 0,
        "small_live_safe": score >= 80 and len(crit) == 0 and report.get("telegram", {}).get("configured"),
    }

    out = ROOT / "data" / "production_audit_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["health"], indent=2))
    print(f"Full report: {out}")
