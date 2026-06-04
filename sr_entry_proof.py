"""
Proof script: S/R entry gate on recent BTC data.
Run: python sr_entry_proof.py
Writes: data/sr_entry_proof.json
"""

from __future__ import annotations

import json
import os
import sys

import config


def main() -> int:
    os.makedirs("data", exist_ok=True)
    try:
        from binance_data import fetch_klines_with_delta, fetch_live_price
        from indicators import enrich_dataframe
        from candle_patterns import summarize_row
        from market_structure import summarize_structure
        from sr_entry_engine import (
            analyze_sr_structure,
            apply_sr_entry_gate_full,
            explain_sr_decision,
            zone_stop_loss,
        )
        from market_memory import analyze_market_memory
        from smart_money import analyze_smart_money
        from market_type import detect_market_type
        from multi_timeframe import analyze_multi_timeframe
    except ImportError as e:
        print(f"Import error: {e}")
        return 1

    df = fetch_klines_with_delta()
    if df is None or len(df) < 100:
        print("Insufficient kline data")
        return 1

    df = enrich_dataframe(df)
    live = fetch_live_price()
    row = df.iloc[-2]
    candle = summarize_row(row)
    price = live or float(row["close"])

    mem = analyze_market_memory(df, price)
    structure = summarize_structure(row)
    mtf = analyze_multi_timeframe(df)
    market_type = detect_market_type(row, structure, {"sentiment": "neutral", "score": 0}, mtf, {})
    sm = analyze_smart_money(df, row, candle, structure, price, None)

    sr = analyze_sr_structure(
        df, row, candle, price,
        market_memory=mem,
        derivatives={},
        smart_money=sm,
        market_type=market_type,
        structure=structure,
    )

    scenarios = [
        ("STRONG BUY", 88.0, 88.0, 40.0),
        ("STRONG SELL", 88.0, 40.0, 88.0),
        ("BUY", 78.0, 78.0, 45.0),
        ("SELL", 78.0, 45.0, 78.0),
    ]

    results = {
        "btc_price": price,
        "sr_entry_enabled": getattr(config, "SR_ENTRY_ENABLED", True),
        "min_rejection_confirms": getattr(config, "SR_REJECTION_MIN_CONFIRMATIONS", 2),
        "structure": {
            "range_low": sr.get("range_low"),
            "range_high": sr.get("range_high"),
            "position_pct": sr.get("position_pct"),
            "in_mid_range": sr.get("in_mid_range"),
            "near_support": sr.get("near_support"),
            "near_resistance": sr.get("near_resistance"),
            "is_range_regime": sr.get("is_range_regime"),
            "nearest_support": sr.get("nearest_support"),
            "nearest_resistance": sr.get("nearest_resistance"),
            "historical_rejections": sr.get("historical_rejections", [])[:6],
            "active_historical_rejection": sr.get("active_historical_rejection"),
            "major_resistance_top3": sr.get("major_resistance_zones", [])[:3],
            "major_support_top3": sr.get("major_support_zones", [])[:3],
        },
        "scenario_outcomes": [],
    }

    for action, conf, bull, bear in scenarios:
        out_action, out_conf, _, _, meta = apply_sr_entry_gate_full(
            action, conf, bull, bear, sr, row, candle,
            structure=structure, research={}, range_intel={},
            derivatives={}, smart_money=sm,
        )
        is_buy = "BUY" in action
        zsl = zone_stop_loss(price, is_buy, meta, row) if meta.get("sl_zone_price") else None
        results["scenario_outcomes"].append({
            "input": action,
            "output": out_action,
            "confidence_in": conf,
            "confidence_out": out_conf,
            "entry_allowed": meta.get("entry_allowed"),
            "rejection_confirmations": meta.get("rejection_confirmations"),
            "notes": meta.get("notes"),
            "zone_sl": zsl,
            "explanation": explain_sr_decision(sr, out_action, meta),
        })

    # Live pipeline snapshot (optional)
    try:
        from strategy import analyze

        sig = analyze(df, price, row, df.iloc[-1] if len(df) > 1 else None)
        results["live_pipeline"] = {
            "action": sig.action,
            "confidence": sig.confidence_pct,
            "entry": sig.entry,
            "stop_loss": sig.stop_loss,
            "sr_gate": (sig.research or {}).get("sr_entry_gate"),
            "sr_proof": explain_sr_decision(
                (sig.research or {}).get("sr_entry") or sr,
                sig.action,
                (sig.research or {}).get("sr_entry_gate") or {},
            ),
        }
    except Exception as ex:
        results["live_pipeline_error"] = str(ex)

    out_path = "data/sr_entry_proof.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print("=== S/R Entry Proof (BTC) ===")
    print(f"Price: ${price:,.2f}")
    print(f"Range: ${sr.get('range_low', 0):,.0f} – ${sr.get('range_high', 0):,.0f} ({sr.get('position_pct', 0)*100:.0f}% position)")
    if sr.get("nearest_resistance"):
        r = sr["nearest_resistance"]
        print(f"Nearest resistance: ${r['price']:,.0f} ({r.get('touches', 0)} touches)")
    if sr.get("nearest_support"):
        s = sr["nearest_support"]
        print(f"Nearest support: ${s['price']:,.0f} ({s.get('touches', 0)} touches)")
    print(f"Mid-range block: {sr.get('in_mid_range')} | Near S/R: sup={sr.get('near_support')} res={sr.get('near_resistance')}")
    if sr.get("active_historical_rejection"):
        print("Active historical rejection zones:")
        for h in sr["active_historical_rejection"]:
            print(f"  - ${h['price']:,.0f} ({h['side']}, {h['touches']} prior rejections)")
    print()
    for sc in results["scenario_outcomes"]:
        print(f"{sc['input']} -> {sc['output']} | allowed={sc['entry_allowed']}")
        print(f"  {sc['explanation'][:200]}")
    if results.get("live_pipeline"):
        lp = results["live_pipeline"]
        print()
        print(f"Live pipeline: {lp['action']} @ {lp['confidence']}%")
        print(f"  {lp.get('sr_proof', '')[:240]}")
    print(f"\nFull report: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
