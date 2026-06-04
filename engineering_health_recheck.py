#!/usr/bin/env python3
"""Post-engineering-fix health recheck — before/after proof."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

os.environ.setdefault("BTC_BOT_AUTO_START", "false")

ROOT = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    from strategy import run_analysis
    from signal_lifecycle import get_active_for_dashboard

    before = {"run_analysis_sec": 191.02, "effective_scan_sec": 221, "lifecycle_raw_scores": True}

    times: list[float] = []
    profiles: list[dict] = []
    for i in range(4):
        t0 = time.perf_counter()
        sig = run_analysis()
        sec = time.perf_counter() - t0
        times.append(sec)
        profiles.append(getattr(sig, "_engine_profile", {}))

    warm_avg = sum(times[1:]) / max(1, len(times) - 1)
    active = get_active_for_dashboard()
    research = sig.research or {}
    final_bull = research.get("bull_score")
    lifecycle_ok = True
    if active.get("active"):
        ec = float(active.get("entry_confidence", 0))
        if abs(ec - float(final_bull or 0)) > 25 and active.get("side") == "BUY":
            lifecycle_ok = False

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "before": before,
        "after": {
            "run_timings_sec": [round(t, 2) for t in times],
            "warm_avg_sec": round(warm_avg, 2),
            "steady_state_under_15s": warm_avg < 15,
            "scan_cadence_achievable_30s": warm_avg < 25,
            "last_profile": profiles[-1],
            "action": sig.action,
            "confidence_pct": sig.confidence_pct,
            "live_confidence": sig.live_confidence,
            "pipeline_bull": final_bull,
            "lifecycle_score_consistent": lifecycle_ok,
            "active_signal": active,
        },
        "targets_met": {
            "run_analysis_lt_15s_warm": warm_avg < 15,
            "real_30s_cadence": warm_avg < 25,
            "lifecycle_final_scores": lifecycle_ok,
        },
    }

    out = os.path.join(ROOT, "data", "engineering_health_recheck.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["targets_met"], indent=2))
    print(f"Warm avg: {warm_avg:.2f}s | Last: {times[-1]:.2f}s")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
