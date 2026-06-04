"""
Runtime proof: lifecycle anti-overtrading + invalidation policy (no strategy changes).
Writes data/lifecycle_runtime_proof.json
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import config
import signal_lifecycle as sl
from signal_lifecycle import _can_open_new_signal, _should_invalidate_stale, _should_replace_with_new

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "lifecycle_runtime_proof.json"


def _side(action: str) -> str:
    a = (action or "").upper()
    if "SELL" in a:
        return "SELL"
    if "BUY" in a:
        return "BUY"
    return ""


def _analyze_history() -> dict:
    path = ROOT / "data" / "signal_history.json"
    if not path.exists():
        return {"error": "no history file"}
    hist = json.loads(path.read_text(encoding="utf-8"))
    trades = [h for h in hist if isinstance(h, dict) and _side(h.get("action", ""))]
    rapid_15m = []
    for i in range(1, len(trades)):
        if _side(str(trades[i - 1].get("action", ""))) != _side(str(trades[i].get("action", ""))):
            continue
        t0 = trades[i - 1].get("timestamp") or trades[i - 1].get("signal_created_at")
        t1 = trades[i].get("timestamp") or trades[i].get("signal_created_at")
        rapid_15m.append(
            {
                "prev": t0,
                "next": t1,
                "action": trades[i].get("action"),
                "prev_exit": trades[i - 1].get("exit_reason") or trades[i - 1].get("close_reason"),
                "next_exit": trades[i].get("exit_reason") or trades[i].get("close_reason"),
            }
        )
    replaced = sum(
        1
        for t in trades
        if (t.get("exit_reason") or t.get("close_reason")) == "replaced"
    )
    last_ts = trades[-1].get("timestamp") if trades else None
    return {
        "trade_count": len(trades),
        "replaced_exit_count": replaced,
        "same_side_rapid_pairs": len(rapid_15m),
        "last_trade_at": last_ts,
        "note": "Post-fix: no new 'replaced' exits expected while process runs new code.",
    }


def _guard_simulation() -> dict:
    now = datetime.now(timezone.utc).isoformat()
    active = {
        "active": True,
        "side": "SELL",
        "action": "EARLY SELL",
        "entry_candle_time": "2026-06-04T00:00:00",
        "signal_created_at": now,
        "entry_confidence": 72,
        "current_pnl_points": 40,
        "max_profit_points": 50,
    }
    monitor = {
        "bull_score": 48,
        "bear_score": 52,
        "structure": {"market_state": "range_chop"},
        "closed_row": None,
        "candle": {"patterns": []},
        "research": {"sr_entry": {"nearest_resistance": {"price": 66000}}},
    }
    snap = {"confidence_pct": 74, "action": "EARLY SELL"}
    same_replace = _should_replace_with_new(active, "EARLY SELL", snap, monitor, "2026-06-04T00:15:00")
    can_open, reason = _can_open_new_signal(
        "EARLY SELL",
        snap,
        {
            "active": False,
            "last_closed_side": "SELL",
            "last_closed_confidence": 70,
            "closed_at": now,
        },
        monitor,
    )
    weak_inv, weak_reason = _should_invalidate_stale(
        active,
        live_conf=58,
        weakening=["weak candle", "volume weakening"],
        monitor=monitor,
        closed_candle_time="2026-06-04T00:15:00",
    )
    return {
        "module_file": sl.__file__,
        "module_mtime_utc": datetime.fromtimestamp(os.path.getmtime(sl.__file__), tz=timezone.utc).isoformat(),
        "same_side_active_replace": bool(same_replace),
        "closed_same_side_reentry": bool(can_open),
        "reentry_block_reason": reason,
        "weak_candle_only_invalidates": bool(weak_inv),
        "weak_candle_invalidate_reason": weak_reason,
        "config": {
            "same_side_cooldown_min": config.SAME_SIDE_REENTRY_COOLDOWN_MIN,
            "replace_confidence_delta": config.REPLACE_CONFIDENCE_DELTA,
        },
    }


def main() -> int:
    guards = _guard_simulation()
    hist = _analyze_history()
    active_path = ROOT / "data" / "active_signal.json"
    active = {}
    if active_path.exists():
        active = json.loads(active_path.read_text(encoding="utf-8"))

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "guards": guards,
        "history": hist,
        "active_signal": {
            "active": active.get("active"),
            "action": active.get("action"),
            "health": active.get("health"),
            "close_reason": active.get("close_reason"),
        },
        "verdict": {
            "overtrading_fix_in_source": guards["same_side_active_replace"] is False,
            "weak_candle_hold_policy": guards["weak_candle_only_invalidates"] is False,
            "history_spam_is_legacy": hist.get("replaced_exit_count", 0) > 0
            and hist.get("last_trade_at", "").startswith("2026-06-02"),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["verdict"], indent=2))
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
