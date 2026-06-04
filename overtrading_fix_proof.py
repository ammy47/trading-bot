"""
Overtrading fix proof:
- Reads recent history to quantify repeated same-side churn (before)
- Simulates lifecycle gate decisions (after)
- Writes data/overtrading_fix_proof.json
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

import config
from signal_lifecycle import _can_open_new_signal, _should_replace_with_new


def _load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))


def _before_overtrading_stats(history: list[dict]) -> dict:
    sells = [r for r in history if "SELL" in str(r.get("action", ""))]
    sells = sorted(sells, key=lambda r: r.get("timestamp", ""))
    if not sells:
        return {"sell_signals": 0, "rapid_same_side_pairs": 0, "pairs_under_60m": []}
    rapid = []
    for i in range(1, len(sells)):
        t0 = _parse_iso(sells[i - 1]["signal_created_at"])
        t1 = _parse_iso(sells[i]["signal_created_at"])
        mins = (t1 - t0).total_seconds() / 60.0
        if mins <= 60:
            rapid.append(
                {
                    "prev": sells[i - 1].get("signal_created_at"),
                    "next": sells[i].get("signal_created_at"),
                    "minutes_apart": round(mins, 1),
                    "prev_exit_reason": sells[i - 1].get("exit_reason"),
                    "next_action": sells[i].get("action"),
                }
            )
    return {
        "sell_signals": len(sells),
        "rapid_same_side_pairs": len(rapid),
        "pairs_under_60m": rapid[-12:],
    }


def _mock_monitor() -> dict:
    return {
        "structure": {"market_state": "trend_continuation_bear", "structure_bias": "bearish"},
        "closed_row": pd.Series({"volume_ratio": 1.2, "trend_strength": 0.35}),
        "candle": {"patterns": ["shooting star"], "confirms_sell": True, "fake_trap_type": "bull_trap"},
        "research": {
            "regime_intelligence": {"regime_id": "trending"},
            "sr_entry": {
                "near_resistance": True,
                "near_support": False,
                "active_historical_rejection": [{"side": "resistance", "active": True}],
                "nearest_resistance": {"price": 71000.0},
                "nearest_support": {"price": 69500.0},
            },
            "early_bear_confirmations": ["liquidity_sweep"],
        },
    }


def _after_gate_simulation() -> dict:
    now = datetime.now(timezone.utc)
    active = {
        "active": True,
        "side": "SELL",
        "entry_candle_time": (now - timedelta(minutes=20)).isoformat(),
        "signal_created_at": (now - timedelta(minutes=20)).isoformat(),
        "entry_confidence": 78.0,
        "entry_market_state": "trend_continuation_bear",
        "research": {"regime_intelligence": {"regime_id": "trending"}, "sr_entry": {"nearest_resistance": {"price": 70880.0}}},
        "max_profit_points": 420.0,
        "current_pnl_points": 120.0,
    }
    monitor = _mock_monitor()
    raw_snapshot = {"confidence_pct": 82.0}

    # 1) Active same-side replacement should be blocked now.
    same_side_replace = _should_replace_with_new(active, "EARLY SELL", raw_snapshot, monitor, now.isoformat())

    # 2) Recently closed same-side re-entry should be blocked unless hard conditions all pass.
    closed_state = {
        "active": False,
        "last_closed_side": "SELL",
        "last_closed_confidence": 80.0,
        "close_reason": "replaced",
        "closed_at": (now - timedelta(minutes=30)).isoformat(),
        "max_profit_points": 380.0,
        "current_pnl_points": 80.0,
        "entry_market_state": "trend_continuation_bear",
        "research": {"regime_intelligence": {"regime_id": "trending"}, "sr_entry": {"nearest_resistance": {"price": 70950.0}}},
    }
    can_open, reason = _can_open_new_signal("SELL", {"confidence_pct": 84.0}, closed_state, monitor)

    # 3) Simulated bearish trend: repeated same-side signals should not reopen active trade.
    repeated_checks = []
    for i in range(4):
        t = now + timedelta(minutes=15 * (i + 1))
        allowed_replace = _should_replace_with_new(
            active,
            "EARLY SELL",
            {"confidence_pct": 80.0 + i},
            monitor,
            t.isoformat(),
        )
        repeated_checks.append(
            {
                "candle_index": i + 1,
                "time_utc": t.isoformat(),
                "same_side_replace_allowed": bool(allowed_replace),
            }
        )

    return {
        "active_same_side_replace_allowed": bool(same_side_replace),
        "closed_same_side_reentry_allowed": bool(can_open),
        "closed_same_side_reentry_reason": reason,
        "simulated_bear_trend_reopens": repeated_checks,
    }


def main() -> int:
    os.makedirs("data", exist_ok=True)
    history = _load_json("data/signal_history.json") or []
    before = _before_overtrading_stats(history)
    after = _after_gate_simulation()
    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "same_side_reentry_cooldown_min": config.SAME_SIDE_REENTRY_COOLDOWN_MIN,
            "same_side_reentry_conf_delta": config.SAME_SIDE_REENTRY_CONF_DELTA,
            "same_side_reentry_min_pullback_points": config.SAME_SIDE_REENTRY_MIN_PULLBACK_POINTS,
            "same_side_setup_level_shift_points": config.SAME_SIDE_SETUP_LEVEL_SHIFT_POINTS,
        },
        "before": before,
        "after": after,
    }
    with open("data/overtrading_fix_proof.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Wrote data/overtrading_fix_proof.json")
    print(f"Before rapid same-side pairs <=60m: {before.get('rapid_same_side_pairs', 0)}")
    print(f"After active same-side replace allowed: {after['active_same_side_replace_allowed']}")
    print(f"After closed same-side re-entry allowed: {after['closed_same_side_reentry_allowed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
