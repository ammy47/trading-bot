"""
Proof script for signal stability/location/learning guards.
Run: python signal_stability_proof.py
Output: data/signal_stability_proof.json
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

import config
from signal_lifecycle import _can_open_new_signal, _should_invalidate_stale
from sr_entry_engine import apply_sr_entry_gate_full


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def main() -> int:
    os.makedirs("data", exist_ok=True)
    now = datetime.now(timezone.utc)
    row = pd.Series({"close": 72000.0, "volume_ratio": 1.12, "atr": 320.0, "rsi": 44.0})
    candle = {"patterns": ["hammer"], "confirms_buy": True, "confirms_sell": False, "fake_trap_type": "bear_trap"}
    sr = {
        "near_support": True,
        "near_resistance": False,
        "in_mid_range": False,
        "is_range_regime": True,
        "nearest_support": {"price": 71920.0, "touches": 3},
        "nearest_resistance": {"price": 73500.0, "touches": 4},
        "range_low": 71400.0,
        "range_high": 74200.0,
        "position_pct": 0.22,
        "active_historical_rejection": [{"price": 71920.0, "touches": 3, "side": "support", "active": True}],
    }
    research = {"reversal_risk_pct": 72.0, "pullback_confirmation": {"confirmed": False}}
    sm = {"institutional_bias": "Bullish"}

    # 1) Location-aware SELL block near support
    sell_out = apply_sr_entry_gate_full(
        "SELL",
        82.0,
        38.0,
        82.0,
        sr,
        row,
        candle,
        structure={"market_state": "range_bound"},
        research=research,
        range_intel={},
        derivatives={"delta_imbalance_pct": 6.0},
        smart_money=sm,
    )
    sell_action, sell_conf, _, _, sell_meta = sell_out

    # 2) Same-side re-entry cooldown
    active_state = {
        "active": False,
        "last_closed_side": "SELL",
        "last_closed_confidence": 80.0,
        "close_reason": "invalidated",
        "closed_at": _iso(now - timedelta(minutes=18)),
    }
    allow, reason = _can_open_new_signal(
        "SELL",
        {"confidence_pct": 82.0},
        active_state,
        {"research": {"sr_entry": sr}},
    )

    # 3) Confidence drop alone should HOLD (no invalidation)
    active = {
        "active": True,
        "side": "SELL",
        "entry_confidence": 88.0,
        "entry_quality_tier": "high",
        "signal_created_at": _iso(now - timedelta(minutes=30)),
        "entry_candle_time": _iso(now - timedelta(minutes=30)),
        "current_pnl_points": -10.0,
        "max_profit_points": 20.0,
    }
    monitor = {
        "structure": {"market_state": "trend_continuation_bear", "structure_bias": "bearish"},
        "closed_row": pd.Series({"trend_strength": 0.2, "volume_ratio": 0.95}),
        "bull_score": 58.0,
        "bear_score": 61.0,
        "candle": {"confirms_buy": False, "confirms_sell": False, "patterns": ["doji"]},
        "research": {"reversal_risk_pct": 42.0, "sr_entry": sr},
        "smart_money": {"institutional_bias": "Neutral"},
        "derivatives": {"delta_imbalance_pct": -2.0},
        "live_price": 72000.0,
    }
    inv, inv_reason = _should_invalidate_stale(active, 46.0, ["confidence dropped"], monitor, _iso(now))

    out = {
        "timestamp_utc": _iso(now),
        "params": {
            "same_side_reentry_cooldown_min": config.SAME_SIDE_REENTRY_COOLDOWN_MIN,
            "same_side_reentry_conf_delta": config.SAME_SIDE_REENTRY_CONF_DELTA,
            "location_block_distance_pct": config.SR_LOCATION_BLOCK_DISTANCE_PCT,
            "reversal_risk_strong_block": config.REVERSAL_RISK_STRONG_BLOCK,
            "reversal_min_confirms": config.REVERSAL_MIN_CONFIRMS,
        },
        "location_block_example": {
            "input_action": "SELL",
            "output_action": sell_action,
            "output_confidence": sell_conf,
            "entry_allowed": sell_meta.get("entry_allowed"),
            "notes": sell_meta.get("notes"),
        },
        "same_side_reentry_example": {
            "input_action": "SELL",
            "allowed": allow,
            "reason": reason,
        },
        "confidence_drop_hold_example": {
            "live_confidence": 46.0,
            "invalidated": inv,
            "reason": inv_reason or "held (no confidence-only invalidation)",
        },
    }

    with open("data/signal_stability_proof.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Wrote data/signal_stability_proof.json")
    print(f"Location test: SELL -> {sell_action}, allowed={sell_meta.get('entry_allowed')}")
    print(f"Re-entry cooldown: allowed={allow}, reason={reason}")
    print(f"Confidence-drop invalidation: invalidated={inv}, reason={inv_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
