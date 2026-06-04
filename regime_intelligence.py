"""
Regime specialization — separate strategy behavior by market mode.

Trending → continuation | Range → S/R fade | Low vol → tight TP | High vol → wide TP
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config

_RANGE_STATES = frozenset(
    {
        "range_bound",
        "range_chop",
        "consolidation",
        "chop",
        "sideways",
        "neutral_range",
    }
)


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def analyze_regime_intelligence(
    row: pd.Series,
    structure: dict,
    market_type: dict | None,
    candle: dict | None = None,
    range_intel: dict | None = None,
) -> dict[str, Any]:
    """
    Classify active regime and recommended strategy mode.
    """
    mt = market_type or {}
    ri = range_intel or {}
    state = (structure.get("market_state") or "").lower()
    type_id = mt.get("market_type_id", "")
    atr_pct = _f(row, "atr_pct", 0.7)

    is_range = (
        ri.get("is_range")
        or state in _RANGE_STATES
        or type_id in ("range", "choppy", "range_bound")
        or mt.get("is_choppy")
    )
    is_trend = (
        not is_range
        and (
            mt.get("is_trending")
            or type_id.startswith("trending")
            or state.startswith("trend_continuation")
        )
    )
    is_low_vol = atr_pct < 0.65
    is_high_vol = atr_pct >= 1.35

    if is_trend and is_high_vol:
        regime_id = "high_vol_trend"
        strategy_mode = "continuation_aggressive"
        tp_hint = "High ATR trend — extended TP"
    elif is_trend:
        regime_id = "trending"
        strategy_mode = "continuation"
        tp_hint = "Trending — continuation with quality gate"
    elif is_range:
        regime_id = "range"
        strategy_mode = "fade"
        tp_hint = "Range — S/R fade, conservative TP"
    elif is_low_vol:
        regime_id = "low_volatility"
        strategy_mode = "cautious"
        tp_hint = "Low ATR — tight TP, higher entry bar"
    elif is_high_vol:
        regime_id = "high_volatility"
        strategy_mode = "momentum"
        tp_hint = "High vol — wider TP, strict timing"
    else:
        regime_id = "mixed"
        strategy_mode = "balanced"
        tp_hint = "Mixed — standard rules"

    prefer_continuation = strategy_mode.startswith("continuation")
    prefer_fade = strategy_mode == "fade"
    block_breakout_chase = is_range and not ri.get("prefer_support_buy") and not ri.get("prefer_resistance_sell")

    return {
        "regime_id": regime_id,
        "strategy_mode": strategy_mode,
        "is_trending": is_trend,
        "is_range": is_range,
        "is_low_vol": is_low_vol,
        "is_high_vol": is_high_vol,
        "prefer_continuation": prefer_continuation,
        "prefer_fade": prefer_fade,
        "block_breakout_chase": block_breakout_chase,
        "tp_hint": tp_hint,
        "atr_pct": round(atr_pct, 3),
        "summary": f"{regime_id.replace('_', ' ').title()} → {strategy_mode.replace('_', ' ')}",
    }
