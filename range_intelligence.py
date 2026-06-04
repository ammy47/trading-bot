"""
Range market intelligence — support/resistance fades, trap detection, no breakout chase.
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


def analyze_range_intelligence(
    row: pd.Series,
    candle: dict,
    structure: dict,
    smart_money: dict | None,
    live_price: float,
    market_type: dict | None = None,
) -> dict[str, Any]:
    sm = smart_money or {}
    mt = market_type or {}
    state = (structure.get("market_state") or "").lower()
    type_id = mt.get("market_type_id", "")
    is_range = (
        state in _RANGE_STATES
        or type_id in ("range", "choppy", "range_bound")
        or mt.get("is_choppy")
        or not mt.get("is_trending", True)
    )

    support = _f(row, "support")
    resistance = _f(row, "resistance")
    price = live_price or _f(row, "close")
    vol = _f(row, "volume_ratio", 1)
    buffer = config.SUPPORT_RESISTANCE_BUFFER

    near_support = support > 0 and price <= support * (1 + buffer * 2)
    near_resistance = resistance > 0 and price >= resistance * (1 - buffer * 2)

    fake_breakout = bool(candle.get("fake_breakout") or row.get("fake_breakout"))
    trap_type = candle.get("fake_trap_type", "") or ""
    sweep_risk = float(sm.get("liquidity_sweep_risk_pct", 0) or 0)
    stop_hunt = float(sm.get("stop_hunt_risk_pct", 0) or 0)

    flags: list[str] = []
    block_bull = block_bear = False

    if is_range:
        flags.append("Range market — fade extremes, no chase")
        # Breakout chase without volume = trap
        if fake_breakout or trap_type:
            flags.append(f"Liquidity trap: {trap_type or 'fake breakout'}")
            if trap_type in ("bull_trap", "longs_trap"):
                block_bull = True
            if trap_type in ("bear_trap", "shorts_trap"):
                block_bear = True

        if vol < 0.9 and ("breakout" in state):
            flags.append("Low-volume range breakout — likely fake")
            block_bull = block_bear = True

        if sweep_risk >= 50 or stop_hunt >= 50:
            flags.append("Stop hunt / sweep risk elevated")

        upper_wick = _f(row, "upper_wick_ratio", 0)
        lower_wick = _f(row, "lower_wick_ratio", 0)
        if upper_wick >= config.REJECTION_WICK_RATIO and near_resistance:
            flags.append("Upper wick rejection at resistance")
        if lower_wick >= config.REJECTION_WICK_RATIO and near_support:
            flags.append("Lower wick rejection at support")

    prefer_support_buy = is_range and near_support and not block_bull
    prefer_resistance_sell = is_range and near_resistance and not block_bear

    # Block trend continuation entries in range without edge at S/R
    if is_range and state.startswith("trend_continuation") and vol < 1.1:
        block_bull = True
        block_bear = True
        flags.append("Range — block breakout chase")

    return {
        "is_range": is_range,
        "near_support": near_support,
        "near_resistance": near_resistance,
        "prefer_support_buy": prefer_support_buy,
        "prefer_resistance_sell": prefer_resistance_sell,
        "block_bull": block_bull,
        "block_bear": block_bear,
        "fake_breakout": fake_breakout,
        "trap_type": trap_type,
        "liquidity_trap_risk": sweep_risk,
        "flags": flags[:6],
        "summary": "; ".join(flags[:3]) if flags else "Not in range regime",
        "strategy_hint": (
            "Buy support / sell resistance — wait for rejection wick"
            if is_range
            else "Trend mode — continuation rules apply"
        ),
    }
