"""
Institutional-grade pre-signal intelligence — liquidity, funding, OI, delta, traps.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

import config


def _f(row: pd.Series, key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return default
    return float(v)


def analyze_market_intel(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    structure: dict,
    smart_money: dict | None,
    derivatives: dict | None,
    session: dict | None,
    news_deep: dict | None,
) -> dict[str, Any]:
    sm = smart_money or {}
    der = derivatives or {}
    sess = session or {}
    news = news_deep or {}

    factors_bull: list[str] = []
    factors_bear: list[str] = []
    edge_score = 50.0

    sweep = float(sm.get("liquidity_sweep_risk_pct", 0) or 0)
    stop_hunt = float(sm.get("stop_hunt_risk_pct", 0) or 0)
    if sweep >= 45:
        factors_bear.append(f"Liquidity sweep risk {sweep:.0f}%")
        edge_score -= 4
    if stop_hunt >= 50:
        factors_bear.append(f"Stop hunt risk {stop_hunt:.0f}%")
        edge_score -= 3

    funding = der.get("funding_rate_pct")
    if funding is not None:
        if funding > 0.03:
            factors_bear.append(f"Funding elevated +{funding:.3f}% — long crowding")
            edge_score -= 5
        elif funding < -0.02:
            factors_bull.append(f"Negative funding {funding:.3f}% — short squeeze risk")
            edge_score += 4

    oi_change = der.get("oi_change_pct")
    if oi_change is not None and abs(oi_change) >= 2:
        if oi_change > 0 and _f(row, "volume_ratio") >= 1.2:
            factors_bull.append(f"OI spike +{oi_change:.1f}% with volume")
            edge_score += 3
        elif oi_change < -2:
            factors_bear.append(f"OI flush {oi_change:.1f}% — liquidation cascade risk")

    delta = der.get("delta_imbalance_pct")
    if delta is not None:
        if delta >= 8:
            factors_bull.append(f"Buy delta imbalance +{delta:.0f}%")
            edge_score += 5
        elif delta <= -8:
            factors_bear.append(f"Sell delta imbalance {delta:.0f}%")
            edge_score += 5

    vol = _f(row, "volume_ratio", 1)
    if vol >= 1.35 and candle.get("fake_breakout"):
        factors_bear.append("Volume absorption / fake breakout trap")
        edge_score -= 8
    elif vol >= 1.25 and _f(row, "trend_bull"):
        factors_bull.append("Strong volume expansion bull")
        edge_score += 4
    elif vol >= 1.25 and _f(row, "trend_bear"):
        factors_bear.append("Strong volume expansion bear")
        edge_score += 4

    if sm.get("institutional_bias") == "Bullish":
        factors_bull.append("Whale / institutional bias bullish")
        edge_score += 4
    elif sm.get("institutional_bias") == "Bearish":
        factors_bear.append("Whale / institutional bias bearish")
        edge_score += 4

    trap = candle.get("fake_trap_type", "")
    if trap in ("bull_trap", "longs_trap"):
        factors_bear.append("Long trap / whale distribution")
        edge_score -= 10
    if trap in ("bear_trap", "shorts_trap"):
        factors_bull.append("Short trap / whale accumulation")
        edge_score += 6

    macro = news.get("macro_bias", "neutral")
    if macro == "risk_off":
        factors_bear.append("Macro risk-off context")
        edge_score -= 4
    elif macro == "risk_on":
        factors_bull.append("Macro risk-on context")
        edge_score += 3

    if sess.get("is_high_vol_window"):
        edge_score += 2
    if sess.get("is_asia_range") and structure.get("market_state") == "range_chop":
        edge_score -= 5

    edge_score = max(0, min(100, edge_score))
    bull_edge = len(factors_bull) + (1 if edge_score >= 55 else 0)
    bear_edge = len(factors_bear) + (1 if edge_score <= 45 else 0)

    return {
        "edge_score": round(edge_score, 1),
        "quality_score": round(min(100, (bull_edge + bear_edge) * 8 + edge_score * 0.4), 1),
        "bull_edge_factors": factors_bull[:6],
        "bear_edge_factors": factors_bear[:6],
        "bull_edge_count": len(factors_bull),
        "bear_edge_count": len(factors_bear),
        "derivatives": der,
        "session": sess.get("session", ""),
        "macro_bias": macro,
        "summary": "; ".join((factors_bull + factors_bear)[:4]) or "Building institutional context",
    }
