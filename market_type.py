"""
Market type classification — adapts Balanced Pro behavior.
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


def detect_market_type(
    row: pd.Series,
    structure: dict,
    news: dict,
    mtf: dict | None = None,
    research: dict | None = None,
) -> dict[str, Any]:
    """
    Classify: Trending Bull, Trending Bear, Range, Reversal, Choppy, Volatile News.
    """
    mstate = (structure.get("market_state") or "").lower()
    atr_pct = _f(row, "atr_pct")
    vol = _f(row, "volume_ratio", 1.0)
    trend_str = abs(_f(row, "trend_strength"))
    rsi = _f(row, "rsi", 50)

    rev_states = (
        "overbought_rejection_setup",
        "oversold_bounce_setup",
        "panic_dump_oversold",
        "overbought_extension",
    )
    bull_trend = mstate in (
        "trend_continuation_bull",
        "bull_pullback_retest",
        "breakout_bull",
    )
    bear_trend = mstate in (
        "trend_continuation_bear",
        "bear_pullback_retest",
        "breakout_bear",
    )
    is_range = mstate in ("range_chop", "range_bound", "consolidation", "sideways") or "range" in mstate
    is_chop = is_range or (trend_str < config.TREND_STRENGTH_MIN * 0.55 and vol < 1.08)

    news_sent = (news.get("sentiment") or "neutral").lower()
    news_score = abs(float(news.get("score", 0) or 0))
    volatile_news = news_score >= 35 and atr_pct >= 1.2

    mtf = mtf or {}
    macro = mtf.get("macro_bias", "neutral")

    market_type = "Range"
    type_id = "range"
    strategy_hint = "Buy support / sell resistance — wait for edge at levels"
    prefer_wait = False

    if volatile_news:
        market_type = "Volatile News Market"
        type_id = "volatile_news"
        strategy_hint = "News-driven volatility — reduce size, wait for PA confirmation"
        prefer_wait = True
    elif is_chop and not bull_trend and not bear_trend:
        market_type = "Choppy"
        type_id = "choppy"
        strategy_hint = "Low edge chop — mostly WAIT unless 4+ early confirmations"
        prefer_wait = True
    elif mstate in rev_states or research and (research.get("reversal_risk_pct", 0) or 0) >= 62:
        market_type = "Reversal"
        type_id = "reversal"
        strategy_hint = "Reversal zone — require wick rejection + volume confirm"
    elif bull_trend or (macro == "bull" and mtf.get("align_bull")):
        market_type = "Trending Bull"
        type_id = "trending_bull"
        strategy_hint = "Follow bullish trend — buy pullbacks, avoid chasing extensions"
    elif bear_trend or (macro == "bear" and mtf.get("align_bear")):
        market_type = "Trending Bear"
        type_id = "trending_bear"
        strategy_hint = "Follow bearish trend — sell rallies, avoid late shorts"
    elif is_range:
        market_type = "Range"
        type_id = "range"
        strategy_hint = "Range — fade extremes at support/resistance"
    elif rsi > 58:
        market_type = "Trending Bull"
        type_id = "trending_bull"
        strategy_hint = "Mild bullish bias — confirm with structure"
    elif rsi < 42:
        market_type = "Trending Bear"
        type_id = "trending_bear"
        strategy_hint = "Mild bearish bias — confirm with structure"
    else:
        market_type = "Range"
        type_id = "range"

    return {
        "market_type": market_type,
        "market_type_id": type_id,
        "strategy_hint": strategy_hint,
        "prefer_wait": prefer_wait,
        "is_choppy": type_id == "choppy",
        "is_range": type_id == "range",
        "is_trending": type_id in ("trending_bull", "trending_bear"),
        "is_reversal": type_id == "reversal",
        "volatile_news": type_id == "volatile_news",
    }
