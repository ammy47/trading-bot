"""
Multi-timeframe context — 15m entry, 1H trend, 4H S/R, Daily macro bias.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

import config
from indicators import enrich_dataframe

logger = logging.getLogger(__name__)

_TF_SPECS = (
    ("15m", config.INTERVAL, 120),
    ("1h", "1h", 168),
    ("4h", "4h", 120),
    ("1d", "1d", 90),
)


def _fetch_tf(interval: str, limit: int) -> pd.DataFrame | None:
    try:
        from engine_cache import get_mtf_frame

        return get_mtf_frame(interval, limit)
    except Exception:
        pass
    try:
        from binance_data import fetch_klines_binance

        df = fetch_klines_binance(interval=interval, limit=limit)
        return enrich_dataframe(df)
    except Exception as exc:
        logger.warning("MTF fetch %s failed: %s", interval, exc)
        return None


def _row_bias(row: pd.Series) -> str:
    if bool(row.get("ema_stack_bull")) or (
        bool(row.get("trend_bull")) and bool(row.get("price_above_ema200"))
    ):
        return "bull"
    if bool(row.get("ema_stack_bear")) or (
        bool(row.get("trend_bear")) and bool(row.get("price_below_ema200"))
    ):
        return "bear"
    rsi = float(row.get("rsi", 50) or 50)
    if rsi >= 55:
        return "bull"
    if rsi <= 45:
        return "bear"
    return "neutral"


def _trend_label(bias: str) -> str:
    return {
        "bull": "Bullish",
        "bear": "Bearish",
        "neutral": "Neutral",
    }.get(bias, "Neutral")


def _analyze_tf(df: pd.DataFrame | None, name: str) -> dict[str, Any]:
    if df is None or len(df) < 3:
        return {
            "timeframe": name,
            "bias": "neutral",
            "trend": "Unavailable",
            "ema20": 0,
            "ema50": 0,
            "ema200": 0,
            "rsi": 50,
            "support": 0,
            "resistance": 0,
            "close": 0,
            "available": False,
        }
    closed = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
    bias = _row_bias(closed)
    return {
        "timeframe": name,
        "bias": bias,
        "trend": _trend_label(bias),
        "ema20": round(float(closed.get("ema_fast", 0) or 0), 2),
        "ema50": round(float(closed.get("ema_slow", 0) or 0), 2),
        "ema200": round(float(closed.get("ema_200", 0) or 0), 2),
        "rsi": round(float(closed.get("rsi", 50) or 50), 1),
        "support": round(float(closed.get("support", 0) or 0), 2),
        "resistance": round(float(closed.get("resistance", 0) or 0), 2),
        "close": round(float(closed.get("close", 0) or 0), 2),
        "structure_bias": str(closed.get("structure_bias", "neutral")),
        "available": True,
    }


def analyze_multi_timeframe(df_15m: pd.DataFrame | None = None) -> dict[str, Any]:
    """
    Build MTF panel: daily macro, 4H major S/R, 1H trend, 15m entry context.
    """
    frames: dict[str, pd.DataFrame | None] = {}
    for label, interval, limit in _TF_SPECS:
        if label == "15m" and df_15m is not None and len(df_15m) > 10:
            frames[label] = df_15m
        else:
            frames[label] = _fetch_tf(interval, limit)

    tf_15 = _analyze_tf(frames.get("15m"), "15m")
    tf_1h = _analyze_tf(frames.get("1h"), "1h")
    tf_4h = _analyze_tf(frames.get("4h"), "4h")
    tf_1d = _analyze_tf(frames.get("1d"), "1d")

    biases = [tf_1d["bias"], tf_4h["bias"], tf_1h["bias"], tf_15["bias"]]
    bull_votes = sum(1 for b in biases if b == "bull")
    bear_votes = sum(1 for b in biases if b == "bear")

    if bull_votes >= 3:
        macro_bias = "bull"
        alignment_score = min(100, 55 + bull_votes * 12)
    elif bear_votes >= 3:
        macro_bias = "bear"
        alignment_score = min(100, 55 + bear_votes * 12)
    elif bull_votes > bear_votes:
        macro_bias = "bull"
        alignment_score = 50 + bull_votes * 8
    elif bear_votes > bull_votes:
        macro_bias = "bear"
        alignment_score = 50 + bear_votes * 8
    else:
        macro_bias = "neutral"
        alignment_score = 45

    align_bull = bull_votes >= 2 and macro_bias != "bear"
    align_bear = bear_votes >= 2 and macro_bias != "bull"
    conflict_bull = tf_1d["bias"] == "bear" and tf_1h["bias"] == "bear" and tf_15["bias"] == "bull"
    conflict_bear = tf_1d["bias"] == "bull" and tf_1h["bias"] == "bull" and tf_15["bias"] == "bear"
    # Execution-relevant: 15m entry vs 1H trend (hero banner / caution)
    conflict_15m_vs_1h_bull = tf_15["bias"] == "bull" and tf_1h["bias"] == "bear"
    conflict_15m_vs_1h_bear = tf_15["bias"] == "bear" and tf_1h["bias"] == "bull"
    conflict_15m_vs_4h_bull = tf_15["bias"] == "bull" and tf_4h["bias"] == "bear"
    conflict_15m_vs_4h_bear = tf_15["bias"] == "bear" and tf_4h["bias"] == "bull"

    notes: list[str] = []
    notes.append(f"Daily {tf_1d['trend']} · 4H S/R ${tf_4h['support']:,.0f}–${tf_4h['resistance']:,.0f}")
    notes.append(f"1H {tf_1h['trend']} · 15m entry {tf_15['trend']}")
    if conflict_bull:
        notes.append("MTF conflict — 15m bull vs higher-TF bear (caution on longs)")
    if conflict_bear:
        notes.append("MTF conflict — 15m bear vs higher-TF bull (caution on shorts)")
    if conflict_15m_vs_1h_bear:
        notes.append(f"15m {tf_15['trend']} vs 1H {tf_1h['trend']} — shorts against 1H support")
    if conflict_15m_vs_1h_bull:
        notes.append(f"15m {tf_15['trend']} vs 1H {tf_1h['trend']} — longs against 1H pressure")
    if align_bull and bull_votes >= 3:
        notes.append("Multi-TF bullish alignment — trend continuation favored")
    if align_bear and bear_votes >= 3:
        notes.append("Multi-TF bearish alignment — trend continuation favored")

    return {
        "timeframes": {
            "15m": tf_15,
            "1h": tf_1h,
            "4h": tf_4h,
            "1d": tf_1d,
        },
        "macro_bias": macro_bias,
        "macro_bias_label": _trend_label(macro_bias),
        "alignment_score": alignment_score,
        "bull_votes": bull_votes,
        "bear_votes": bear_votes,
        "align_bull": align_bull,
        "align_bear": align_bear,
        "conflict_bull": conflict_bull,
        "conflict_bear": conflict_bear,
        "conflict_15m_vs_1h_bull": conflict_15m_vs_1h_bull,
        "conflict_15m_vs_1h_bear": conflict_15m_vs_1h_bear,
        "conflict_15m_vs_4h_bull": conflict_15m_vs_4h_bull,
        "conflict_15m_vs_4h_bear": conflict_15m_vs_4h_bear,
        "major_support_4h": tf_4h["support"],
        "major_resistance_4h": tf_4h["resistance"],
        "daily_support": tf_1d["support"],
        "daily_resistance": tf_1d["resistance"],
        "entry_timeframe": "15m",
        "trend_timeframe": "1h",
        "sr_timeframe": "4h",
        "bias_timeframe": "1d",
        "summary": " · ".join(notes[:3]),
        "notes": notes,
    }


def build_mtf_conflict_banner(action: str, mtf: dict) -> dict[str, Any]:
    """
    Human-readable MTF conflict for hero card.
    Example: 15m SELL vs 1H Bullish support.
    """
    if not mtf or not action:
        return {"active": False}

    act = (action or "WAIT").upper()
    if act == "WAIT" or "WATCHLIST" in act:
        return {"active": False}

    tf15 = (mtf.get("timeframes") or {}).get("15m") or {}
    tf1h = (mtf.get("timeframes") or {}).get("1h") or {}
    tf4h = (mtf.get("timeframes") or {}).get("4h") or {}
    t15 = tf15.get("trend", "Neutral")
    t1h = tf1h.get("trend", "Neutral")
    t4h = tf4h.get("trend", "Neutral")
    sup4 = float(tf4h.get("support") or 0)
    res4 = float(tf4h.get("resistance") or 0)
    sr_hint = ""
    if sup4 > 0 and res4 > 0:
        sr_hint = f" · 4H zone ${sup4:,.0f}–${res4:,.0f}"

    if "SELL" in act:
        if mtf.get("conflict_15m_vs_1h_bear") or (
            tf15.get("bias") == "bear" and tf1h.get("bias") == "bull"
        ):
            return {
                "active": True,
                "severity": "warn",
                "side": "SELL",
                "title": "MTF CONFLICT",
                "headline": f"15m {act} vs 1H {t1h} support",
                "detail": (
                    f"Higher timeframe ({t1h}) may defend price — counter-trend short risk."
                    f"{sr_hint}"
                ),
                "message": (
                    f"⚠ MTF CONFLICT — 15m {act} but 1H {t1h}. "
                    f"Possible support / squeeze against shorts."
                ),
            }
        if mtf.get("conflict_bear"):
            return {
                "active": True,
                "severity": "warn",
                "side": "SELL",
                "title": "MTF CONFLICT",
                "headline": f"15m {act} vs Daily+1H bullish structure",
                "detail": "Macro trend disagrees with short entry — reduce size or wait for 1H break.",
                "message": f"⚠ MTF CONFLICT — 15m {act} vs higher-TF bullish bias.",
            }

    if "BUY" in act:
        if mtf.get("conflict_15m_vs_1h_bull") or (
            tf15.get("bias") == "bull" and tf1h.get("bias") == "bear"
        ):
            return {
                "active": True,
                "severity": "warn",
                "side": "BUY",
                "title": "MTF CONFLICT",
                "headline": f"15m {act} vs 1H {t1h} pressure",
                "detail": (
                    f"1H trend ({t1h}) may cap upside — counter-trend long risk."
                    f"{sr_hint}"
                ),
                "message": (
                    f"⚠ MTF CONFLICT — 15m {act} but 1H {t1h}. "
                    f"Possible resistance / rejection on longs."
                ),
            }
        if mtf.get("conflict_bull"):
            return {
                "active": True,
                "severity": "warn",
                "side": "BUY",
                "title": "MTF CONFLICT",
                "headline": f"15m {act} vs Daily+1H bearish structure",
                "detail": "Macro trend disagrees with long entry — wait for 1H reclaim or use smaller size.",
                "message": f"⚠ MTF CONFLICT — 15m {act} vs higher-TF bearish bias.",
            }

    return {"active": False}
