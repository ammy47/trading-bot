#!/usr/bin/env python3
"""
30-day BTC backtest optimizer — multi-preset comparison, no default changes until reported.

Run: python backtest_optimizer.py
Output: data/backtest_optimization_report.json
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

import config
from candle_patterns import summarize_row
from confidence_realism import apply_confidence_realism
from market_structure import summarize_structure
from market_type import detect_market_type
from multi_timeframe import _analyze_tf
from quality_gate import apply_quality_gate
from range_intelligence import analyze_range_intelligence
from pullback_confirmation import analyze_pullback_confirmation
from risk_levels import compute_trade_levels
from signal_quality_filter import apply_signal_quality_filter
from regime_intelligence import analyze_regime_intelligence
from trend_filter_engine import apply_trend_filter_engine
from pullback_precision_engine import apply_pullback_precision_engine
from trade_learning import analyze_failure_causes, analyze_winning_factors


@dataclass
class OptimPreset:
    name: str
    description: str = ""
    pullback_min: int = 2
    pullback_vol_quality: float = 1.05
    pullback_allow_stabilize: bool = True
    pullback_stabilize_min: float = 0.85
    pullback_reclaim_buffer: float = 0.998
    pullback_delta_min: float = 5.0
    quality_min_edge: int = 3
    quality_min_score: float = 58.0
    inv_drop_high: float = 42.0
    inv_drop_med: float = 34.0
    inv_drop_low: float = 24.0
    inv_floor_high: float = 34.0
    inv_floor_med: float = 40.0
    inv_floor_low: float = 46.0
    max_hold_high: int = 40
    max_hold_med: int = 32
    max_hold_low: int = 18
    realism_cap_08: float = 82.0
    realism_cap_05: float = 76.0
    use_trend_filter: bool = True
    use_pullback_precision: bool = True
    use_bear_pullback_v2: bool = True
    use_tp2_reach_tune: bool = True


PRESETS: list[OptimPreset] = [
    OptimPreset(
        name="before_combined_phase",
        description="Pre bear-TP2 phase (pullback precision ON, no bear v2 / TP2 tune)",
        use_trend_filter=True,
        use_pullback_precision=True,
        use_bear_pullback_v2=False,
        use_tp2_reach_tune=False,
    ),
    OptimPreset(
        name="after_combined_phase",
        description="Bear pullback v2 + TP2 reach tune (production)",
        use_trend_filter=True,
        use_pullback_precision=True,
        use_bear_pullback_v2=True,
        use_tp2_reach_tune=True,
    ),
    OptimPreset(
        name="before_pullback_fix",
        description="Trend filter ON, pullback precision OFF",
        use_trend_filter=True,
        use_pullback_precision=False,
    ),
    OptimPreset(
        name="after_pullback_fix",
        description="Trend + pullback precision ON (production)",
        use_trend_filter=True,
        use_pullback_precision=True,
        use_bear_pullback_v2=False,
        use_tp2_reach_tune=False,
    ),
    OptimPreset(
        name="before_trend_fix",
        description="Pre trend-filter baseline (Balanced Pro, filter OFF)",
        use_trend_filter=False,
        use_pullback_precision=False,
    ),
    OptimPreset(
        name="after_trend_fix",
        description="Trend filter engine ON (Balanced Pro base)",
        use_trend_filter=True,
        use_pullback_precision=False,
    ),
    OptimPreset(
        name="current_balanced",
        description="Production Balanced Pro (all filters ON)",
        use_trend_filter=True,
        use_pullback_precision=True,
        use_bear_pullback_v2=True,
        use_tp2_reach_tune=True,
    ),
    OptimPreset(
        name="conservative",
        description="Higher confirmation, fewer trades",
        pullback_min=3,
        pullback_vol_quality=1.12,
        pullback_allow_stabilize=False,
        quality_min_edge=4,
        quality_min_score=62.0,
        inv_drop_high=48.0,
        inv_drop_med=38.0,
        inv_drop_low=22.0,
        max_hold_low=14,
    ),
    OptimPreset(
        name="aggressive_balanced",
        description="More entries, faster invalidation on weak",
        pullback_min=2,
        pullback_vol_quality=1.0,
        quality_min_edge=2,
        quality_min_score=54.0,
        inv_drop_high=38.0,
        inv_drop_med=30.0,
        inv_drop_low=20.0,
        max_hold_high=36,
    ),
    OptimPreset(
        name="stability_tuned",
        description="More patience on quality, faster cut on weak",
        pullback_min=2,
        pullback_vol_quality=1.08,
        pullback_allow_stabilize=False,
        pullback_reclaim_buffer=1.001,
        pullback_delta_min=6.0,
        inv_drop_high=46.0,
        inv_drop_med=36.0,
        inv_drop_low=20.0,
        inv_floor_high=32.0,
        inv_floor_low=48.0,
        max_hold_high=44,
        max_hold_low=16,
    ),
    OptimPreset(
        name="pullback_tuned",
        description="Stricter pullback quality (target pullback_unconfirmed)",
        pullback_min=2,
        pullback_vol_quality=1.1,
        pullback_allow_stabilize=False,
        pullback_reclaim_buffer=1.002,
        pullback_delta_min=7.0,
        quality_min_edge=3,
        quality_min_score=58.0,
    ),
]


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Build higher-TF OHLCV from 15m slice (no API)."""
    from indicators import enrich_dataframe

    if len(df) < 8:
        return pd.DataFrame()
    agg = df.resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    if len(agg) < 2:
        return pd.DataFrame()
    return enrich_dataframe(agg)


@dataclass
class HtfCache:
    df_1h: pd.DataFrame
    df_4h: pd.DataFrame
    df_1d: pd.DataFrame


def build_htf_cache(df_15m: pd.DataFrame) -> HtfCache:
    """Resample full 15m series once (not per bar)."""
    return HtfCache(
        df_1h=_resample_ohlcv(df_15m, "1h"),
        df_4h=_resample_ohlcv(df_15m, "4h"),
        df_1d=_resample_ohlcv(df_15m, "1D"),
    )


def _slice_htf(htf: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame | None:
    if htf is None or len(htf) < 3:
        return None
    part = htf[htf.index <= ts]
    return part if len(part) >= 3 else None


def analyze_mtf_local(
    df_15m: pd.DataFrame,
    htf: HtfCache | None = None,
    ts: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """MTF panel from resampled 15m history only — safe for bar-by-bar replay."""
    from multi_timeframe import _trend_label

    if ts is None and len(df_15m):
        ts = df_15m.index[-1]

    tf_15 = _analyze_tf(df_15m, "15m")
    if htf is not None and ts is not None:
        df_1h = _slice_htf(htf.df_1h, ts)
        df_4h = _slice_htf(htf.df_4h, ts)
        df_1d = _slice_htf(htf.df_1d, ts)
    else:
        df_1h = _resample_ohlcv(df_15m, "1h")
        df_4h = _resample_ohlcv(df_15m, "4h")
        df_1d = _resample_ohlcv(df_15m, "1D")
    tf_1h = _analyze_tf(df_1h, "1h")
    tf_4h = _analyze_tf(df_4h, "4h")
    tf_1d = _analyze_tf(df_1d, "1d")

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
    conflict_15m_vs_1h_bull = tf_15["bias"] == "bull" and tf_1h["bias"] == "bear"
    conflict_15m_vs_1h_bear = tf_15["bias"] == "bear" and tf_1h["bias"] == "bull"
    conflict_15m_vs_4h_bull = tf_15["bias"] == "bull" and tf_4h["bias"] == "bear"
    conflict_15m_vs_4h_bear = tf_15["bias"] == "bear" and tf_4h["bias"] == "bull"

    return {
        "timeframes": {"15m": tf_15, "1h": tf_1h, "4h": tf_4h, "1d": tf_1d},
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
        "summary": f"Daily {tf_1d['trend']} · 1H {tf_1h['trend']} · 15m {tf_15['trend']}",
        "notes": [],
    }


def fetch_klines_30d() -> pd.DataFrame:
    """Paginate Binance 15m klines (~30 days)."""
    from binance_data import fetch_klines_binance

    bars_needed = 30 * 96  # 2880
    chunk = 1000
    frames: list[pd.DataFrame] = []
    end_ms: int | None = None

    while sum(len(f) for f in frames) < bars_needed:
        url_limit = min(chunk, bars_needed - sum(len(f) for f in frames) + 50)
        params_limit = chunk
        if end_ms:
            # custom fetch with endTime
            import requests

            url = f"{config.BINANCE_BASE_URL}/api/v3/klines"
            r = requests.get(
                url,
                params={
                    "symbol": config.SYMBOL,
                    "interval": config.INTERVAL,
                    "limit": chunk,
                    "endTime": end_ms,
                },
                timeout=30,
            )
            r.raise_for_status()
            raw = r.json()
            if not raw:
                break
            rows = [[int(c[0]), c[1], c[2], c[3], c[4], c[5]] for c in raw]
            df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume"])
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = df[col].astype(float)
            df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df.set_index("open_time", inplace=True)
            frames.insert(0, df.sort_index())
            end_ms = int(df.index[0].timestamp() * 1000) - 1
        else:
            df = fetch_klines_binance(limit=chunk)
            frames.append(df)
            end_ms = int(df.index[0].timestamp() * 1000) - 1
        if len(frames) > 5:
            break
        time.sleep(0.15)

    if not frames:
        df = fetch_klines_binance(limit=1000)
        return df

    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    cutoff = out.index[-1] - pd.Timedelta(days=30)
    out = out[out.index >= cutoff]
    return out


def _regime_label(row: pd.Series, structure: dict, atr_pct: float) -> str:
    state = (structure.get("market_state") or "").lower()
    vol = float(row.get("volume_ratio", 1) or 1)
    if "trend" in state and atr_pct >= 1.2:
        return "high_vol_trend"
    if "trend" in state:
        return "trending"
    if "range" in state or "chop" in state:
        return "range_chop"
    if atr_pct < 0.65:
        return "low_volatility"
    if row.get("fake_breakout") or structure.get("market_state", "").startswith("breakout"):
        return "fake_breakout_zone"
    return "mixed"


def _pullback_with_preset(
    df: pd.DataFrame,
    row: pd.Series,
    candle: dict,
    structure: dict,
    side: str,
    preset: OptimPreset,
) -> dict[str, Any]:
    """Pullback analysis with preset overrides (no global config mutation)."""
    base = analyze_pullback_confirmation(df, row, candle, structure, {}, {}, side)
    # Re-evaluate with stricter rules when preset differs
    if preset.pullback_vol_quality > 1.05 or not preset.pullback_allow_stabilize:
        confs = list(base.get("confirmations") or [])
        vol = float(row.get("volume_ratio", 1) or 1)
        filtered: list[str] = []
        for c in confs:
            cl = c.lower()
            if "stabilizing" in cl and (not preset.pullback_allow_stabilize or vol < preset.pullback_stabilize_min):
                continue
            if "volume return" in cl and vol < preset.pullback_vol_quality:
                continue
            filtered.append(c)
        quality_keys = ("volume", "delta", "rejection", "whale", "oi", "institutional")
        has_quality = any(any(k in c.lower() for k in quality_keys) for c in filtered)
        score = len(filtered)
        is_pb = base.get("is_pullback_setup", False)
        min_req = preset.pullback_min if is_pb else 1
        confirmed = (score >= min_req and has_quality) if is_pb else base.get("confirmed", False)
        base = {
            **base,
            "confirmations": filtered,
            "confirmation_score": score,
            "min_required": min_req,
            "confirmed": confirmed,
            "fake_pullback_risk": is_pb and not confirmed,
            "summary": (
                f"Pullback {score}/{min_req} (preset {preset.name})"
                if is_pb
                else base.get("summary", "")
            ),
        }
    return base


def _estimate_scores(row: pd.Series, candle: dict, structure: dict) -> tuple[float, float]:
    """PA-first score estimate from enriched bar (fast, no API)."""
    bull = 42.0
    bear = 42.0
    bull += min(28, float(row.get("candle_bull_score", 0) or 0) * 0.55)
    bear += min(28, float(row.get("candle_bear_score", 0) or 0) * 0.55)
    if bool(row.get("trend_bull")):
        bull += 10
    if bool(row.get("trend_bear")):
        bear += 10
    if bool(row.get("structure_bullish")):
        bull += 8
    if bool(row.get("structure_bearish")):
        bear += 8
    vol = float(row.get("volume_ratio", 1) or 1)
    if vol >= 1.25:
        if bool(row.get("trend_bull")):
            bull += 6
        if bool(row.get("trend_bear")):
            bear += 6
    rsi = float(row.get("rsi", 50) or 50)
    if 48 <= rsi <= 65:
        bull += 4
    if 35 <= rsi <= 52:
        bear += 4
    state = structure.get("market_state", "")
    if "bull" in state and "trend" in state:
        bull += 6
    if "bear" in state and "trend" in state:
        bear += 6
    if candle.get("fake_breakout"):
        bull -= 6
        bear -= 6
    return min(92, bull), min(92, bear)


def precompute_bar_contexts(
    df: pd.DataFrame, warmup: int = 220, htf: HtfCache | None = None
) -> list[dict[str, Any]]:
    """Shared per-bar context (computed once, reused across presets)."""
    if htf is None:
        print("  building HTF cache (1h/4h/1d)...")
        htf = build_htf_cache(df)

    contexts: list[dict[str, Any]] = []
    n = len(df)
    t0 = time.time()
    for i in range(warmup, n - 4):
        if (i - warmup) % 500 == 0 and i > warmup:
            print(f"  precompute {i - warmup}/{n - warmup - 4} ({time.time() - t0:.0f}s)...")
        slice_df = df.iloc[: i + 1]
        row = df.iloc[i]
        ts = df.index[i]
        candle = summarize_row(row)
        structure = summarize_structure(row)
        mtf = analyze_mtf_local(slice_df, htf=htf, ts=ts)
        market_type = detect_market_type(row, structure, {"sentiment": "neutral"}, mtf, {})
        bull, bear = _estimate_scores(row, candle, structure)
        atr_pct = float(row.get("atr_pct", 0.7) or 0.7)
        regime = _regime_label(row, structure, atr_pct)
        contexts.append(
            {
                "i": i,
                "row": row,
                "candle": candle,
                "structure": structure,
                "mtf": mtf,
                "market_type": market_type,
                "bull_raw": bull,
                "bear_raw": bear,
                "regime": regime,
            }
        )
    print(f"  precompute done: {len(contexts)} bars in {time.time() - t0:.1f}s")
    return contexts


def evaluate_signal_from_context(
    ctx: dict[str, Any], preset: OptimPreset, df: pd.DataFrame
) -> dict[str, Any]:
    """Apply preset-specific gates on precomputed bar context."""
    i = ctx["i"]
    slice_df = df.iloc[: i + 1]
    row = ctx["row"]
    candle = ctx["candle"]
    structure = ctx["structure"]
    mtf = ctx["mtf"]
    market_type = ctx["market_type"]
    bull, bear = ctx["bull_raw"], ctx["bear_raw"]

    research: dict[str, Any] = {
        "early_bull_confirmations": ["a", "b", "c", "d"],
        "early_bear_confirmations": [],
        "fake_breakout_risk_pct": 30 if candle.get("fake_breakout") else 15,
        "bull_score": bull,
        "bear_score": bear,
    }

    bull, bear, action, notes, _ = apply_confidence_realism(
        bull, bear, row, candle, research, mtf, market_type, smart_money={}
    )
    research["bull_score"] = bull
    research["bear_score"] = bear

    pb_bull = _pullback_with_preset(df, row, candle, structure, "bull", preset)
    pb_bear = _pullback_with_preset(df, row, candle, structure, "bear", preset)
    ri = analyze_range_intelligence(row, candle, structure, {}, float(row["close"]), market_type)
    research["pullback_bull"] = pb_bull
    research["pullback_bear"] = pb_bear

    side_pb = pb_bull if bull >= bear else pb_bear
    vol = float(row.get("volume_ratio", 1) or 1)
    mi = {
        "bull_edge_count": 3 + (1 if vol >= 1.1 else 0),
        "bear_edge_count": 3,
        "quality_score": 60 + min(15, float(row.get("momentum_score", 0) or 0) * 0.15),
    }

    old_edge, old_score = config.QUALITY_MIN_EDGE_FACTORS, config.QUALITY_MIN_SCORE
    config.QUALITY_MIN_EDGE_FACTORS = preset.quality_min_edge
    config.QUALITY_MIN_SCORE = preset.quality_min_score
    conf = bull if bull >= bear else bear
    action = "BUY" if bull >= bear and bull >= config.CONFIDENCE_TRADE else (
        "SELL" if bear > bull and bear >= config.CONFIDENCE_TRADE else "WAIT"
    )
    if bull >= config.CONFIDENCE_WATCHLIST and bull > bear and action == "WAIT":
        action = "WATCHLIST BUY"
    elif bear >= config.CONFIDENCE_WATCHLIST and bear > bull and action == "WAIT":
        action = "WATCHLIST SELL"

    action, conf, qmeta = apply_quality_gate(
        action, conf, bull, bear, research, mi, {"block_bull": False, "block_bear": False}, {}, {}
    )

    regime_intel = analyze_regime_intelligence(row, structure, market_type, candle, ri)
    research["regime_intelligence"] = regime_intel

    action, conf, bull, bear, _tf = apply_trend_filter_engine(
        action,
        conf,
        bull,
        bear,
        df=slice_df,
        row=row,
        candle=candle,
        structure=structure,
        research=research,
        derivatives={},
        smart_money={},
        market_type=market_type,
        regime_intel=regime_intel,
        forming_intel={},
        enabled=preset.use_trend_filter,
    )
    research["trend_filter"] = _tf

    action, conf, bull, bear, _pb = apply_pullback_precision_engine(
        action,
        conf,
        bull,
        bear,
        df=slice_df,
        row=row,
        candle=candle,
        structure=structure,
        derivatives={},
        smart_money={},
        market_type=market_type,
        enabled=preset.use_pullback_precision,
    )
    research["pullback_precision"] = _pb

    action, conf, sq = apply_signal_quality_filter(
        action, conf, bull, bear, row, candle, structure, research, side_pb, ri, market_type
    )
    config.QUALITY_MIN_EDGE_FACTORS = old_edge
    config.QUALITY_MIN_SCORE = old_score

    setup_key = _setup_key(structure, side_pb, sq.get("tier", "medium"))

    return {
        "action": action,
        "confidence": conf,
        "bull": bull,
        "bear": bear,
        "tier": sq.get("tier", "medium"),
        "regime": ctx["regime"],
        "structure": structure,
        "market_type": market_type,
        "pullback": side_pb,
        "quality_meta": sq,
        "setup_key": setup_key,
        "row": row,
        "candle": candle,
    }


def _setup_key(structure: dict, pullback: dict, tier: str) -> str:
    state = (structure.get("market_state") or "unknown").lower()
    pb = "pb_ok" if pullback.get("confirmed") else "pb_unconfirmed"
    if pullback.get("is_pullback_setup"):
        return f"pullback_{pb}|{state}|{tier}"
    if "breakout" in state:
        return f"breakout|{state}|{tier}"
    if "trend" in state:
        return f"trend|{state}|{tier}"
    if "range" in state or "chop" in state:
        return f"range|{state}|{tier}"
    return f"mixed|{state}|{tier}"


def evaluate_signal(
    df: pd.DataFrame,
    i: int,
    preset: OptimPreset,
) -> dict[str, Any]:
    row = df.iloc[i]
    candle = summarize_row(row)
    structure = summarize_structure(row)
    mtf = analyze_mtf_local(df.iloc[: i + 1])
    market_type = detect_market_type(row, structure, {"sentiment": "neutral"}, mtf, {})
    bull, bear = _estimate_scores(row, candle, structure)
    return evaluate_signal_from_context(
        {
            "i": i,
            "row": row,
            "candle": candle,
            "structure": structure,
            "mtf": mtf,
            "market_type": market_type,
            "bull_raw": bull,
            "bear_raw": bear,
            "regime": _regime_label(row, structure, float(row.get("atr_pct", 0.7) or 0.7)),
        },
        preset,
        df,
    )


def _inv_params(tier: str, entry_conf: float, preset: OptimPreset) -> dict[str, float]:
    if tier == "high" or entry_conf >= config.CONFIDENCE_STRONG:
        return {"drop": preset.inv_drop_high, "floor": preset.inv_floor_high, "max_hold": preset.max_hold_high}
    if tier == "low" or entry_conf < config.CONFIDENCE_TRADE + 2:
        return {"drop": preset.inv_drop_low, "floor": preset.inv_floor_low, "max_hold": preset.max_hold_low}
    return {"drop": preset.inv_drop_med, "floor": preset.inv_floor_med, "max_hold": preset.max_hold_med}


def simulate_trade(
    df: pd.DataFrame,
    entry_i: int,
    sig: dict[str, Any],
    preset: OptimPreset,
) -> dict[str, Any]:
    action = sig["action"]
    if not any(x in action for x in ("BUY", "SELL")) or "WATCHLIST" in action:
        return {}
    row = sig["row"]
    side = "BUY" if "BUY" in action else "SELL"
    entry, sl, tp1, tp2, rr = compute_trade_levels(
        row, action.replace("STRONG ", ""), float(row["close"]), sig["structure"], sig["market_type"]
    )
    if not entry or not sl or not tp1:
        return {}

    tier = sig.get("tier", "medium")
    entry_conf = float(sig.get("confidence", 70))
    inv = _inv_params(tier, entry_conf, preset)
    max_j = min(entry_i + inv["max_hold"], len(df) - 1)

    tp1_hit = tp2_hit = False
    exit_reason = "timeout"
    exit_i = max_j
    points = 0.0

    for j in range(entry_i + 1, max_j + 1):
        bar = df.iloc[j]
        hi, lo, cl = float(bar["high"]), float(bar["low"]), float(bar["close"])
        bar_candle = summarize_row(bar)
        bar_struct = summarize_structure(bar)
        bull_j, bear_j = _estimate_scores(bar, bar_candle, bar_struct)
        live_conf = bull_j if side == "BUY" else bear_j
        if float(bar.get("volume_ratio", 1) or 1) < 0.85:
            live_conf -= 8
        if "chop" in str(bar_struct.get("market_state", "")):
            live_conf -= 6
        if side == "BUY" and bear_j > bull_j + 6:
            live_conf -= 5
        if side == "SELL" and bull_j > bear_j + 6:
            live_conf -= 5
        live_conf = max(0, live_conf)
        drop = entry_conf - live_conf

        if side == "BUY":
            cur_pts = cl - entry
            if lo <= sl:
                exit_reason, points, exit_i = "sl_hit", round(sl - entry, 2), j
                break
            if hi >= tp2:
                tp1_hit = tp2_hit = True
                exit_reason, points, exit_i = "tp2_hit", tp2 - entry, j
                break
            if hi >= tp1:
                tp1_hit = True
            in_profit = cur_pts >= 80
            if not in_profit and (
                (drop >= inv["drop"] and live_conf < inv["floor"])
                or live_conf < inv["floor"] - 4
            ):
                exit_reason, points, exit_i = "invalidated", cl - entry, j
                break
        else:
            cur_pts = entry - cl
            if hi >= sl:
                exit_reason, points, exit_i = "sl_hit", entry - sl, j
                break
            if lo <= tp2:
                tp1_hit = tp2_hit = True
                exit_reason, points, exit_i = "tp2_hit", entry - tp2, j
                break
            if lo <= tp1:
                tp1_hit = True
            in_profit = cur_pts >= 80
            if not in_profit and (
                (drop >= inv["drop"] and live_conf < inv["floor"])
                or live_conf < inv["floor"] - 4
            ):
                exit_reason, points, exit_i = "invalidated", entry - cl, j
                break

    if exit_reason == "timeout":
        cl = float(df.iloc[max_j]["close"])
        points = (cl - entry) if side == "BUY" else (entry - cl)
        if abs(points) < 20:
            exit_reason = "invalidated"

    outcome = "win" if tp1_hit or tp2_hit else ("loss" if exit_reason in ("sl_hit", "invalidated") else "loss")
    if tp1_hit or tp2_hit:
        outcome = "win"

    return {
        "entry_i": entry_i,
        "exit_i": exit_i,
        "action": action,
        "side": side,
        "confidence": entry_conf,
        "tier": tier,
        "regime": sig["regime"],
        "setup_key": sig.get("setup_key", "unknown"),
        "market_state": sig["structure"].get("market_state", ""),
        "pullback_confirmed": sig["pullback"].get("confirmed", False),
        "volume_ratio": float(row.get("volume_ratio", 1) or 1),
        "outcome": outcome,
        "exit_reason": exit_reason,
        "tp1_hit": tp1_hit,
        "tp2_hit": tp2_hit,
        "points": round(points, 2),
        "entry": entry,
    }


def run_preset(
    df: pd.DataFrame,
    preset: OptimPreset,
    contexts: list[dict[str, Any]] | None = None,
    warmup: int = 220,
) -> dict[str, Any]:
    old_bear = config.BEAR_PULLBACK_STRICT_ENABLED
    old_tp2 = config.TP2_REACH_TUNE_ENABLED
    config.BEAR_PULLBACK_STRICT_ENABLED = preset.use_bear_pullback_v2
    config.TP2_REACH_TUNE_ENABLED = preset.use_tp2_reach_tune

    trades: list[dict] = []
    active_until = -1
    signals = Counter()
    regime_counts = Counter()
    setup_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"trades": 0, "wins": 0, "points": 0.0, "losses": 0}
    )

    bar_contexts = contexts if contexts is not None else [
        {
            "i": i,
            "row": df.iloc[i],
            "candle": summarize_row(df.iloc[i]),
            "structure": summarize_structure(df.iloc[i]),
            "mtf": analyze_mtf_local(df.iloc[: i + 1]),
            "market_type": detect_market_type(
                df.iloc[i],
                summarize_structure(df.iloc[i]),
                {"sentiment": "neutral"},
                analyze_mtf_local(df.iloc[: i + 1]),
                {},
            ),
            "bull_raw": _estimate_scores(
                df.iloc[i], summarize_row(df.iloc[i]), summarize_structure(df.iloc[i])
            )[0],
            "bear_raw": _estimate_scores(
                df.iloc[i], summarize_row(df.iloc[i]), summarize_structure(df.iloc[i])
            )[1],
            "regime": _regime_label(
                df.iloc[i],
                summarize_structure(df.iloc[i]),
                float(df.iloc[i].get("atr_pct", 0.7) or 0.7),
            ),
            "slice_df": df.iloc[: i + 1],
        }
        for i in range(warmup, len(df) - 4)
    ]

    for ctx in bar_contexts:
        i = ctx["i"]
        if i <= active_until:
            continue
        sig = evaluate_signal_from_context(ctx, preset, df)
        act = sig["action"]
        signals[act] += 1
        regime_counts[sig["regime"]] += 1

        is_trade = any(x in act for x in ("BUY", "SELL")) and "WATCHLIST" not in act
        if not is_trade:
            continue

        tr = simulate_trade(df, i, sig, preset)
        if not tr:
            continue
        trades.append(tr)
        active_until = tr["exit_i"]
        sk = tr.get("setup_key", "unknown")
        setup_stats[sk]["trades"] += 1
        setup_stats[sk]["points"] += tr["points"]
        if tr["outcome"] == "win":
            setup_stats[sk]["wins"] += 1
        else:
            setup_stats[sk]["losses"] += 1

    closed = trades
    wins = [t for t in closed if t["outcome"] == "win"]
    losses = [t for t in closed if t["outcome"] == "loss"]
    inv = sum(1 for t in closed if t["exit_reason"] == "invalidated")
    sl = sum(1 for t in closed if t["exit_reason"] == "sl_hit")
    tp2 = sum(1 for t in closed if t["tp2_hit"])
    tp1 = sum(1 for t in closed if t["tp1_hit"])
    gross_win = sum(t["points"] for t in wins if t["points"] > 0)
    gross_loss = abs(sum(t["points"] for t in losses if t["points"] < 0))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    decided = len(wins) + len(losses)
    wr = round(len(wins) / decided * 100, 1) if decided else 0.0
    inv_pct = round(inv / len(closed) * 100, 1) if closed else 0.0
    tp2_pct = round(tp2 / len(closed) * 100, 1) if closed else 0.0

    regime_wr: dict[str, float] = {}
    by_regime = defaultdict(list)
    for t in closed:
        by_regime[t["regime"]].append(t)
    for reg, ts in by_regime.items():
        w = sum(1 for x in ts if x["outcome"] == "win")
        regime_wr[reg] = round(w / len(ts) * 100, 1) if ts else 0.0

    fail_causes = Counter()
    win_factors = Counter()
    for t in losses:
        rec = {
            "action": t["action"],
            "market_state": t["market_state"],
            "volume_ratio": t["volume_ratio"],
            "fake_breakout": False,
            "exit_reason": t["exit_reason"],
        }
        active = {
            "research": {
                "pullback_confirmation": {"confirmed": t["pullback_confirmed"], "is_pullback_setup": "retest" in t["market_state"]},
            }
        }
        for c in analyze_failure_causes(rec, active, t["exit_reason"]):
            fail_causes[c] += 1
    for t in wins:
        rec = {"action": t["action"], "volume_ratio": t["volume_ratio"], "tp2_hit": t["tp2_hit"]}
        for f in analyze_winning_factors(rec, {"research": {"pullback_confirmation": {"confirmed": t["pullback_confirmed"]}}}):
            win_factors[f] += 1

    unconfirmed_losses = sum(
        1 for t in losses if not t["pullback_confirmed"] and "retest" in t.get("market_state", "")
    )

    setup_ranked = []
    for sk, st in setup_stats.items():
        if st["trades"] < 3:
            continue
        wr_s = round(st["wins"] / st["trades"] * 100, 1)
        setup_ranked.append(
            {
                "setup": sk,
                "trades": st["trades"],
                "win_rate": wr_s,
                "total_points": round(st["points"], 2),
                "avg_points": round(st["points"] / st["trades"], 2),
            }
        )
    setup_ranked.sort(key=lambda x: x["total_points"], reverse=True)
    best_setup = setup_ranked[0] if setup_ranked else None
    worst_setup = min(setup_ranked, key=lambda x: x["total_points"]) if setup_ranked else None

    regime_pts: dict[str, float] = {}
    for reg, ts in by_regime.items():
        regime_pts[reg] = round(sum(x["points"] for x in ts), 2)
    best_regime = max(regime_pts, key=regime_pts.get) if regime_pts else None
    worst_regime = min(regime_pts, key=regime_pts.get) if regime_pts else None

    result_payload = {
        "preset": preset.name,
        "description": preset.description,
        "total_trades": len(closed),
        "win_rate_pct": wr,
        "invalidation_pct": inv_pct,
        "invalidations": inv,
        "sl_hits": sl,
        "tp1_hit_pct": round(tp1 / len(closed) * 100, 1) if closed else 0,
        "tp2_hit_pct": tp2_pct,
        "profit_factor": pf,
        "total_points": round(sum(t["points"] for t in closed), 2),
        "avg_points": round(sum(t["points"] for t in closed) / len(closed), 2) if closed else 0,
        "regime_distribution": dict(regime_counts),
        "regime_win_rate": regime_wr,
        "top_sl_causes": fail_causes.most_common(5),
        "top_tp2_factors": win_factors.most_common(5),
        "pullback_unconfirmed_losses": unconfirmed_losses,
        "signal_mix": dict(signals),
        "best_setup": best_setup,
        "worst_setup": worst_setup,
        "setup_breakdown": setup_ranked[:8],
        "best_regime": best_regime,
        "worst_regime": worst_regime,
        "regime_points": regime_pts,
        "targets_met": {
            "win_rate_55_68": 55 <= wr <= 68,
            "invalidation_under_20": inv_pct < 20,
            "tp2_over_35": tp2_pct >= 35,
            "profit_factor_over_1_5": pf >= 1.5,
            "min_50_trades": len(closed) >= 50,
            "win_rate_over_45": wr >= 45,
            "profit_factor_over_1_2": pf >= 1.2,
            "win_rate_over_41": wr >= 41,
            "profit_factor_over_1_3": pf >= 1.3,
            "win_rate_over_42": wr >= 42,
            "profit_factor_over_1_25": pf >= 1.25,
            "tp2_over_30": tp2_pct >= 30,
        },
    }
    config.BEAR_PULLBACK_STRICT_ENABLED = old_bear
    config.TP2_REACH_TUNE_ENABLED = old_tp2
    return result_payload


def learning_report(all_results: list[dict]) -> dict[str, Any]:
    before_combined = next((r for r in all_results if r["preset"] == "before_combined_phase"), None)
    after_combined = next(
        (r for r in all_results if r["preset"] in ("after_combined_phase", "current_balanced")),
        None,
    )
    before_pb = next((r for r in all_results if r["preset"] == "before_pullback_fix"), None)
    after_pb = next(
        (r for r in all_results if r["preset"] in ("after_pullback_fix", "current_balanced")),
        None,
    )
    before = next((r for r in all_results if r["preset"] == "before_trend_fix"), None)
    after = next(
        (r for r in all_results if r["preset"] in ("after_trend_fix", "current_balanced")),
        all_results[0] if all_results else None,
    )
    base = after_combined or after_pb or after or (all_results[0] if all_results else {})
    best_wr = max(all_results, key=lambda x: x["win_rate_pct"])
    best_pf = max(all_results, key=lambda x: x["profit_factor"])
    lowest_inv = min(all_results, key=lambda x: x["invalidation_pct"])

    # Score presets: prioritize PF and WR while penalizing high invalidation
    def _score(r: dict) -> float:
        inv_pen = max(0, r["invalidation_pct"] - 18) * 0.8
        trade_pen = max(0, 50 - r["total_trades"]) * 0.5
        return r["profit_factor"] * 10 + r["win_rate_pct"] * 0.4 - inv_pen - trade_pen

    ranked = sorted(all_results, key=_score, reverse=True)
    recommended = ranked[0]["preset"] if ranked else base["preset"]

    proposals = []
    if base["invalidation_pct"] > 20:
        st = next((r for r in all_results if r["preset"] == "stability_tuned"), None)
        proposals.append(
            {
                "id": "inv_patience_high",
                "suggestion": "Increase high-tier invalidation drop to 46 (+4) — hold quality trades longer",
                "evidence": (
                    f"baseline invalidation {base['invalidation_pct']}%"
                    + (f" vs stability_tuned {st['invalidation_pct']}%" if st else "")
                ),
                "max_adjust_pct": 5,
                "status": "proposal_only",
            }
        )
    elif base["win_rate_pct"] < 55:
        proposals.append(
            {
                "id": "entry_quality_over_exit",
                "suggestion": "Prioritize entry filters over exit tuning — WR gap is structural, not invalidation",
                "evidence": f"baseline WR {base['win_rate_pct']}% with invalidation {base['invalidation_pct']}%",
                "status": "proposal_only",
            }
        )

    worst = (base.get("worst_setup") or {}).get("setup", "")
    if "pullback" in worst and base["win_rate_pct"] < 50:
        pb = next((r for r in all_results if r["preset"] == "pullback_tuned"), None)
        proposals.append(
            {
                "id": "pullback_vol_quality",
                "suggestion": "Stricter pullback: vol quality 1.08–1.10, reclaim buffer 1.002, delta min 7",
                "evidence": f"worst setup {worst}; pullback_tuned WR {pb['win_rate_pct'] if pb else 'n/a'}%",
                "max_adjust_pct": 5,
                "status": "proposal_only",
            }
        )

    if base.get("worst_regime") == "low_volatility":
        proposals.append(
            {
                "id": "low_vol_gate",
                "suggestion": "Block or downgrade HIGH-tier entries when atr_pct < 0.65 and volume_ratio < 1.0",
                "evidence": f"low_volatility regime PnL {base.get('regime_points', {}).get('low_volatility')} pts",
                "status": "proposal_only",
            }
        )

    top_sl = base.get("top_sl_causes") or []
    if top_sl and top_sl[0][0] == "general_stop_loss":
        proposals.append(
            {
                "id": "sl_weak_volume_combo",
                "suggestion": "Require volume_ratio >= 1.05 for trend continuation entries (reduce SL rate)",
                "evidence": f"top SL causes: {top_sl[:3]}",
                "status": "proposal_only",
            }
        )

    if base["tp2_hit_pct"] < 35:
        proposals.append(
            {
                "id": "tp2_extension",
                "suggestion": "Review ATR TP2 multiplier in low-vol — TP2 hit {0}% vs 35% target".format(
                    base["tp2_hit_pct"]
                ),
                "evidence": f"baseline TP2 {base['tp2_hit_pct']}% across {base['total_trades']} trades",
                "status": "proposal_only",
            }
        )

    return {
        "best_win_rate_preset": best_wr["preset"],
        "best_profit_factor_preset": best_pf["preset"],
        "lowest_invalidation_preset": lowest_inv["preset"],
        "before_trend_fix": before,
        "after_trend_fix": after,
        "trend_fix_delta": (
            {
                "win_rate_delta": round((after or base)["win_rate_pct"] - before["win_rate_pct"], 1),
                "pf_delta": round((after or base)["profit_factor"] - before["profit_factor"], 2),
                "trades_delta": (after or base)["total_trades"] - before["total_trades"],
                "trending_wr_before": (before.get("regime_win_rate") or {}).get("trending"),
                "trending_wr_after": ((after or base).get("regime_win_rate") or {}).get("trending"),
            }
            if before and after
            else None
        ),
        "before_pullback_fix": before_pb,
        "after_pullback_fix": after_pb,
        "pullback_fix_delta": (
            {
                "win_rate_delta": round(after_pb["win_rate_pct"] - before_pb["win_rate_pct"], 1),
                "pf_delta": round(after_pb["profit_factor"] - before_pb["profit_factor"], 2),
                "tp2_delta": round(after_pb["tp2_hit_pct"] - before_pb["tp2_hit_pct"], 1),
                "trades_delta": after_pb["total_trades"] - before_pb["total_trades"],
            }
            if before_pb and after_pb
            else None
        ),
        "before_combined_phase": before_combined,
        "after_combined_phase": after_combined,
        "combined_phase_delta": (
            {
                "win_rate_delta": round(after_combined["win_rate_pct"] - before_combined["win_rate_pct"], 1),
                "pf_delta": round(after_combined["profit_factor"] - before_combined["profit_factor"], 2),
                "tp2_delta": round(after_combined["tp2_hit_pct"] - before_combined["tp2_hit_pct"], 1),
                "inv_delta": round(after_combined["invalidation_pct"] - before_combined["invalidation_pct"], 1),
                "trades_delta": after_combined["total_trades"] - before_combined["total_trades"],
            }
            if before_combined and after_combined
            else None
        ),
        "baseline": {
            "preset": base["preset"],
            "best_setup": base.get("best_setup"),
            "worst_setup": base.get("worst_setup"),
            "best_regime": base.get("best_regime"),
            "worst_regime": base.get("worst_regime"),
            "top_sl_causes": base.get("top_sl_causes"),
            "top_tp2_factors": base.get("top_tp2_factors"),
        },
        "recommended_preset": recommended,
        "tuning_proposals": proposals,
        "comparison_table": [
            {
                "preset": r["preset"],
                "trades": r["total_trades"],
                "win_rate": r["win_rate_pct"],
                "invalidation_pct": r["invalidation_pct"],
                "tp2_pct": r["tp2_hit_pct"],
                "profit_factor": r["profit_factor"],
                "avg_points": r["avg_points"],
                "targets_met": sum(r["targets_met"].values()),
            }
            for r in all_results
        ],
    }


def main() -> None:
    from indicators import enrich_dataframe
    from candle_patterns import enrich_candles

    print("Fetching 30-day BTCUSDT 15m klines...")
    cache_path = "data/backtest_klines_30d.pkl"
    import os
    import pickle

    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            raw = pickle.load(f)
        print(f"Loaded cache: {cache_path}")
    else:
        raw = fetch_klines_30d()
        with open(cache_path, "wb") as f:
            pickle.dump(raw, f)
        print(f"Cached klines: {cache_path}")

    df = enrich_candles(enrich_dataframe(raw))
    print(f"Bars loaded: {len(df)} from {df.index[0]} to {df.index[-1]}")

    print("Precomputing bar contexts (once)...")
    htf = build_htf_cache(df)
    contexts = precompute_bar_contexts(df, htf=htf)

    results = []
    for preset in PRESETS:
        print(f"Running preset: {preset.name}...")
        t0 = time.time()
        results.append(run_preset(df, preset, contexts=contexts))
        print(f"  done in {time.time() - t0:.1f}s — trades={results[-1]['total_trades']}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bars": len(df),
        "period_start": str(df.index[0]),
        "period_end": str(df.index[-1]),
        "presets": results,
        "learning_report": learning_report(results),
        "target_ranges": {
            "win_rate": "55-68%",
            "invalidation": "<20%",
            "tp2": "35%+",
            "profit_factor": ">1.5",
            "min_trades": 50,
            "trend_fix_win_rate": ">45%",
            "trend_fix_profit_factor": ">1.2",
            "pullback_fix_win_rate": ">42%",
            "pullback_fix_profit_factor": ">1.25",
            "pullback_fix_tp2": ">30%",
        },
        "note": "Pullback precision phase — Balanced Pro base; before vs after comparison",
    }

    path = "data/backtest_optimization_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n=== COMBINED PHASE: BEFORE vs AFTER ===")
    lr = report["learning_report"]
    if lr.get("before_combined_phase") and lr.get("after_combined_phase"):
        b, a = lr["before_combined_phase"], lr["after_combined_phase"]
        d = lr.get("combined_phase_delta") or {}
        print(
            f"BEFORE  trades={b['total_trades']:3} WR={b['win_rate_pct']:5.1f}% "
            f"PF={b['profit_factor']:4.2f} TP2={b['tp2_hit_pct']:5.1f}% INV={b['invalidation_pct']:5.1f}%"
        )
        print(
            f"AFTER   trades={a['total_trades']:3} WR={a['win_rate_pct']:5.1f}% "
            f"PF={a['profit_factor']:4.2f} TP2={a['tp2_hit_pct']:5.1f}% INV={a['invalidation_pct']:5.1f}%"
        )
        td = d.get("trades_delta", 0)
        print(
            f"DELTA   WR {d.get('win_rate_delta', 0):+.1f}% | PF {d.get('pf_delta', 0):+.2f} | "
            f"TP2 {d.get('tp2_delta', 0):+.1f}% | INV {d.get('inv_delta', 0):+.1f}% | trades {td:+d}"
        )

    print("\n=== PULLBACK FIX: BEFORE vs AFTER ===")
    if lr.get("before_pullback_fix") and lr.get("after_pullback_fix"):
        b, a = lr["before_pullback_fix"], lr["after_pullback_fix"]
        d = lr.get("pullback_fix_delta") or {}
        print(
            f"BEFORE  trades={b['total_trades']:3} WR={b['win_rate_pct']:5.1f}% "
            f"PF={b['profit_factor']:4.2f} TP2={b['tp2_hit_pct']:5.1f}%"
        )
        print(
            f"AFTER   trades={a['total_trades']:3} WR={a['win_rate_pct']:5.1f}% "
            f"PF={a['profit_factor']:4.2f} TP2={a['tp2_hit_pct']:5.1f}%"
        )
        td = d.get("trades_delta", 0)
        print(
            f"DELTA   WR {d.get('win_rate_delta', 0):+.1f}% | PF {d.get('pf_delta', 0):+.2f} | "
            f"TP2 {d.get('tp2_delta', 0):+.1f}% | trades {td:+d}"
        )

    print("\n=== TREND FIX: BEFORE vs AFTER ===")
    if lr.get("before_trend_fix") and lr.get("after_trend_fix"):
        b, a = lr["before_trend_fix"], lr["after_trend_fix"]
        d = lr.get("trend_fix_delta") or {}
        print(
            f"BEFORE  trades={b['total_trades']:3} WR={b['win_rate_pct']:5.1f}% "
            f"PF={b['profit_factor']:4.2f} trending_WR={(b.get('regime_win_rate') or {}).get('trending', 'n/a')}"
        )
        print(
            f"AFTER   trades={a['total_trades']:3} WR={a['win_rate_pct']:5.1f}% "
            f"PF={a['profit_factor']:4.2f} trending_WR={(a.get('regime_win_rate') or {}).get('trending', 'n/a')}"
        )
        td = d.get("trades_delta", 0)
        print(
            f"DELTA   WR {d.get('win_rate_delta', 0):+.1f}% | PF {d.get('pf_delta', 0):+.2f} | "
            f"trades {td:+d}"
        )

    print("\n=== FULL COMPARISON ===")
    for row in report["learning_report"]["comparison_table"]:
        print(
            f"{row['preset']:22} trades={row['trades']:3} WR={row['win_rate']:5.1f}% "
            f"INV={row['invalidation_pct']:5.1f}% TP2={row['tp2_pct']:5.1f}% PF={row['profit_factor']:4.2f} "
            f"targets={row['targets_met']}/5"
        )
    print(f"\nReport: {path}")
    lr = report["learning_report"]
    print(f"Recommended: {lr['recommended_preset']}")
    print(f"Best WR: {lr['best_win_rate_preset']} | Lowest INV: {lr['lowest_invalidation_preset']}")
    bl = lr.get("baseline") or {}
    if bl.get("best_setup"):
        print(f"Best setup (baseline): {bl['best_setup']}")
    if bl.get("worst_setup"):
        print(f"Worst setup (baseline): {bl['worst_setup']}")
    if bl.get("best_regime"):
        print(f"Best regime: {bl['best_regime']} | Worst: {bl.get('worst_regime')}")


if __name__ == "__main__":
    main()
