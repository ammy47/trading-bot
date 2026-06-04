"""
Advanced market memory — weighted 7-day lookback + persistent major zones.

Weights: 24h 45% | 3d 30% | 5d 15% | all-time 10%
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

import config

_MEMORY_FILE = getattr(config, "MEMORY_ZONE_FILE", "data/market_memory.json")
_BARS_PER_HOUR = 4  # 15m


def _ensure_data_dir() -> None:
    folder = os.path.dirname(_MEMORY_FILE)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _load_store() -> dict:
    _ensure_data_dir()
    if not os.path.exists(_MEMORY_FILE):
        return {"zones": [], "updated_at": None}
    try:
        with open(_MEMORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {"zones": []}
    except (json.JSONDecodeError, OSError):
        return {"zones": []}


def _save_store(data: dict) -> None:
    _ensure_data_dir()
    with open(_MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _slice_hours(df: pd.DataFrame, hours: float) -> pd.DataFrame:
    if df.empty:
        return df
    end = df.index[-1]
    start = end - timedelta(hours=hours)
    return df[df.index >= start].copy()


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 2:
        return float(df["close"].iloc[-1]) * 0.008
    if "atr" in df.columns and not pd.isna(df["atr"].iloc[-1]):
        return float(df["atr"].iloc[-1])
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


def _psychological_levels(price: float, span_pct: float = 0.06) -> list[float]:
    """Round-number liquidity magnets (BTC)."""
    if price <= 0:
        return []
    step = 500.0 if price < 50_000 else 1000.0
    center = round(price / step) * step
    levels = []
    for mult in range(-8, 9):
        lv = center + mult * step
        if abs(lv - price) / price <= span_pct:
            levels.append(lv)
    return levels


def _swing_indices(series: pd.Series, order: int = 3, mode: str = "high") -> list[int]:
    vals = series.values
    n = len(vals)
    out: list[int] = []
    for i in range(order, n - order):
        window = vals[i - order : i + order + 1]
        if mode == "high" and vals[i] == window.max() and vals[i] > vals[i - 1]:
            out.append(i)
        elif mode == "low" and vals[i] == window.min() and vals[i] < vals[i - 1]:
            out.append(i)
    return out


def _cluster_levels(prices: list[float], tolerance: float) -> list[dict]:
    if not prices:
        return []
    prices = sorted(prices)
    clusters: list[list[float]] = []
    for p in prices:
        placed = False
        for cluster in clusters:
            if abs(p - cluster[0]) <= tolerance:
                cluster.append(p)
                placed = True
                break
        if not placed:
            clusters.append([p])
    out = []
    for cluster in clusters:
        center = float(np.mean(cluster))
        out.append({"price": round(center, 2), "touches": len(cluster)})
    out.sort(key=lambda x: x["touches"], reverse=True)
    return out


def _count_defends(df: pd.DataFrame, level: float, band: float, kind: str) -> int:
    """Distinct tests of a level (debounced — not every bar)."""
    touches = 0
    last_touch = -99
    for i in range(2, len(df)):
        if i - last_touch < 4:
            continue
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        lo, hi, cl = float(row["low"]), float(row["high"]), float(row["close"])
        if kind == "support":
            tested = lo <= level + band and lo >= level - band
            bounced = cl > level + band * 0.3
            approached = float(prev["low"]) > level + band
            if tested and bounced and approached:
                touches += 1
                last_touch = i
        else:
            tested = hi >= level - band and hi <= level + band
            rejected = cl < level - band * 0.3
            approached = float(prev["high"]) < level - band
            if tested and rejected and approached:
                touches += 1
                last_touch = i
    return touches


def _analyze_window(df: pd.DataFrame, live_price: float, band: float) -> dict[str, Any]:
    if len(df) < 20:
        return {
            "buyer_zones": [],
            "seller_zones": [],
            "range_low": live_price * 0.99,
            "range_high": live_price * 1.01,
            "trend": "unclear",
            "failed_breakouts": 0,
            "failed_breakdowns": 0,
            "liquidity_grabs": 0,
            "bull_bias": 50.0,
            "bear_bias": 50.0,
        }

    highs = df["high"].astype(float)
    lows = df["low"].astype(float)
    closes = df["close"].astype(float)
    vol = df["volume"].astype(float) if "volume" in df.columns else pd.Series([1.0] * len(df))

    sh_idx = _swing_indices(highs, order=3, mode="high")
    sl_idx = _swing_indices(lows, order=3, mode="low")
    res_prices = [float(highs.iloc[i]) for i in sh_idx]
    sup_prices = [float(lows.iloc[i]) for i in sl_idx]

    res_clusters = _cluster_levels(res_prices, band)
    sup_clusters = _cluster_levels(sup_prices, band)

    buyer_zones: list[dict] = []
    seller_zones: list[dict] = []

    for c in sup_clusters[:8]:
        touches = _count_defends(df, c["price"], band, "support")
        total = max(touches, c["touches"])
        if total >= 2:
            buyer_zones.append(
                {
                    "price": c["price"],
                    "touches": total,
                    "label": "STRONG BUYER ZONE"
                    if total >= config.MEMORY_MIN_TOUCHES_STRONG
                    else "buyer zone",
                }
            )

    for c in res_clusters[:8]:
        touches = _count_defends(df, c["price"], band, "reject")
        total = max(touches, c["touches"])
        if total >= 2:
            seller_zones.append(
                {
                    "price": c["price"],
                    "touches": total,
                    "label": "STRONG SELLER ZONE"
                    if total >= config.MEMORY_MIN_TOUCHES_STRONG
                    else "seller zone",
                }
            )

    buyer_zones.sort(key=lambda x: x["touches"], reverse=True)
    seller_zones.sort(key=lambda x: x["touches"], reverse=True)

    range_low = float(lows.tail(min(len(lows), 96 * 5)).min())
    range_high = float(highs.tail(min(len(highs), 96 * 5)).max())
    range_pct = (range_high - range_low) / live_price * 100 if live_price else 0

    # Trend: close vs 48-bar mean
    ma = float(closes.tail(48).mean()) if len(closes) >= 48 else float(closes.mean())
    if live_price > ma * 1.004:
        trend = "bullish"
    elif live_price < ma * 0.996:
        trend = "bearish"
    else:
        trend = "ranging"

    failed_breakouts = 0
    failed_breakdowns = 0
    for i in range(5, len(df) - 1):
        row = df.iloc[i]
        if float(row["high"]) > range_high * 0.998 and float(row["close"]) < range_high * 0.995:
            failed_breakouts += 1
        if float(row["low"]) < range_low * 1.002 and float(row["close"]) > range_low * 1.005:
            failed_breakdowns += 1

    liquidity_grabs = 0
    if "fake_breakout" in df.columns:
        liquidity_grabs = int(df["fake_breakout"].fillna(False).astype(bool).sum())
    else:
        for i in range(3, len(df)):
            row = df.iloc[i]
            wick_up = float(row["high"]) - max(float(row["open"]), float(row["close"]))
            wick_dn = min(float(row["open"]), float(row["close"])) - float(row["low"])
            body = abs(float(row["close"]) - float(row["open"])) + 1e-9
            if wick_up > body * 1.8 and float(row["close"]) < float(row["high"]) * 0.998:
                liquidity_grabs += 1
            if wick_dn > body * 1.8 and float(row["close"]) > float(row["low"]) * 1.002:
                liquidity_grabs += 1

    vol_recent = float(vol.tail(24).mean()) if len(vol) else 1
    vol_prior = float(vol.tail(96).head(72).mean()) if len(vol) > 96 else vol_recent
    vol_expanding = vol_recent > vol_prior * 1.12

    bull_bias = 50.0
    bear_bias = 50.0
    if trend == "bullish":
        bull_bias += 12
    elif trend == "bearish":
        bear_bias += 12
    if buyer_zones and live_price <= buyer_zones[0]["price"] * 1.005:
        bull_bias += min(18, buyer_zones[0]["touches"] * 4)
    if seller_zones and live_price >= seller_zones[0]["price"] * 0.995:
        bear_bias += min(18, seller_zones[0]["touches"] * 4)
    if failed_breakouts > failed_breakdowns + 2:
        bear_bias += 8
    if failed_breakdowns > failed_breakouts + 2:
        bull_bias += 8
    if vol_expanding and trend == "bullish":
        bull_bias += 6
    if vol_expanding and trend == "bearish":
        bear_bias += 6

    return {
        "buyer_zones": buyer_zones[:5],
        "seller_zones": seller_zones[:5],
        "range_low": round(range_low, 2),
        "range_high": round(range_high, 2),
        "range_pct": round(range_pct, 2),
        "trend": trend,
        "failed_breakouts": failed_breakouts,
        "failed_breakdowns": failed_breakdowns,
        "liquidity_grabs": liquidity_grabs,
        "bull_bias": min(95, bull_bias),
        "bear_bias": min(95, bear_bias),
        "vol_expanding": vol_expanding,
    }


def _merge_alltime_zones(store: dict, buyer: list[dict], seller: list[dict], live_price: float) -> list[dict]:
    zones = {z["price"]: dict(z) for z in store.get("zones", []) if z.get("price")}
    for z in buyer + seller:
        p = z["price"]
        kind = "buyer" if z in buyer else "seller"
        if p not in zones:
            zones[p] = {"price": p, "touches": z["touches"], "kind": kind, "label": z.get("label", "")}
        else:
            zones[p]["touches"] = max(zones[p].get("touches", 0), z["touches"])
    psych = _psychological_levels(live_price)
    for p in psych:
        if p not in zones:
            zones[p] = {"price": p, "touches": 1, "kind": "psych", "label": "psychological level"}
    merged = sorted(zones.values(), key=lambda x: x.get("touches", 0), reverse=True)[:40]
    return merged


def analyze_market_memory(df: pd.DataFrame, live_price: float) -> dict[str, Any]:
    """
    Full weighted memory analysis over 7d lookback (uses closed bars; last row may be forming).
    """
    if df is None or len(df) < 50:
        return _empty_memory(live_price)

    closed = df.iloc[:-1] if len(df) > 2 else df
    band = max(_atr(closed) * 0.22, live_price * 0.0018)

    w24 = config.MEMORY_WEIGHT_24H
    w3d = config.MEMORY_WEIGHT_3D
    w5d = config.MEMORY_WEIGHT_5D
    w_all = config.MEMORY_WEIGHT_ALLTIME

    win_24 = _analyze_window(_slice_hours(closed, 24), live_price, band)
    win_3d = _analyze_window(_slice_hours(closed, 72), live_price, band)
    win_5d = _analyze_window(_slice_hours(closed, 120), live_price, band)
    win_7d = _analyze_window(_slice_hours(closed, 24 * config.MEMORY_LOOKBACK_DAYS), live_price, band)

    bull_mem = w24 * win_24["bull_bias"] + w3d * win_3d["bull_bias"] + w5d * win_5d["bull_bias"]
    bear_mem = w24 * win_24["bear_bias"] + w3d * win_3d["bear_bias"] + w5d * win_5d["bear_bias"]

    store = _load_store()
    all_buyer = _merge_zone_lists(win_7d["buyer_zones"], win_5d["buyer_zones"], win_3d["buyer_zones"])
    all_seller = _merge_zone_lists(win_7d["seller_zones"], win_5d["seller_zones"], win_3d["seller_zones"])
    all_zones = _merge_alltime_zones(store, all_buyer, all_seller, live_price)

    for z in all_zones:
        if z.get("kind") == "buyer":
            bull_mem += w_all * min(8, z.get("touches", 1) * 2)
        elif z.get("kind") == "seller":
            bear_mem += w_all * min(8, z.get("touches", 1) * 2)

    bull_mem = min(95, bull_mem)
    bear_mem = min(95, bear_mem)

    store["zones"] = all_zones
    store["updated_at"] = str(closed.index[-1]) if len(closed) else None
    _save_store(store)

    defended = all_buyer[0] if all_buyer else None
    rejected = all_seller[0] if all_seller else None

    range_low = win_5d["range_low"]
    range_high = win_5d["range_high"]
    in_range = range_low <= live_price <= range_high
    dist_top = (range_high - live_price) / live_price * 100 if live_price else 0
    dist_bot = (live_price - range_low) / live_price * 100 if live_price else 0

    breakout_prob = 35.0
    reversal_prob = 30.0
    if in_range:
        if dist_top < 0.35 and win_7d["trend"] == "bullish":
            breakout_prob = 62
        elif dist_bot < 0.35 and win_7d["trend"] == "bearish":
            breakout_prob = 58
        else:
            breakout_prob = 40
    if rejected and live_price >= rejected["price"] * 0.997:
        reversal_prob = min(78, 40 + rejected["touches"] * 8)
    if defended and live_price <= defended["price"] * 1.003:
        reversal_prob = max(25, reversal_prob - defended["touches"] * 5)
        breakout_prob = min(70, breakout_prob + 10)

    insights: list[str] = []
    if defended:
        insights.append(
            f"${defended['price']:,.0f} defended {defended['touches']} times in lookback — strong buyer presence"
        )
    if rejected:
        insights.append(
            f"${rejected['price']:,.0f} rejected {rejected['touches']} times — seller zone overhead"
        )
    if win_7d["failed_breakouts"] > win_7d["failed_breakdowns"] + 1:
        insights.append("Repeated failed breakouts above range — fade strength may work")
    if win_7d["liquidity_grabs"] >= 3:
        insights.append("Multiple liquidity grabs detected — stop-hunt behavior in memory")
    if not insights:
        insights.append("No dominant multi-day level yet — price discovering range")

    nearest_buyer = _nearest_zone(all_buyer, live_price)
    nearest_seller = _nearest_zone(all_seller, live_price)

    return {
        "lookback_days": config.MEMORY_LOOKBACK_DAYS,
        "weights": {"24h": w24, "3d": w3d, "5d": w5d, "alltime": w_all},
        "memory_bull_bias": round(bull_mem, 1),
        "memory_bear_bias": round(bear_mem, 1),
        "strong_buyer_zones": all_buyer[:4],
        "strong_seller_zones": all_seller[:4],
        "most_defended_level": defended,
        "most_rejected_level": rejected,
        "nearest_buyer_zone": nearest_buyer,
        "nearest_seller_zone": nearest_seller,
        "current_range_low": range_low,
        "current_range_high": range_high,
        "current_range_label": f"${range_low:,.0f} – ${range_high:,.0f}",
        "breakout_probability_pct": round(breakout_prob, 1),
        "reversal_probability_pct": round(reversal_prob, 1),
        "market_memory_insight": insights[0],
        "insights": insights[:4],
        "windows": {"24h": win_24, "3d": win_3d, "5d": win_5d, "7d": win_7d},
        "alltime_zones_count": len(all_zones),
        "trend_5d": win_5d["trend"],
        "trend_7d": win_7d["trend"],
    }


def _merge_zone_lists(*lists: list[list[dict]]) -> list[dict]:
    by_price: dict[float, dict] = {}
    for lst in lists:
        for z in lst:
            p = z["price"]
            if p not in by_price or z["touches"] > by_price[p]["touches"]:
                by_price[p] = dict(z)
    return sorted(by_price.values(), key=lambda x: x["touches"], reverse=True)


def _nearest_zone(zones: list[dict], price: float) -> dict | None:
    if not zones:
        return None
    return min(zones, key=lambda z: abs(z["price"] - price))


def _empty_memory(live_price: float) -> dict[str, Any]:
    return {
        "lookback_days": config.MEMORY_LOOKBACK_DAYS,
        "memory_bull_bias": 50.0,
        "memory_bear_bias": 50.0,
        "strong_buyer_zones": [],
        "strong_seller_zones": [],
        "most_defended_level": None,
        "most_rejected_level": None,
        "current_range_label": "—",
        "breakout_probability_pct": 50.0,
        "reversal_probability_pct": 50.0,
        "market_memory_insight": "Insufficient history for market memory",
        "insights": [],
    }


def apply_memory_to_scores(
    bull_pa: float,
    bear_pa: float,
    memory: dict[str, Any],
    live_price: float,
    candle: dict | None = None,
) -> tuple[float, float, list[str]]:
    """Adjust PA scores using multi-day context vs current setup."""
    notes: list[str] = []
    candle = candle or {}
    defended = memory.get("most_defended_level")
    rejected = memory.get("most_rejected_level")
    near_buy = memory.get("nearest_buyer_zone")
    near_sell = memory.get("nearest_seller_zone")

    def _near(level: float, pct: float = 0.004) -> bool:
        return abs(live_price - level) / live_price <= pct

    if defended and _near(defended["price"]):
        boost = min(14, defended["touches"] * 3)
        bull_pa += boost
        notes.append(f"Near defended support ${defended['price']:,.0f} (+{boost:.0f}%)")
        if candle.get("confirms_buy"):
            bull_pa += 4

    if rejected and _near(rejected["price"]):
        boost = min(14, rejected["touches"] * 3)
        bear_pa += boost
        notes.append(f"Near rejection zone ${rejected['price']:,.0f} (+{boost:.0f}%)")
        if candle.get("confirms_sell"):
            bear_pa += 4

    if near_buy and _near(near_buy["price"], 0.006):
        bull_pa += 5
    if near_sell and _near(near_sell["price"], 0.006):
        bear_pa += 5

    if rejected and _near(rejected["price"]) and not candle.get("confirms_sell"):
        bull_pa = max(0, bull_pa - 8)
        notes.append("Buying into multi-day rejection — caution")

    mem_bull = memory.get("memory_bull_bias", 50)
    mem_bear = memory.get("memory_bear_bias", 50)
    bull_pa += (mem_bull - 50) * 0.12
    bear_pa += (mem_bear - 50) * 0.12

    rev = memory.get("reversal_probability_pct", 30)
    brk = memory.get("breakout_probability_pct", 40)
    if brk >= 58:
        if memory.get("trend_7d") == "bullish":
            bull_pa += 4
        elif memory.get("trend_7d") == "bearish":
            bear_pa += 4
    if rev >= 65:
        if rejected and _near(rejected["price"]):
            bear_pa += 3

    return round(min(100, bull_pa), 1), round(min(100, bear_pa), 1), notes
