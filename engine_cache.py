"""
Engine cache — TTL-backed refresh for slow I/O (no strategy logic changes).

Price/klines: every scan (~25s TTL)
News: 10–15 min
Derivatives (funding/OI): 2–5 min
MTF 1h/4h/1d: 5 min
Market memory: incremental on new closed candle
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, TypeVar

import pandas as pd

import config

logger = logging.getLogger(__name__)

T = TypeVar("T")

_lock = threading.Lock()
_store: dict[str, dict[str, Any]] = {}
_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="engine-io")

# Last scan timing (for health audit)
_last_prefetch_ms: float = 0.0
_last_prefetch_at: float = 0.0


def _ttl(name: str, default: float) -> float:
    return float(getattr(config, name, default))


def _get_cached(key: str, ttl_sec: float, factory: Callable[[], T]) -> T:
    now = time.monotonic()
    with _lock:
        entry = _store.get(key)
        if entry and now - entry["ts"] < ttl_sec:
            return entry["value"]
    value = factory()
    with _lock:
        _store[key] = {"ts": now, "value": value}
    return value


def invalidate(key: str | None = None) -> None:
    with _lock:
        if key is None:
            _store.clear()
        else:
            _store.pop(key, None)


def cache_stats() -> dict[str, Any]:
    now = time.monotonic()
    with _lock:
        keys = {
            k: round(now - v["ts"], 1)
            for k, v in _store.items()
        }
    return {
        "keys": keys,
        "last_prefetch_ms": round(_last_prefetch_ms, 1),
        "last_prefetch_at": _last_prefetch_at,
    }


def get_live_price() -> float:
    from market_data import fetch_live_price

    return _get_cached(
        "live_price",
        _ttl("CACHE_LIVE_PRICE_SEC", 12),
        fetch_live_price,
    )


def get_enriched_klines() -> pd.DataFrame:
    """Cached indicator enrichment — skip recompute within TTL."""
    raw = get_klines_df()
    tail = str(raw.index[-1]) if len(raw) else "empty"
    key = f"enriched_15m_{len(raw)}_{tail}"

    def _enrich():
        from indicators import enrich_dataframe

        return enrich_dataframe(raw)

    return _get_cached(key, _ttl("CACHE_KLINES_SEC", 25), _enrich)


def get_klines_df() -> pd.DataFrame:
    def _fetch():
        try:
            from binance_data import fetch_klines_with_delta

            return fetch_klines_with_delta()
        except Exception:
            from market_data import fetch_klines

            return fetch_klines()

    return _get_cached(
        "klines_15m",
        _ttl("CACHE_KLINES_SEC", 25),
        _fetch,
    )


def get_derivatives_intel() -> dict:
    def _fetch():
        try:
            from binance_data import fetch_derivatives_intel

            return fetch_derivatives_intel()
        except Exception:
            return {"available": False}

    return _get_cached(
        "derivatives",
        _ttl("CACHE_DERIVATIVES_SEC", 180),
        _fetch,
    )


def get_mtf_frame(interval: str, limit: int) -> pd.DataFrame | None:
    key = f"mtf_{interval}_{limit}"

    def _fetch():
        try:
            from binance_data import fetch_klines_binance
            from indicators import enrich_dataframe

            df = fetch_klines_binance(interval=interval, limit=limit)
            return enrich_dataframe(df)
        except Exception as exc:
            logger.warning("MTF cache fetch %s failed: %s", interval, exc)
            return None

    return _get_cached(key, _ttl("CACHE_MTF_SEC", 300), _fetch)


def prefetch_mtf_frames() -> dict[str, pd.DataFrame | None]:
    """Parallel fetch 1h/4h/1d when cache cold."""
    from multi_timeframe import _TF_SPECS

    need: list[tuple[str, str, int]] = []
    for label, interval, limit in _TF_SPECS:
        if label == "15m":
            continue
        key = f"mtf_{interval}_{limit}"
        now = time.monotonic()
        with _lock:
            entry = _store.get(key)
            if entry and now - entry["ts"] < _ttl("CACHE_MTF_SEC", 300):
                continue
        need.append((label, interval, limit))

    if not need:
        return {}

    futures = {
        _pool.submit(get_mtf_frame, interval, limit): label
        for label, interval, limit in need
    }
    out: dict[str, pd.DataFrame | None] = {}
    for fut in as_completed(futures):
        label = futures[fut]
        try:
            out[label] = fut.result()
        except Exception as exc:
            logger.warning("MTF prefetch %s: %s", label, exc)
            out[label] = None
    return out


def get_market_memory(df: pd.DataFrame, live_price: float, closed_candle_time: str) -> dict:
    key = f"memory_{closed_candle_time}"

    def _compute():
        from market_memory import analyze_market_memory

        return analyze_market_memory(df, live_price)

    return _get_cached(key, _ttl("CACHE_MEMORY_SEC", 900), _compute)


def prefetch_scan_data() -> dict[str, Any]:
    """Parallel I/O before analyze() — price + klines + derivatives + MTF warm."""
    global _last_prefetch_ms, _last_prefetch_at
    t0 = time.perf_counter()
    futures = {
        _pool.submit(get_live_price): "live_price",
        _pool.submit(get_klines_df): "klines",
        _pool.submit(get_derivatives_intel): "derivatives",
        _pool.submit(prefetch_mtf_frames): "mtf_warm",
    }
    bundle: dict[str, Any] = {}
    for fut in as_completed(futures):
        name = futures[fut]
        try:
            bundle[name] = fut.result()
        except Exception as exc:
            logger.warning("Prefetch %s failed: %s", name, exc)
            if name == "derivatives":
                bundle[name] = {"available": False}
    _last_prefetch_ms = (time.perf_counter() - t0) * 1000
    _last_prefetch_at = time.time()
    return bundle


def shutdown() -> None:
    try:
        _pool.shutdown(wait=False, cancel_futures=True)
    except TypeError:
        _pool.shutdown(wait=False)
