"""
Engine profiler — per-stage timing for run_analysis (engineering diagnostics).
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any

_lock = threading.Lock()
_timings: list[dict[str, Any]] = []
_enabled = True


def set_enabled(on: bool) -> None:
    global _enabled
    _enabled = on


def clear() -> None:
    with _lock:
        _timings.clear()


@contextmanager
def stage(name: str):
    if not _enabled:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - t0) * 1000
        with _lock:
            _timings.append({"stage": name, "ms": round(ms, 2)})


def snapshot() -> dict[str, Any]:
    with _lock:
        rows = list(_timings)
    if not rows:
        return {"stages": [], "total_ms": 0}
    total = sum(r["ms"] for r in rows)
    return {
        "stages": rows,
        "total_ms": round(total, 2),
        "slowest": max(rows, key=lambda x: x["ms"]) if rows else None,
    }


def merge_prefetch(prefetch_ms: float) -> dict[str, Any]:
    snap = snapshot()
    stages = [{"stage": "prefetch_io", "ms": round(prefetch_ms, 2)}] + snap["stages"]
    total = sum(s["ms"] for s in stages)
    return {"stages": stages, "total_ms": round(total, 2)}
