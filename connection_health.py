"""
API connection health, retries, and missed-candle recovery tracking.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

import config

T = TypeVar("T")

_STATE_FILE = os.getenv("CONNECTION_STATE_FILE", "data/connection_health.json")

_state: dict[str, Any] = {
    "status": "unknown",
    "provider": "none",
    "last_success_at": None,
    "last_error": None,
    "last_error_at": None,
    "consecutive_failures": 0,
    "total_failures": 0,
    "total_successes": 0,
    "last_closed_candle_15m": None,
    "missed_candles_recovered": 0,
    "retry_count_last": 0,
}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_disk() -> None:
    global _state
    if not os.path.exists(_STATE_FILE):
        return
    try:
        with open(_STATE_FILE, encoding="utf-8") as f:
            disk = json.load(f)
        _state.update({k: v for k, v in disk.items() if k in _state})
    except (json.JSONDecodeError, OSError):
        pass


def _save_disk() -> None:
    os.makedirs(os.path.dirname(_STATE_FILE) or ".", exist_ok=True)
    try:
        with open(_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(_state, f, indent=2)
    except OSError:
        pass


_load_disk()


def record_success(provider: str, closed_candle_time: str | None = None) -> None:
    was_failing = _state["consecutive_failures"] > 0
    _state["status"] = "connected"
    _state["provider"] = provider
    _state["last_success_at"] = _utc_iso()
    _state["consecutive_failures"] = 0
    _state["total_successes"] = int(_state.get("total_successes", 0)) + 1
    if closed_candle_time:
        prev = _state.get("last_closed_candle_15m")
        if was_failing and prev and str(prev) != str(closed_candle_time):
            _state["missed_candles_recovered"] = int(_state.get("missed_candles_recovered", 0)) + 1
        _state["last_closed_candle_15m"] = str(closed_candle_time)
    _save_disk()


def record_failure(error: str, provider: str = "none") -> None:
    _state["status"] = "disconnected"
    _state["last_error"] = str(error)[:500]
    _state["last_error_at"] = _utc_iso()
    _state["consecutive_failures"] = int(_state.get("consecutive_failures", 0)) + 1
    _state["total_failures"] = int(_state.get("total_failures", 0)) + 1
    if provider != "none":
        _state["provider"] = provider
    _save_disk()


def with_retries(fn: Callable[[], T], label: str = "api") -> T:
    """Retry API calls with backoff; updates connection health."""
    last_exc: Exception | None = None
    retries = max(1, config.API_RETRY_COUNT)
    for attempt in range(retries):
        try:
            result = fn()
            _state["retry_count_last"] = attempt
            return result
        except Exception as exc:
            last_exc = exc
            _state["retry_count_last"] = attempt + 1
            if attempt < retries - 1:
                time.sleep(config.API_RETRY_DELAY_SEC * (attempt + 1))
    record_failure(f"{label}: {last_exc}")
    raise last_exc  # type: ignore[misc]


def get_connection_health() -> dict[str, Any]:
    return {
        **_state,
        "healthy": _state.get("status") == "connected" and _state.get("consecutive_failures", 0) == 0,
        "fallback_providers": ["binance", "okx", "coinbase"],
    }


def should_alert_connection_loss() -> bool:
    return int(_state.get("consecutive_failures", 0)) >= 2


def clear_connection_alert_flag() -> None:
    pass
