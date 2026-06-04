"""
Lock BUY/SELL/WATCHLIST signals until the next 15m candle closes.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

_LOCK_FILE = os.getenv("SIGNAL_LOCK_FILE", "data/signal_lock.json")


def _load() -> dict:
    if not os.path.exists(_LOCK_FILE):
        return {}
    try:
        with open(_LOCK_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save(data: dict) -> None:
    os.makedirs(os.path.dirname(_LOCK_FILE) or ".", exist_ok=True)
    with open(_LOCK_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _is_signal_action(action: str) -> bool:
    if action == "WAIT":
        return False
    return "BUY" in action or "SELL" in action


def apply_lock(
    closed_candle_time: str,
    raw_action: str,
    signal_data: dict[str, Any],
) -> tuple[str, bool, Optional[dict]]:
    lock = _load()
    same_candle = lock.get("candle_time") == closed_candle_time

    if _is_signal_action(raw_action):
        lock = {
            "candle_time": closed_candle_time,
            "action": raw_action,
            "signal": signal_data,
        }
        _save(lock)
        return raw_action, False, None

    if same_candle and _is_signal_action(lock.get("action", "")):
        return lock["action"], True, lock.get("signal")

    if not same_candle:
        _save({})

    return "WAIT", False, None
