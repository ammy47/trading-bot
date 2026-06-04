"""
24/7 background monitor — refreshes memory, news, health between analysis cycles.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone

import config

logger = logging.getLogger(__name__)

_STATE_FILE = os.getenv("ALWAYS_ON_STATE_FILE", "data/always_on_state.json")
_lock = threading.Lock()
_state: dict = {}
_bg_started = False


def _load() -> dict:
    if not os.path.exists(_STATE_FILE):
        return {}
    try:
        with open(_STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save(data: dict) -> None:
    os.makedirs(os.path.dirname(_STATE_FILE) or ".", exist_ok=True)
    with open(_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def tick() -> dict:
    """One background refresh cycle — uses cache, no full pipeline."""
    global _state
    result = {"ok": True, "updated_at": datetime.now(timezone.utc).isoformat()}
    try:
        from engine_cache import get_live_price

        price = get_live_price()
        result["live_price"] = price

        from news_sentiment import analyze_news

        news = analyze_news()
        result["news_sentiment"] = news.get("sentiment")

        with _lock:
            _state = {**_load(), **result}
            _save(_state)
    except Exception as exc:
        logger.warning("Always-on tick failed: %s", exc)
        result["ok"] = False
        result["error"] = str(exc)
    return result


def get_state() -> dict:
    with _lock:
        return dict(_state or _load())


def start_background(interval_sec: int | None = None) -> None:
    global _bg_started
    with _lock:
        if _bg_started:
            return
        _bg_started = True

    sec = interval_sec or config.ALWAYS_ON_INTERVAL_SEC

    def _loop() -> None:
        while True:
            tick()
            time.sleep(sec)

    threading.Thread(target=_loop, daemon=True, name="always-on-monitor").start()
    logger.info("Always-on monitor started (every %ss)", sec)
