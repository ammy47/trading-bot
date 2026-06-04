"""
BTC Pro Terminal — Binance data + locked signals + Telegram.
"""

import logging
import threading
import time
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template

import config
from config import get_env_debug_status, log_env_status
from backtest import get_backtest_stats
from dashboard_payload import merge_into_api_payload
from connection_health import get_connection_health, should_alert_connection_loss
from market_data import get_last_provider
from strategy import run_analysis
from telegram_alerts import (
    get_telegram_debug_status,
    run_startup_telegram_tests,
    send_sample_buy_test,
    send_startup_test,
    send_trade_alert,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ENGINE_VERSION = "pro-10.0-institutional"

app = Flask(__name__, template_folder="templates", static_folder="static")

_cache: dict = {"status": "loading", "symbol": config.SYMBOL, "engine_version": ENGINE_VERSION}
_cache_lock = threading.Lock()
_runtime_started = False
_runtime_lock = threading.Lock()
_scan_lock = threading.Lock()
_last_scan_at: float = 0.0
_last_scan_ms: float = 0.0


def _signal_payload(signal) -> dict:
    data = signal.to_dict()
    data["engine_version"] = ENGINE_VERSION
    data["symbol"] = config.SYMBOL
    data["interval"] = config.INTERVAL
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["fake_breakout_alert"] = signal.fake_breakout
    data["data_provider"] = signal.data_provider or get_last_provider()
    data["paper_trading"] = config.PAPER_TRADING
    row = getattr(signal, "_analysis_row", None)
    candle = getattr(signal, "_candle_summary", None)
    reasons = list(signal.reasons or [])
    if signal.signal_locked:
        reasons = ["Signal locked until next 15m candle close"] + reasons
    merge_into_api_payload(data, signal, row, candle)
    data["reasons"] = data.get("reasons") or reasons
    return data


def _refresh_cache() -> None:
    global _cache, _last_scan_at, _last_scan_ms
    import time as _time

    t0 = _time.perf_counter()
    with _scan_lock:
        try:
            signal = run_analysis()
            payload = _signal_payload(signal)
            payload["status"] = "ok"
            prof = getattr(signal, "_engine_profile", None)
            if prof:
                payload["engine_profile"] = prof
            stats = get_backtest_stats(signal.live_price or signal.price)
            payload["backtest"] = stats
            payload["signal_history"] = stats.get("signal_history", [])
            payload["connection"] = get_connection_health()
            payload["always_on"] = __import__("always_on_monitor", fromlist=["get_state"]).get_state()
            from engine_cache import cache_stats

            payload["engine_cache"] = cache_stats()
            _last_scan_ms = (_time.perf_counter() - t0) * 1000
            _last_scan_at = _time.time()
            payload["scan_duration_ms"] = round(_last_scan_ms, 1)
            with _cache_lock:
                _cache = payload
            tg = send_trade_alert(payload)
            if not tg.get("success") and not tg.get("skipped"):
                logger.error("Trade Telegram failed: %s", tg.get("failure_reason"))
        except Exception as exc:
            logger.exception("Analysis failed")
            stats = _history_stats_safe()
            with _cache_lock:
                _cache = {
                    "status": "error",
                    "message": str(exc),
                    "symbol": config.SYMBOL,
                    "engine_version": ENGINE_VERSION,
                    "backtest": stats,
                    "signal_history": stats.get("signal_history", []),
                }


def _history_stats_safe() -> dict:
    try:
        from market_data import fetch_live_price

        return get_backtest_stats(fetch_live_price())
    except Exception:
        return get_backtest_stats(0.0)


def _usd(v) -> str:
    if v is None:
        return "—"
    try:
        x = float(v)
        if x <= 0:
            return "—"
        return f"${x:,.2f}"
    except (TypeError, ValueError):
        return "—"


def _points(v) -> str:
    if v is None or v == "":
        return "—"
    try:
        x = float(v)
        return f"{x:+.0f} pts" if x != 0 else "0 pts"
    except (TypeError, ValueError):
        return "—"


def _time_display(ts: str) -> str:
    if not ts:
        return "—"
    return ts.replace("T", " ")[:16]


app.jinja_env.filters["usd"] = _usd
app.jinja_env.filters["points"] = _points
app.jinja_env.filters["time_display"] = _time_display


def _background_loop() -> None:
    while True:
        loop_start = time.perf_counter()
        _refresh_cache()
        elapsed = time.perf_counter() - loop_start
        sleep_for = max(1.0, config.SCAN_INTERVAL_SECONDS - elapsed)
        time.sleep(sleep_for)


def start_runtime() -> None:
    """Idempotent production bootstrap — safe to call once."""
    global _runtime_started
    with _runtime_lock:
        if _runtime_started:
            return
        _runtime_started = True

    log_env_status()
    from backtest import reconcile_active_trade

    reconcile_active_trade()
    from always_on_monitor import start_background

    start_background()

    from engine_cache import prefetch_scan_data

    try:
        prefetch_scan_data()
        logger.info("Engine I/O prewarm complete")
    except Exception as exc:
        logger.warning("Engine I/O prewarm failed: %s", exc)

    _refresh_cache()
    threading.Thread(target=_background_loop, daemon=True, name="scan-loop").start()

    if config.TELEGRAM_STARTUP_TESTS:
        _tg = run_startup_telegram_tests()
        if not _tg.get("startup", {}).get("success"):
            logger.error(
                "Telegram startup failed: %s",
                _tg.get("startup", {}).get("failure_reason"),
            )
        if not _tg.get("test_buy", {}).get("success"):
            logger.error(
                "Telegram TEST BUY failed: %s",
                _tg.get("test_buy", {}).get("failure_reason"),
            )
    else:
        logger.info("Telegram startup tests skipped (TELEGRAM_STARTUP_TESTS=false)")


@app.before_request
def _bootstrap_runtime_once():
    if config.BTC_BOT_AUTO_START:
        start_runtime()


@app.route("/")
def dashboard():
    stats = _history_stats_safe()
    rows = stats.get("signal_history") or stats.get("last_signals") or []
    today = stats.get("today") or {}
    resp = app.make_response(
        render_template(
            "index.html",
            symbol=config.SYMBOL,
            interval=config.INTERVAL,
            initial_history=stats,
            history_rows=rows,
            history_count=len(rows),
            today=today,
            stats=stats,
        )
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.route("/signal")
def signal_json():
    with _cache_lock:
        data = dict(_cache)
    if data.get("status") in ("loading", "error"):
        if data.get("status") == "loading":
            _refresh_cache()
            with _cache_lock:
                data = dict(_cache)
    if data.get("status") == "error":
        stats = _history_stats_safe()
        data["backtest"] = stats
        data["signal_history"] = stats.get("signal_history", [])
        return jsonify(data), 500
    if "backtest" not in data:
        stats = _history_stats_safe()
        data["backtest"] = stats
        data["signal_history"] = stats.get("signal_history", [])
    resp = jsonify(data)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.route("/health")
def health():
    with _cache_lock:
        d = dict(_cache)
    return jsonify({
        "status": d.get("status", "ok"),
        "engine_version": ENGINE_VERSION,
        "data_provider": d.get("data_provider", get_last_provider()),
        "symbol": config.SYMBOL,
        "connection": get_connection_health(),
        "balanced_pro": config.BALANCED_PRO_MODE,
    })


@app.route("/test/exit-alert")
def test_exit_alert():
    """Send sample profit-booking exit alert to Telegram."""
    from telegram_alerts import send_profit_exit_alert

    sample = {
        "side": "SELL",
        "action": "STRONG SELL",
        "current_profit_points": 384,
        "reversal_probability_pct": 81,
        "confirmations": [
            "bullish reclaim",
            "structure shift",
            "strong reversal volume spike",
            "bearish momentum fading",
            "possible short squeeze setup",
        ],
        "recommendation": "Partial / full profit booking suggested.",
    }
    result = send_profit_exit_alert(sample)
    return jsonify({"sample": sample, "telegram": result})


@app.route("/test/telegram")
def test_telegram():
    """Run sample BUY alert and return exact Telegram API debug info."""
    startup = send_startup_test()
    sample = send_sample_buy_test()
    return jsonify(
        {
            "startup_test": startup,
            "sample_buy_test": sample,
            "config_debug": get_telegram_debug_status(),
            "exact_error": sample.get("error") or startup.get("error"),
            "exact_failure_reason": sample.get("failure_reason")
            or startup.get("failure_reason"),
        }
    )


@app.route("/telegram/debug")
def telegram_debug():
    """Config-only debug (no send)."""
    return jsonify(get_telegram_debug_status())


@app.route("/env/debug")
def env_debug():
    return jsonify(get_env_debug_status())


@app.route("/history")
def signal_history():
    from backtest import get_history_api

    resp = jsonify(get_history_api())
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


@app.route("/test/binance")
def test_binance():
    from binance_data import fetch_live_price

    try:
        price = fetch_live_price()
        return jsonify({
            "status": "ok",
            "symbol": config.SYMBOL,
            "current_live_price": price,
            "BINANCE_API_KEY_loaded": bool(config.BINANCE_API_KEY),
            "data_provider": "binance",
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/engine/health")
def engine_health():
    """Engineering health — scan timing, cache, lifecycle consistency."""
    with _cache_lock:
        d = dict(_cache)
    from engine_cache import cache_stats

    sl = __import__("signal_lifecycle", fromlist=[
        "get_active_for_dashboard",
        "_should_replace_with_new",
    ])
    active = sl.get_active_for_dashboard()
    lifecycle_ok = True
    if active.get("active") and d.get("confidence_pct") is not None:
        pipe = d.get("research", {}).get("bull_score") if active.get("side") == "BUY" else d.get("research", {}).get("bear_score")
        if pipe and active.get("entry_confidence") and abs(float(active["entry_confidence"]) - float(pipe)) > 20:
            lifecycle_ok = False

    guard_active = {
        "active": True,
        "side": "SELL",
        "entry_candle_time": "2000-01-01T00:00:00",
        "signal_created_at": datetime.now(timezone.utc).isoformat(),
        "entry_confidence": 70,
    }
    monitor_stub = {"bull_score": 50, "bear_score": 50, "structure": {}, "candle": {}}
    same_side_replace = sl._should_replace_with_new(
        guard_active, "EARLY SELL", {"confidence_pct": 80}, monitor_stub, "2000-01-01T00:15:00"
    )

    return jsonify({
        "scan_interval_config_sec": config.SCAN_INTERVAL_SECONDS,
        "last_scan_ms": round(_last_scan_ms, 1),
        "last_scan_at": _last_scan_at,
        "engine_profile": d.get("engine_profile"),
        "engine_cache": cache_stats(),
        "runtime_started": _runtime_started,
        "lifecycle_score_consistent": lifecycle_ok,
        "lifecycle_guards": {
            "module": getattr(sl, "__file__", ""),
            "same_side_active_replace_allowed": bool(same_side_replace),
            "overtrading_fix_active": not bool(same_side_replace),
        },
        "active_signal": active,
    })


if __name__ == "__main__":
    start_runtime()
    print(f"BTC Pro Terminal: http://127.0.0.1:{config.PORT}")
    app.run(host=config.HOST, port=config.PORT, debug=False)
