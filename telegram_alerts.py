"""
Telegram alerts — BUY/SELL only, one per closed candle, startup test.
Includes detailed debug logging for failures.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import requests

import config

logger = logging.getLogger(__name__)

_last_alert_candle: str = ""


def _mask_token(token: str) -> str:
    if not token:
        return "(empty)"
    if len(token) <= 12:
        return "***"
    return f"{token[:8]}...{token[-4:]}"


def get_telegram_debug_status() -> dict[str, Any]:
    """Full config status for debugging (token masked)."""
    token = (config.BOT_TOKEN or "").strip()
    chat_id = (config.CHAT_ID or "").strip()
    env = config.get_env_debug_status()

    issues: list[str] = []
    if not config.TELEGRAM_ALERTS:
        issues.append("TELEGRAM_ALERTS is false")
    if not token:
        issues.append("BOT_TOKEN is missing or empty")
    if not chat_id:
        issues.append("CHAT_ID is missing or empty")

    return {
        **env,
        "telegram_alerts_enabled": config.TELEGRAM_ALERTS,
        "BOT_TOKEN_loaded": env["BOT_TOKEN_loaded"],
        "CHAT_ID_loaded": env["CHAT_ID_loaded"],
        "bot_token_set": bool(token),
        "bot_token_preview": _mask_token(token),
        "bot_token_length": len(token),
        "chat_id_set": bool(chat_id),
        "chat_id_used": chat_id or "(empty)",
        "chat_id_type": type(chat_id).__name__,
        "fully_configured": _enabled(),
        "issues": issues,
        "api_base": "https://api.telegram.org/bot<TOKEN>/sendMessage",
    }


def _enabled() -> bool:
    return bool(
        config.TELEGRAM_ALERTS
        and (config.BOT_TOKEN or "").strip()
        and (config.CHAT_ID or "").strip()
    )


def _parse_chat_id(chat_id: str):
    """Telegram accepts int chat_id for groups/channels."""
    cid = chat_id.strip()
    try:
        if cid.lstrip("-").isdigit():
            return int(cid)
    except ValueError:
        pass
    return cid


def _send(text: str) -> dict[str, Any]:
    """
    Send message; returns detailed result dict (never raises).
    """
    debug = get_telegram_debug_status()
    token = (config.BOT_TOKEN or "").strip()
    chat_id_raw = (config.CHAT_ID or "").strip()
    chat_id = _parse_chat_id(chat_id_raw)

    result: dict[str, Any] = {
        "success": False,
        "error": None,
        "failure_reason": None,
        "http_status": None,
        "telegram_api_response": None,
        "request": {
            "chat_id_used": str(chat_id),
            "chat_id_raw": chat_id_raw,
            "message_length": len(text),
        },
        "debug": debug,
    }

    if not _enabled():
        result["failure_reason"] = "Telegram not configured: " + "; ".join(debug["issues"])
        result["error"] = result["failure_reason"]
        logger.error("[Telegram] %s", result["failure_reason"])
        logger.error("[Telegram] debug=%s", json.dumps(debug, indent=2))
        return result

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }

    logger.info(
        "[Telegram] Sending message | token=%s | chat_id=%s",
        debug["bot_token_preview"],
        chat_id,
    )

    try:
        r = requests.post(url, json=payload, timeout=20)
        result["http_status"] = r.status_code

        try:
            body = r.json()
        except ValueError:
            body = {"raw_text": r.text[:500]}

        result["telegram_api_response"] = body

        if r.ok and body.get("ok") is True:
            result["success"] = True
            logger.info("[Telegram] SUCCESS | message_id=%s", body.get("result", {}).get("message_id"))
            return result

        desc = body.get("description", r.text or "Unknown Telegram API error")
        error_code = body.get("error_code", r.status_code)
        result["failure_reason"] = f"Telegram API rejected request (error_code={error_code}): {desc}"
        result["error"] = result["failure_reason"]
        logger.error("[Telegram] FAILED | http=%s | %s", r.status_code, desc)
        logger.error("[Telegram] full response: %s", json.dumps(body, indent=2))

    except requests.exceptions.Timeout as exc:
        result["failure_reason"] = f"Request timeout after 20s: {exc}"
        result["error"] = str(exc)
        logger.error("[Telegram] TIMEOUT: %s", exc)

    except requests.exceptions.ConnectionError as exc:
        result["failure_reason"] = f"Cannot reach api.telegram.org: {exc}"
        result["error"] = str(exc)
        logger.error("[Telegram] CONNECTION ERROR: %s", exc)

    except Exception as exc:
        result["failure_reason"] = f"Unexpected error: {type(exc).__name__}: {exc}"
        result["error"] = str(exc)
        logger.exception("[Telegram] UNEXPECTED ERROR")

    return result


def send_startup_test() -> dict[str, Any]:
    """Send connection test when bot starts."""
    result = _send("✅ Telegram bot connected successfully")
    if not result["success"]:
        logger.error(
            "[Telegram] Startup test FAILED | reason=%s",
            result.get("failure_reason"),
        )
    return result


def _is_trade(action: str) -> bool:
    """BUY/SELL including EARLY and STRONG — not WAIT or WATCHLIST."""
    if not action or "WATCHLIST" in action or action == "WAIT":
        return False
    return "BUY" in action or "SELL" in action


def _display_action(action: str) -> str:
    return action if action in ("STRONG BUY", "STRONG SELL", "BUY", "SELL") else action


def _telegram_reason_lines(payload: dict) -> list[str]:
    """Build ✅/⚠ reason bullets from deep research."""
    research = payload.get("research") or {}
    lines: list[str] = []
    action = payload.get("action", "WAIT")
    side = "bull" if "BUY" in action else "bear" if "SELL" in action else ""

    ta = research.get("technical_analysis_summary")
    if ta:
        lines.append(f"✅ {ta[:120]}")

    factors = research.get("bullish_factors") if side == "bull" else research.get("bearish_factors")
    if factors:
        for f in factors[:4]:
            lines.append(f"✅ {f}")

    raw = payload.get("reasons") or []
    for r in raw:
        if ": ✓" in r or r.strip().startswith("✅"):
            label = r.replace(": ✓", "").replace("✅", "").strip()
            if label and len(lines) < 6:
                if not any(label in x for x in lines):
                    lines.append(f"✅ {label}")
        if len(lines) >= 6:
            break

    if research.get("pattern_display"):
        lines.append(f"✅ {research['pattern_display']}")
    elif payload.get("candle_patterns"):
        lines.append(f"✅ {', '.join((payload.get('candle_patterns') or [])[:2])}")

    struct = (research.get("structure_research") or {}).get("structure_label")
    if struct:
        lines.append(f"✅ {struct}")

    mom = (research.get("indicator_research") or {}).get("momentum_score")
    if mom is not None:
        lines.append(f"✅ Momentum score {mom:.0f}")

    if payload.get("news_conflict") or payload.get("news_sentiment", "").lower() == "bearish" and "BUY" in action:
        lines.append(f"⚠ News {payload.get('news_sentiment', 'conflict')}")
    elif payload.get("news_sentiment") == "bullish" and "SELL" in action:
        lines.append("⚠ News bullish — conflicts with SELL")

    if research.get("fake_trap_probability", 0) >= 40:
        lines.append(f"⚠ Fake trap risk {research['fake_trap_probability']:.0f}%")

    return lines[:8] or ["✅ Multi-confluence setup confirmed"]


def format_trade_alert(payload: dict) -> str:
    action = _display_action(payload.get("action", "WAIT"))
    conf = payload.get("confidence_pct", 0)
    emoji = "🚨" if "STRONG" in action else "🚀" if "BUY" in action else "🔻"

    reason_lines = _telegram_reason_lines(payload)
    reason_block = "\n".join(reason_lines)

    entry = payload.get("entry")
    sl = payload.get("stop_loss")
    tp1 = payload.get("take_profit")
    tp2 = payload.get("take_profit_2")

    def _px(v) -> str:
        if v is None:
            return "—"
        try:
            return f"${float(v):,.2f}"
        except (TypeError, ValueError):
            return "—"

    return "\n".join(
        [
            f"{emoji} BTCUSDT {action} ({conf:.0f}%)",
            "",
            "Reason:",
            reason_block,
            "",
            f"Entry: {_px(entry)}",
            f"SL: {_px(sl)}",
            f"TP1: {_px(tp1)}",
            f"TP2: {_px(tp2)}",
            "",
            f"Live: ${payload.get('live_price', payload.get('price', 0)):,.2f}",
            f"Confluence: {payload.get('research', {}).get('confluence_count', '—')}/6",
        ]
    )


def send_profit_exit_alert(info: dict) -> dict[str, Any]:
    """Profit booking / reversal exit alert — max 1 per candle (caller dedupes)."""
    if not _enabled():
        return {"success": False, "skipped": True}
    side = info.get("side", "SELL")
    action = info.get("action", side)
    profit = info.get("current_profit_points", 0)
    rev = info.get("reversal_probability_pct", 0)
    confs = info.get("confirmations") or []
    sign = "+" if profit >= 0 else ""
    lines = [
        f"⚠ BTCUSDT {action} EXIT ALERT",
        "",
        "Current Profit:",
        f"{sign}{profit:.0f} points",
        "",
        "Trade weakening.",
        "",
        f"Reversal probability:",
        f"{rev:.0f}%",
        "",
        "Reason:",
    ]
    for c in confs[:6]:
        lines.append(f"✅ {c}")
    lines.extend(
        [
            "",
            info.get("recommendation", "Partial / full profit booking suggested."),
        ]
    )
    return _send("\n".join(lines))


def send_lifecycle_event(info: dict) -> dict[str, Any]:
    """TP1, TP2, SL hit, invalidation alerts."""
    if not _enabled():
        return {"success": False, "skipped": True}
    event = info.get("event", "")
    side = info.get("side", "BUY")
    action = info.get("action", side)
    entry = info.get("entry")
    live = info.get("live_price", 0)
    pnl = info.get("pnl_points", 0)
    sign = "+" if float(pnl or 0) >= 0 else ""

    def _px(v) -> str:
        try:
            return f"${float(v):,.2f}"
        except (TypeError, ValueError):
            return "—"

    titles = {
        "tp1_hit": f"✅ BTCUSDT {action} — TP1 HIT",
        "tp2_hit": f"🎯 BTCUSDT {action} — TP2 HIT",
        "sl_hit": f"🛑 BTCUSDT {action} — STOP LOSS HIT",
        "invalidated": f"❌ BTCUSDT {action} — SIGNAL INVALIDATED",
    }
    title = titles.get(event, f"📌 BTCUSDT {action} — {event.upper()}")
    lines = [
        title,
        "",
        f"Entry: {_px(entry)}",
        f"Live: {_px(live)}",
        f"P/L: {sign}{float(pnl or 0):.0f} pts",
    ]
    if event == "tp1_hit":
        lines.append(f"TP1: {_px(info.get('take_profit'))}")
    elif event == "tp2_hit":
        lines.append(f"TP2: {_px(info.get('take_profit_2'))}")
    elif event == "sl_hit":
        lines.append(f"SL: {_px(info.get('stop_loss'))}")
    elif event == "invalidated":
        lines.append(f"Reason: {info.get('reason', 'structure/momentum failed')}")
    return _send("\n".join(lines))


def send_connection_alert(info: dict) -> dict[str, Any]:
    """API disconnect / recovery notice."""
    if not _enabled():
        return {"success": False, "skipped": True}
    status = info.get("status", "disconnected")
    if status == "connected":
        lines = [
            "🟢 BTCUSDT Bot — Connection restored",
            "",
            f"Provider: {info.get('provider', 'binance')}",
            f"Missed candles recovered: {info.get('missed_candles_recovered', 0)}",
        ]
    else:
        lines = [
            "🔴 BTCUSDT Bot — Connection issue",
            "",
            f"Error: {info.get('last_error', 'API failed')[:200]}",
            "Retrying with fallback providers…",
        ]
    return _send("\n".join(lines))


def send_weakening_alert(info: dict) -> dict[str, Any]:
    """One weakening alert per candle max (caller controls dedup)."""
    if not _enabled():
        return {"success": False, "skipped": True}
    side = info.get("side", "BUY")
    entry_c = info.get("entry_confidence", 0)
    live_c = info.get("live_confidence", 0)
    reasons = info.get("reasons") or []
    emoji = "⚠"
    lines = [
        f"{emoji} BTCUSDT {side} SIGNAL WEAKENING",
        "",
        f"Confidence dropped:",
        f"{entry_c:.0f}% → {live_c:.0f}%",
        "",
        "Reason:",
    ]
    lines.extend(reasons[:4] or ["momentum weakening"])
    return _send("\n".join(lines))


def send_trade_alert(payload: dict) -> dict[str, Any]:
    """Send only on NEW BUY/SELL for a new closed candle."""
    global _last_alert_candle

    if not _enabled():
        return {"success": False, "skipped": True, "reason": "not configured"}

    action = payload.get("action", "WAIT")
    if not _is_trade(action):
        return {"success": False, "skipped": True, "reason": "WAIT signals not sent"}

    candle_time = payload.get("closed_candle_time", "")
    if candle_time and candle_time == _last_alert_candle:
        return {"success": False, "skipped": True, "reason": "duplicate candle"}

    result = _send(format_trade_alert(payload))
    if result["success"]:
        _last_alert_candle = candle_time
    return result


def send_sample_buy_test() -> dict[str, Any]:
    """Send TEST BUY on startup to verify delivery."""
    sample = {
        "action": "STRONG BUY",
        "live_price": 77000.0,
        "price": 76950.0,
        "entry": 76950.0,
        "stop_loss": 76000.0,
        "take_profit": 78850.0,
        "take_profit_2": 79800.0,
        "confidence_pct": 88,
        "trend": "Bullish (TEST)",
        "volume_ratio": 1.8,
        "candle_patterns": ["Bullish engulfing"],
        "market_state": "trend_continuation_bull",
        "closed_candle_time": "test-sample-startup",
        "research": {
            "bullish_factors": ["EMA", "Structure", "Volume", "Candle", "Momentum"],
            "confluence_count": 5,
            "pattern_display": "Strong bullish engulfing (88%)",
            "structure_research": {"structure_label": "Trend continuation (bullish)"},
            "indicator_research": {"momentum_score": 72},
            "fake_trap_probability": 12,
        },
        "reasons": [
            "TEST BUY alert — Telegram pipeline verified",
            "EMA stack: ✓",
            "Volume: ✓",
        ],
    }
    return _send(format_trade_alert(sample))


def run_startup_telegram_tests() -> dict[str, Any]:
    """Startup: connection message + TEST BUY."""
    startup = send_startup_test()
    test_buy = send_sample_buy_test()
    return {"startup": startup, "test_buy": test_buy}
