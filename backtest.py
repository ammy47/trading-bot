"""
Professional trading journal — trades only (no WAIT).

- Stores up to SIGNAL_HISTORY_MAX trades (default 500)
- Updates same record for TP/SL/invalidation
- Self-learning on SL via trade_learning.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import config
from points_utils import calc_points_from_action, sanitize_stored_points, valid_price

_STATE_FILE = os.getenv("HISTORY_STATE_FILE", "data/history_state.json")


def _ensure_data_dir() -> None:
    folder = os.path.dirname(config.SIGNAL_HISTORY_FILE)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _load_state() -> dict:
    _ensure_data_dir()
    if not os.path.exists(_STATE_FILE):
        return {}
    try:
        with open(_STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_state(state: dict) -> None:
    _ensure_data_dir()
    with open(_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _load_history() -> list[dict]:
    _ensure_data_dir()
    if not os.path.exists(config.SIGNAL_HISTORY_FILE):
        return []
    try:
        with open(config.SIGNAL_HISTORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        return _trades_only(data)
    except (json.JSONDecodeError, OSError):
        return []


def _save_history(records: list[dict]) -> None:
    _ensure_data_dir()
    trades = _trades_only(records)
    trimmed = trades[-config.SIGNAL_HISTORY_MAX :]
    with open(config.SIGNAL_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, indent=2)


def _trades_only(records: list[dict]) -> list[dict]:
    return [r for r in records if _is_trade_action(r.get("action", ""))]


def _is_trade_action(action: str) -> bool:
    a = (action or "").upper()
    if a == "WAIT" or "WATCHLIST" in a:
        return False
    return "BUY" in a or "SELL" in a


def _normalize_action(action: str) -> str:
    a = action or ""
    if "STRONG BUY" in a:
        return "STRONG BUY"
    if "EARLY BUY" in a:
        return "EARLY BUY"
    if "BUY" in a:
        return "BUY"
    if "STRONG SELL" in a:
        return "STRONG SELL"
    if "EARLY SELL" in a:
        return "EARLY SELL"
    if "SELL" in a:
        return "SELL"
    return a


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fixed_timestamp(existing: dict | None, active: dict | None = None) -> str:
    if existing:
        for key in ("signal_created_at", "timestamp"):
            if existing.get(key):
                return existing[key]
    if active:
        for key in ("signal_created_at", "entry_candle_time"):
            if active.get(key):
                ts = str(active[key])
                if "T" not in ts:
                    try:
                        dt = datetime.fromisoformat(ts.replace(" ", "T"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        return dt.isoformat()
                    except ValueError:
                        pass
                return ts
    return _utc_now_iso()


def _record_id(candle_time: str, action: str, entry) -> str:
    return f"{candle_time}|{action}|{entry}"


def _is_open_trade(record: dict) -> bool:
    if not _is_trade_action(record.get("action", "")):
        return False
    if record.get("status") == "closed":
        return False
    return record.get("outcome") in (None, "open", "running") or record.get("status") == "running"


def _is_completed_trade(record: dict) -> bool:
    """Completed BUY/SELL only — excludes WAIT, WATCHLIST, open/running."""
    if not _is_trade_action(record.get("action", "")):
        return False
    if _is_open_trade(record):
        return False
    return record.get("status") == "closed" or record.get("outcome") in ("win", "loss", "invalidated")


def _resolve_trade_result(record: dict) -> str | None:
    """
    Canonical result for performance stats.
    WIN  = TP1 or TP2 reached before close
    LOSS = SL, invalidated, or closed without TP
    None = not completed (open / non-trade)
    """
    if not _is_completed_trade(record):
        return None
    if record.get("tp2_hit") or record.get("tp1_hit"):
        return "win"
    if record.get("outcome") == "win" or record.get("exit_reason") in ("tp1_hit", "tp2_hit"):
        return "win"
    if record.get("exit_reason") in ("profit_exit", "partial_win", "trend_exhaustion_exit"):
        return "win"
    if record.get("outcome") == "loss" or record.get("exit_reason") == "sl_hit":
        return "loss"
    if record.get("outcome") == "invalidated" or record.get("exit_reason") in (
        "invalidated",
        "confidence_lost",
        "structure_changed",
        "chop",
        "stale_context",
        "profit_reversal",
        "replaced",
    ):
        return "loss"
    return "loss"


def _normalize_trade_outcome(record: dict) -> dict:
    """Repair inconsistent rows (e.g. TP2 HIT label + outcome loss)."""
    rec = dict(record)
    if not _is_trade_action(rec.get("action", "")):
        return rec
    result = _resolve_trade_result(rec)
    if result == "win":
        rec["outcome"] = "win"
        rec["status"] = "closed"
        rec["exit_reason"] = "tp2_hit" if rec.get("tp2_hit") else "tp1_hit"
    elif result == "loss" and not _is_open_trade(rec):
        if rec.get("exit_reason") == "sl_hit" or rec.get("outcome") == "loss":
            rec["outcome"] = "loss"
        else:
            rec["outcome"] = "invalidated"
        rec["status"] = "closed"
    rec["outcome_label"] = _outcome_label(rec)
    rec["tp1_status"] = _tp_cell(rec, 1)
    rec["tp2_status"] = _tp_cell(rec, 2)
    return rec


def _outcome_label(record: dict) -> str:
    if _is_open_trade(record):
        return "⏳ RUNNING"
    result = _resolve_trade_result(record)
    if result == "win":
        if record.get("tp2_hit") or record.get("exit_reason") == "tp2_hit":
            return "✅ TP2 HIT"
        return "✅ TP1 HIT"
    if result == "loss":
        if record.get("exit_reason") == "sl_hit" or record.get("outcome") == "loss":
            return "❌ SL HIT"
        return "⚪ INVALIDATED"
    return "⏳ RUNNING"


def _tp_cell(record: dict, level: int) -> str:
    price_key = "take_profit" if level == 1 else "take_profit_2"
    price = record.get(price_key)
    hit = record.get(f"tp{level}_hit")
    if hit or (level == 2 and record.get("outcome") == "win"):
        return "HIT ✅"
    if record.get("outcome") in ("running", "open") or record.get("status") == "running":
        return "RUNNING"
    if record.get("outcome") in ("loss", "invalidated", "win"):
        return "—"
    return "RUNNING"


def _repair_record_points(record: dict, current_price: float | None = None) -> dict:
    """Fix corrupted points (e.g. stored entry price instead of P/L)."""
    rec = dict(record)
    price = current_price if valid_price(current_price) else None
    entry = rec.get("entry")
    action = rec.get("action", "")
    if price is None and valid_price(rec.get("closed_at_price")):
        price = float(rec["closed_at_price"])
    pts = sanitize_stored_points(rec.get("points"), entry, price, action)
    rec["points"] = pts
    mp = rec.get("max_profit_points")
    md = rec.get("max_drawdown_points")
    if mp is not None and entry is not None and abs(float(mp) - float(entry)) < 1:
        rec["max_profit_points"] = max(0, pts) if pts > 0 else 0
    elif mp is not None and abs(float(mp)) > config.MAX_TRADE_POINTS:
        rec["max_profit_points"] = max(0, pts) if pts > 0 else 0
    if md is not None and entry is not None and abs(float(md)) > config.MAX_TRADE_POINTS:
        rec["max_drawdown_points"] = min(0, pts) if pts < 0 else float(md or 0)
    return rec


def _migrate_history_file() -> None:
    """Strip WAIT rows; dedupe trades by record_id; preserve all trades up to max."""
    _ensure_data_dir()
    if not os.path.exists(config.SIGNAL_HISTORY_FILE):
        return
    try:
        with open(config.SIGNAL_HISTORY_FILE, encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError):
        return
    if not isinstance(raw, list):
        return

    by_id: dict[str, dict] = {}
    for r in raw:
        if not _is_trade_action(r.get("action", "")):
            continue
        rid = r.get("record_id") or _record_id(
            r.get("candle_time", ""),
            _normalize_action(r.get("action", "")),
            r.get("entry"),
        )
        r["record_id"] = rid
        if rid in by_id:
            existing = by_id[rid]
            if (r.get("timestamp") or "") >= (existing.get("timestamp") or ""):
                by_id[rid] = {**existing, **r}
        else:
            by_id[rid] = r

    merged = list(by_id.values())
    merged = [_normalize_trade_outcome(_repair_record_points(r)) for r in merged]
    merged.sort(key=lambda x: x.get("timestamp") or "")
    if len(merged) != len(raw) or any(r.get("action") == "WAIT" for r in raw):
        _save_history(merged)


def _build_trade_record(
    signal=None,
    active: dict | None = None,
    candle_time: str = "",
    existing: dict | None = None,
) -> dict:
    # Use closed active_signal.json for journal archive (active=False but entry set).
    src = active if active and (active.get("active") or active.get("entry")) else {}
    action = _normalize_action(src.get("action") or (getattr(signal, "action", None) if signal else ""))
    entry = src.get("entry") or (getattr(signal, "entry", None) if signal else None)
    ct = src.get("entry_candle_time") or candle_time or (
        getattr(signal, "closed_candle_time", "") if signal else ""
    )

    research = (getattr(signal, "research", None) if signal else None) or {}
    reason_summary = ""
    if signal:
        parts = []
        if research.get("technical_analysis_summary"):
            parts.append(research["technical_analysis_summary"][:200])
        elif getattr(signal, "reason", ""):
            parts.append(str(signal.reason)[:200])
        reason_summary = " · ".join(parts)[:300]

    pattern = ""
    if signal:
        pattern = (
            research.get("pattern_display")
            or ", ".join(getattr(signal, "candle_patterns", []) or [])[:2]
            or getattr(signal, "candle_reason", "")
        )

    ts = _fixed_timestamp(existing, src if src else None)
    rec = {
        "timestamp": ts,
        "signal_created_at": ts,
        "candle_time": ct,
        "record_id": _record_id(ct, action, entry),
        "action": action,
        "signal": action,
        "confidence": float(
            src.get("entry_confidence")
            or (getattr(signal, "entry_confidence", None) if signal else None)
            or (getattr(signal, "confidence_pct", 0) if signal else 0)
            or 0
        ),
        "entry": entry,
        "stop_loss": src.get("stop_loss") or (getattr(signal, "stop_loss", None) if signal else None),
        "take_profit": src.get("take_profit") or (getattr(signal, "take_profit", None) if signal else None),
        "take_profit_2": src.get("take_profit_2") or (getattr(signal, "take_profit_2", None) if signal else None),
        "tp1": src.get("take_profit") or (getattr(signal, "take_profit", None) if signal else None),
        "tp2": src.get("take_profit_2") or (getattr(signal, "take_profit_2", None) if signal else None),
        "risk_reward": src.get("risk_reward") or (getattr(signal, "risk_reward", None) if signal else None),
        "market_state": src.get("market_state")
        or src.get("entry_market_state")
        or (getattr(signal, "market_state", "") if signal else ""),
        "trend": getattr(signal, "trend", "") if signal else src.get("trend", ""),
        "candle_pattern": pattern or src.get("candle_pattern") or "",
        "reason_summary": reason_summary,
        "status": "running",
        "outcome": "running",
        "outcome_label": "⏳ RUNNING",
        "points": float(src.get("current_pnl_points", 0) or 0),
        "max_profit": float(src.get("max_profit_points", 0) or 0),
        "max_drawdown": float(src.get("max_drawdown_points", 0) or 0),
        "max_profit_points": float(src.get("max_profit_points", 0) or 0),
        "max_drawdown_points": float(src.get("max_drawdown_points", 0) or 0),
        "tp1_hit": bool(src.get("tp1_hit", False)),
        "tp2_hit": bool(src.get("tp2_hit", False)),
        "tp1_status": "RUNNING",
        "tp2_status": "RUNNING",
        "exit_reason": None,
        "volume_ratio": getattr(signal, "volume_ratio", None) if signal else None,
        "fake_breakout": getattr(signal, "fake_breakout", False) if signal else False,
        "fake_trap_type": getattr(signal, "fake_trap_type", "") if signal else "",
    }
    if existing:
        rec = {**existing, **{k: v for k, v in rec.items() if v is not None}}
        rec["timestamp"] = _fixed_timestamp(existing)
    return rec


def _merge_trade_row(existing: dict, updates: dict) -> dict:
    merged = {**existing, **updates}
    merged["timestamp"] = _fixed_timestamp(existing)
    merged["signal_created_at"] = existing.get("signal_created_at") or merged["timestamp"]
    merged["outcome_label"] = _outcome_label(merged)
    merged["tp1_status"] = _tp_cell(merged, 1)
    merged["tp2_status"] = _tp_cell(merged, 2)
    merged["max_profit"] = merged.get("max_profit_points", merged.get("max_profit", 0))
    merged["max_drawdown"] = merged.get("max_drawdown_points", merged.get("max_drawdown", 0))
    return merged


def _evaluate_running(record: dict, current_price: float, active: dict | None = None) -> dict:
    record = dict(record)
    if not _is_trade_action(record.get("action", "")):
        return record
    if not valid_price(current_price):
        return _repair_record_points(record)
    if record.get("outcome") not in (None, "open", "running"):
        return _repair_record_points(record, current_price)

    entry = record.get("entry")
    if not valid_price(entry):
        return record

    entry = float(entry)
    tp1 = float(record.get("take_profit") or record.get("tp1") or 0)
    tp2 = float(record.get("take_profit_2") or record.get("tp2") or tp1 or 0)
    sl = float(record.get("stop_loss") or 0)
    if not tp1 or not sl:
        return record

    if active and active.get("active"):
        record["tp1_hit"] = bool(active.get("tp1_hit", record.get("tp1_hit")))
        record["tp2_hit"] = bool(active.get("tp2_hit", record.get("tp2_hit")))
        ap = active.get("current_pnl_points")
        if ap is not None and valid_price(entry):
            pnl_active = calc_points_from_action(record["action"], entry, current_price)
            if pnl_active is not None:
                record["points"] = pnl_active
        if active.get("max_profit_points") is not None:
            mp = float(active.get("max_profit_points", 0))
            if abs(mp) < config.MAX_TRADE_POINTS:
                record["max_profit_points"] = mp
        if active.get("max_drawdown_points") is not None:
            md = float(active.get("max_drawdown_points", 0))
            if abs(md) < config.MAX_TRADE_POINTS:
                record["max_drawdown_points"] = md

    action = record["action"]
    pnl = calc_points_from_action(action, entry, current_price)
    if pnl is None:
        return _repair_record_points(record, current_price)

    if "BUY" in action:
        if current_price >= tp2:
            record.update(
                outcome="win",
                exit_reason="tp2_hit",
                tp2_hit=True,
                tp1_hit=True,
                points=pnl,
                status="closed",
            )
        elif current_price >= tp1:
            record.update(tp1_hit=True, outcome="running", status="running", points=pnl)
        elif current_price <= sl:
            record.update(outcome="loss", exit_reason="sl_hit", points=pnl, status="closed")
        else:
            record.update(outcome="running", status="running", points=pnl)
    else:
        if current_price <= tp2:
            record.update(
                outcome="win",
                exit_reason="tp2_hit",
                tp2_hit=True,
                tp1_hit=True,
                points=pnl,
                status="closed",
            )
        elif current_price <= tp1:
            record.update(tp1_hit=True, outcome="running", status="running", points=pnl)
        elif current_price >= sl:
            record.update(outcome="loss", exit_reason="sl_hit", points=pnl, status="closed")
        else:
            record.update(outcome="running", status="running", points=pnl)

    record["max_profit_points"] = max(
        float(record.get("max_profit_points", 0) or 0), pnl
    )
    record["max_drawdown_points"] = min(
        float(record.get("max_drawdown_points", 0) or 0), pnl
    )
    if abs(record["max_profit_points"]) > config.MAX_TRADE_POINTS:
        record["max_profit_points"] = max(0, pnl)
    if abs(record["max_drawdown_points"]) > config.MAX_TRADE_POINTS:
        record["max_drawdown_points"] = min(0, pnl)
    record["max_profit"] = record["max_profit_points"]
    record["max_drawdown"] = record["max_drawdown_points"]
    record["outcome_label"] = _outcome_label(record)
    record["tp1_status"] = _tp_cell(record, 1)
    record["tp2_status"] = _tp_cell(record, 2)
    return record


def _find_by_record_id(history: list[dict], record_id: str) -> int | None:
    for i in range(len(history) - 1, -1, -1):
        if history[i].get("record_id") == record_id:
            return i
    return None


def _find_running_index(history: list[dict], record_id: str | None = None) -> int | None:
    if record_id:
        idx = _find_by_record_id(history, record_id)
        if idx is not None:
            return idx
    for i in range(len(history) - 1, -1, -1):
        if history[i].get("outcome") in ("open", "running"):
            return i
    return None


def _archive_closed_active_if_needed(history: list[dict]) -> list[dict]:
    """Persist last closed active_signal.json into journal if missing."""
    from signal_lifecycle import get_active_for_dashboard

    active = get_active_for_dashboard()
    if active.get("active") or not active.get("entry"):
        return history
    rid = _record_id(
        active.get("entry_candle_time", ""),
        _normalize_action(active.get("action", "")),
        active.get("entry"),
    )
    if _find_by_record_id(history, rid) is not None:
        return history
    reason = active.get("close_reason", "invalidated")
    row = _build_trade_record(active=active, candle_time=active.get("entry_candle_time", ""))
    if not row.get("market_state") and active.get("entry_market_state"):
        row["market_state"] = active["entry_market_state"]
    if active.get("tp2_hit") or active.get("tp1_hit"):
        row.update(
            outcome="win",
            exit_reason="tp2_hit" if active.get("tp2_hit") else "tp1_hit",
            status="closed",
            tp1_hit=bool(active.get("tp1_hit")),
            tp2_hit=bool(active.get("tp2_hit")),
        )
    elif reason == "sl_hit":
        row.update(outcome="loss", exit_reason="sl_hit", status="closed")
    else:
        row.update(outcome="invalidated", exit_reason=reason, status="closed")
    row["points"] = active.get("current_pnl_points", 0)
    row["closed_at"] = active.get("closed_at", _utc_now_iso())
    row = _normalize_trade_outcome(row)
    history.append(_merge_trade_row(row, row))
    return history


def reconcile_active_trade() -> None:
    from signal_lifecycle import get_active_for_dashboard

    history = _load_history()
    history = _archive_closed_active_if_needed(history)
    if history:
        _save_history(history)

    active = get_active_for_dashboard()
    if not active.get("active"):
        return
    history = _load_history()
    rid = _record_id(
        active.get("entry_candle_time", ""),
        _normalize_action(active.get("action", "")),
        active.get("entry"),
    )
    idx = _find_by_record_id(history, rid)
    row = _build_trade_record(active=active, candle_time=active.get("entry_candle_time", ""))
    if idx is not None:
        history[idx] = _merge_trade_row(history[idx], row)
    else:
        history.append(row)
    _save_history(history)


def sync_signal_history(signal, current_price: float | None, closed_candle_time: str = "") -> None:
    """
    Trades only — WAIT is never stored.
    Updates running trade in-place; appends new BUY/SELL once per record_id.
    """
    if not config.PAPER_TRADING:
        return

    from signal_lifecycle import get_active_for_dashboard

    price = float(current_price or getattr(signal, "price", 0) or 0)
    active = get_active_for_dashboard()
    history = _load_history()

    for i, rec in enumerate(history):
        if rec.get("outcome") in ("open", "running"):
            history[i] = _evaluate_running(
                dict(rec), price, active if active.get("active") else None
            )
            history[i] = _merge_trade_row(history[i], history[i])

    is_active = bool(getattr(signal, "is_active_signal", False)) or active.get("active")

    if is_active:
        rid = _record_id(
            active.get("entry_candle_time", ""),
            _normalize_action(active.get("action", "")),
            active.get("entry"),
        )
        idx = _find_by_record_id(history, rid)
        existing = history[idx] if idx is not None else None
        row = _build_trade_record(signal, active, closed_candle_time, existing)
        evaluated = _evaluate_running(row, price, active)
        if idx is not None:
            history[idx] = _merge_trade_row(history[idx], evaluated)
        else:
            history.append(_merge_trade_row(evaluated, evaluated))
        _save_history(history)
        return

    action = _normalize_action(getattr(signal, "action", "") or "WAIT")
    if not _is_trade_action(action):
        _save_history(history)
        return

    rid = _record_id(closed_candle_time, action, getattr(signal, "entry", None))
    if _find_by_record_id(history, rid) is not None:
        _save_history(history)
        return

    row = _build_trade_record(signal, None, closed_candle_time)
    history.append(_evaluate_running(row, price, None))
    _save_history(history)


def open_active_trade(active: dict, candle_time: str, market_state: str = "", signal=None) -> None:
    if not config.PAPER_TRADING:
        return
    active = dict(active)
    if market_state:
        active["market_state"] = market_state
    history = _load_history()
    rid = _record_id(candle_time, _normalize_action(active.get("action", "")), active.get("entry"))
    idx = _find_by_record_id(history, rid)
    existing = history[idx] if idx is not None else None
    row = _build_trade_record(signal=signal, active=active, candle_time=candle_time, existing=existing)
    if idx is not None:
        history[idx] = _merge_trade_row(history[idx], row)
    else:
        history.append(row)
    _save_history(history)
    state = _load_state()
    state.update(last_record_id=rid, last_action=row["action"])
    _save_state(state)


def close_active_trade(active: dict, live_price: float, reason: str, signal=None) -> None:
    if not config.PAPER_TRADING:
        return
    history = _load_history()
    rid = _record_id(
        active.get("entry_candle_time", ""),
        _normalize_action(active.get("action", "")),
        active.get("entry"),
    )
    idx = _find_by_record_id(history, rid)
    if idx is None:
        idx = _find_running_index(history)
    if idx is None:
        return

    rec = _evaluate_running(dict(history[idx]), live_price, active)
    if rec.get("tp2_hit") or rec.get("tp1_hit"):
        rec.update(
            outcome="win",
            exit_reason="tp2_hit" if rec.get("tp2_hit") else "tp1_hit",
            status="closed",
        )
    elif reason == "sl_hit":
        rec.update(outcome="loss", exit_reason="sl_hit", status="closed")
    else:
        rec.update(
            outcome="invalidated",
            exit_reason=reason or "invalidated",
            status="closed",
        )
    rec["closed_at"] = _utc_now_iso()
    rec = _normalize_trade_outcome(rec)
    history[idx] = _merge_trade_row(history[idx], rec)
    _record_learning_on_close(rec, active, reason)
    _save_history(history)


def _record_learning_on_close(rec: dict, active: dict, reason: str) -> None:
    try:
        from trade_learning import record_failure_postmortem, record_winning_pattern

        if rec.get("tp2_hit") or rec.get("tp1_hit") or rec.get("outcome") == "win":
            record_winning_pattern(rec, active)
        elif reason == "sl_hit" or rec.get("outcome") == "loss":
            record_failure_postmortem(rec, active, "sl_hit")
        else:
            record_failure_postmortem(rec, active, reason or "invalidated")
    except Exception:
        pass


def record_signal(signal, current_price: float | None, closed_candle_time: str = "") -> None:
    sync_signal_history(signal, current_price, closed_candle_time)


def _parse_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _today_trades(all_trades: list[dict]) -> list[dict]:
    today = datetime.now(timezone.utc).date()
    out = []
    for r in all_trades:
        ts = _parse_ts(r.get("timestamp", ""))
        if ts and ts.date() == today:
            out.append(r)
    return out


def _compute_performance(trades: list[dict]) -> dict[str, Any]:
    """Stats from completed BUY/SELL only. TP1/TP2 = WIN; SL/invalidated = LOSS."""
    trade_rows = [t for t in trades if _is_trade_action(t.get("action", ""))]
    completed = [t for t in trade_rows if _is_completed_trade(t)]
    running = [t for t in trade_rows if _is_open_trade(t)]

    wins = 0
    losses = 0
    tp1_wins = 0
    tp2_wins = 0
    sl_losses = 0
    for t in completed:
        result = _resolve_trade_result(t)
        if result == "win":
            wins += 1
            if t.get("tp2_hit"):
                tp2_wins += 1
            elif t.get("tp1_hit"):
                tp1_wins += 1
        elif result == "loss":
            losses += 1
            if t.get("exit_reason") == "sl_hit" or t.get("outcome") == "loss":
                sl_losses += 1

    decided = wins + losses
    win_rate = round(wins / decided * 100, 1) if decided else 0.0
    accuracy = win_rate  # accuracy = win rate on completed trades (TP1+ counts as win)

    points_list = [float(t.get("points") or 0) for t in completed if t.get("points") is not None]
    total_points = round(sum(points_list), 2) if points_list else 0.0

    rr_vals = [float(t.get("risk_reward") or 0) for t in trade_rows if t.get("risk_reward")]
    avg_rr = round(sum(rr_vals) / len(rr_vals), 2) if rr_vals else 0.0

    best = max(points_list) if points_list else 0.0
    worst = min(points_list) if points_list else 0.0

    buy_count = sum(1 for t in trade_rows if "BUY" in t.get("action", ""))
    sell_count = sum(
        1 for t in trade_rows if "SELL" in t.get("action", "") and "BUY" not in t.get("action", "")
    )

    n_completed = len(completed) or 1
    return {
        "total_signals": len(trade_rows),
        "buy_count": buy_count,
        "sell_count": sell_count,
        "wait_count": 0,
        "win_rate_pct": win_rate,
        "accuracy_pct": accuracy,
        "sl_hit_pct": round(sl_losses / n_completed * 100, 1) if completed else 0.0,
        "tp1_hit_pct": round(tp1_wins / n_completed * 100, 1) if completed else 0.0,
        "tp2_hit_pct": round(tp2_wins / n_completed * 100, 1) if completed else 0.0,
        "avg_rr": avg_rr,
        "total_points": total_points,
        "best_trade": best,
        "worst_trade": worst,
        "wins": wins,
        "losses": losses,
        "closed_trades": len(completed),
        "running_trades": len(running),
    }


def get_backtest_stats(current_price: float) -> dict[str, Any]:
    from signal_lifecycle import get_active_for_dashboard
    from market_data import fetch_live_price

    if not valid_price(current_price):
        try:
            current_price = fetch_live_price()
        except Exception:
            current_price = 0.0

    active = get_active_for_dashboard()
    history = _load_history()

    if valid_price(current_price):
        for i, rec in enumerate(history):
            if rec.get("outcome") in ("open", "running"):
                evaluated = _evaluate_running(
                    dict(rec), current_price, active if active.get("active") else None
                )
                history[i] = _merge_trade_row(history[i], evaluated)
        _save_history(history)

    all_trades = _trades_only(history)
    today_trades = _today_trades(all_trades)

    if active.get("active"):
        rid = _record_id(
            active.get("entry_candle_time", ""),
            _normalize_action(active.get("action", "")),
            active.get("entry"),
        )
        if not any(t.get("record_id") == rid for t in today_trades):
            side = active.get("side", "")
            if side == "BUY":
                today_trades = today_trades + [{"action": "BUY", "outcome": "running"}]
            elif side == "SELL":
                today_trades = today_trades + [{"action": "SELL", "outcome": "running"}]

    today_perf = _compute_performance(today_trades)
    all_perf = _compute_performance(all_trades)

    open_signal = None
    if active.get("active"):
        side = active.get("side", "BUY")
        pnl = active.get("current_pnl_points", 0)
        sign = "+" if pnl >= 0 else ""
        open_signal = f"{side} ACTIVE — {sign}{pnl} points"
    today_perf["current_open_signal"] = open_signal

    display = []
    for r in reversed(all_trades[-config.SIGNAL_HISTORY_DISPLAY :]):
        row = dict(r)
        row["outcome_label"] = row.get("outcome_label") or _outcome_label(row)
        row["tp1_status"] = row.get("tp1_status") or _tp_cell(row, 1)
        row["tp2_status"] = row.get("tp2_status") or _tp_cell(row, 2)
        display.append(row)

    learning = {}
    try:
        from trade_learning import get_learning_dashboard

        learning = get_learning_dashboard(
            completed_trades=all_perf.get("closed_trades", 0),
            win_rate_pct=all_perf.get("win_rate_pct", 0),
        )
    except Exception:
        try:
            from trade_learning import get_learning_summary

            learning = get_learning_summary()
        except Exception:
            pass

    return {
        "paper_trading": config.PAPER_TRADING,
        "total_signals": all_perf["total_signals"],
        "buy_signals": all_perf["buy_count"],
        "sell_signals": all_perf["sell_count"],
        "wait_signals": 0,
        "trade_signals": all_perf["total_signals"],
        "closed_trades": all_perf["closed_trades"],
        "winning_trades": all_perf["wins"],
        "losing_trades": all_perf["losses"],
        "wins": all_perf["wins"],
        "losses": all_perf["losses"],
        "accuracy_pct": all_perf["accuracy_pct"],
        "win_rate_pct": all_perf["win_rate_pct"],
        "total_points": all_perf["total_points"],
        "open_signal_status": open_signal,
        "current_open_signal": open_signal,
        "active_lifecycle": active if active.get("active") else None,
        "last_signals": display,
        "signal_history": display,
        "journal_total": len(all_trades),
        "learning": learning,
        "today": today_perf,
        "all_time": all_perf,
    }


def get_history_api() -> dict[str, Any]:
    from market_data import fetch_live_price

    try:
        price = fetch_live_price()
    except Exception:
        price = 0.0
    return get_backtest_stats(price)


def _startup_journal() -> None:
    _migrate_history_file()
    reconcile_active_trade()


_startup_journal()
