"""
Adaptive live signal evolution — upgrade, downgrade, exit warnings after entry.
"""

from __future__ import annotations

from typing import Any


def evaluate_signal_evolution(
    active: dict,
    live_price: float,
    monitor: dict,
    research: dict | None = None,
) -> dict[str, Any]:
    if not active.get("active"):
        return {"state": "idle"}

    side = active.get("side", "BUY")
    entry_c = float(active.get("entry_confidence", 0) or 0)
    live_c = float(monitor.get("live_confidence", entry_c) or entry_c)
    pnl = float(active.get("current_pnl_points", 0) or 0)
    research = research or monitor.get("research") or {}
    intel = research.get("market_intel") or {}

    state = "stable"
    alerts: list[str] = []
    recommendation = "Hold — thesis intact"

    if live_c >= entry_c + 12 and pnl > 0:
        state = "upgrade"
        alerts.append(f"Confidence upgraded {entry_c:.0f}% → {live_c:.0f}%")
        recommendation = "Thesis strengthening — trail stop / hold for TP2"
    elif live_c <= entry_c - 15:
        state = "downgrade"
        alerts.append(f"Confidence downgraded {entry_c:.0f}% → {live_c:.0f}%")
        recommendation = "Thesis weakening — tighten stop or partial exit"
    elif pnl >= 150 and intel.get("edge_score", 50) < 45:
        state = "profit_book"
        alerts.append("Edge fading while in profit")
        recommendation = "Consider profit booking — institutional edge lost"

    tm = monitor.get("trade_management") or {}
    if tm.get("should_alert"):
        state = "exit_alert"
        alerts.append("Dynamic exit — reversal risk elevated")

    return {
        "state": state,
        "alerts": alerts,
        "recommendation": recommendation,
        "live_confidence": live_c,
        "entry_confidence": entry_c,
        "pnl_points": pnl,
    }
