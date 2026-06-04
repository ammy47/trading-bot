"""
BTCUSDT points (USD price difference) — validated P/L calculation.

Bug fix: never treat live price as 0; never store entry price as points.
"""

from __future__ import annotations

import config

# Max realistic single-trade move on BTC 15m (~8% at 90k)
MAX_ABS_POINTS = float(getattr(config, "MAX_TRADE_POINTS", 8000))


def trade_side(action: str) -> str:
    if not action:
        return "BUY"
    return "SELL" if "SELL" in action.upper() else "BUY"


def valid_price(price: float | None) -> bool:
    try:
        p = float(price or 0)
    except (TypeError, ValueError):
        return False
    return 5000 < p < 500_000


def valid_entry(entry: float | None) -> bool:
    return valid_price(entry)


def calc_points(side: str, entry: float | None, price: float | None) -> float | None:
    """Signed P/L in USD points (BTC price delta)."""
    if not valid_entry(entry) or not valid_price(price):
        return None
    e = float(entry)
    p = float(price)
    if side.upper() == "SELL":
        pts = round(e - p, 2)
    else:
        pts = round(p - e, 2)
    if abs(pts) > MAX_ABS_POINTS:
        return None
    return pts


def calc_points_from_action(action: str, entry: float | None, price: float | None) -> float | None:
    return calc_points(trade_side(action), entry, price)


def sanitize_stored_points(
    points: float | None,
    entry: float | None,
    price: float | None,
    action: str,
) -> float:
    """Fix corrupted journal rows (e.g. points == entry price)."""
    if points is not None and entry is not None:
        try:
            pt, en = float(points), float(entry)
            if abs(pt - en) < 1.0 and abs(pt) > 1000:
                points = None
            elif abs(pt) > MAX_ABS_POINTS:
                points = None
        except (TypeError, ValueError):
            points = None

    recalc = calc_points_from_action(action, entry, price)
    if recalc is not None:
        return recalc
    if points is not None:
        try:
            pt = float(points)
            if abs(pt) <= MAX_ABS_POINTS:
                return round(pt, 2)
        except (TypeError, ValueError):
            pass
    return 0.0


def format_points(pts: float | None) -> str:
    if pts is None:
        return "—"
    return f"{pts:+.0f} pts" if pts != 0 else "0 pts"
