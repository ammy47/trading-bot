"""
Trading session context — Asia range, London open, New York volatility (UTC).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def analyze_session(now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    h = now.hour

    if 0 <= h < 7:
        session = "Asia"
        bias = "range"
        note = "Asia session — often range/chop; fade extremes or wait for London"
        vol_expect = "low"
        prefer_breakout = False
    elif 7 <= h < 12:
        session = "London"
        bias = "trend"
        note = "London open — trend initiation / liquidity grabs common"
        vol_expect = "medium-high"
        prefer_breakout = True
    elif 12 <= h < 16:
        session = "London-NY overlap"
        bias = "trend"
        note = "London/NY overlap — highest liquidity, best trend follow-through"
        vol_expect = "high"
        prefer_breakout = True
    elif 16 <= h < 21:
        session = "New York"
        bias = "volatility"
        note = "NY session — expansion moves, watch fake breakouts at highs/lows"
        vol_expect = "high"
        prefer_breakout = True
    else:
        session = "Late NY / Asia handoff"
        bias = "fade"
        note = "Late session — reduced follow-through, tighten risk"
        vol_expect = "low-medium"
        prefer_breakout = False

    return {
        "session": session,
        "session_bias": bias,
        "volatility_expectation": vol_expect,
        "prefer_breakout": prefer_breakout,
        "utc_hour": h,
        "summary": note,
        "is_asia_range": session == "Asia",
        "is_high_vol_window": session in ("London", "London-NY overlap", "New York"),
    }
