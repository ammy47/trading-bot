"""One-shot implementation proof script — run: python verify_proof.py"""
import json
import threading
import time

import config
from always_on_monitor import get_state, start_background, tick
from points_utils import calc_points_from_action, sanitize_stored_points
from quality_gate import apply_quality_gate
from signal_classifier import classify_from_score, enforce_score_action
from signal_lifecycle import _check_price_events

print("=" * 60)
print("1. EFFECTIVE THRESHOLDS (runtime via config.py + .env)")
print("=" * 60)
for k in (
    "QUALITY_MIN_EDGE_FACTORS",
    "QUALITY_MIN_SCORE",
    "CONFIDENCE_WAIT_MAX",
    "CONFIDENCE_WATCHLIST",
    "CONFIDENCE_TRADE",
    "CONFIDENCE_STRONG",
    "SCAN_INTERVAL_SECONDS",
    "ALWAYS_ON_INTERVAL_SEC",
    "LIVE_CONFIDENCE_INVALIDATE",
    "CONFIDENCE_DROP_INVALIDATE",
):
    print(f"  {k} = {getattr(config, k)}")

print("\n" + "=" * 60)
print("2. POINTS FIX PROOF")
print("=" * 60)
print("  SELL entry=73495 price=0 ->", calc_points_from_action("SELL", 73495.91, 0))
print("  SELL entry=73495 price=73300 ->", calc_points_from_action("SELL", 73495.91, 73300))
print("  sanitize corrupt ->", sanitize_stored_points(73495.91, 73495.91, 73300, "SELL"))

print("\n" + "=" * 60)
print("3. WATCHLIST -> BUY PROMOTION")
print("=" * 60)
r = {"early_bull_confirmations": ["a", "b", "c", "d"], "early_bear_confirmations": []}
mi_wl = {"bull_edge_count": 2, "bear_edge_count": 0, "quality_score": 65}
a, c, m = apply_quality_gate("WATCHLIST BUY", 65, 65, 40, r, mi_wl, {}, {"is_asia_range": False}, {})
print("  T0 WATCHLIST:", a, c, m.get("notes"))
mi_buy = {"bull_edge_count": 4, "bear_edge_count": 0, "quality_score": 74}
a, c, m = apply_quality_gate("WATCHLIST BUY", 72, 74, 38, r, mi_buy, {}, {"is_asia_range": False}, {})
print("  T1 PROMOTED:", a, c, "promoted=", m.get("promoted"), m.get("notes"))

print("\n" + "=" * 60)
print("4. SIGNAL FLOW WATCHLIST -> BUY -> TP1 -> TP2 (confidence)")
print("=" * 60)
for s in [62, 72, 78, 88]:
    print(f"  score {s}% -> {classify_from_score('bull', s)}")
active = {
    "side": "BUY",
    "entry": 90000,
    "stop_loss": 89500,
    "take_profit": 90500,
    "take_profit_2": 91000,
    "tp1_hit": False,
    "tp2_hit": False,
    "max_profit_points": 0,
    "max_drawdown_points": 0,
}
flow = [
    (90200, "WATCHLIST 65% -> edge building", 65),
    (90400, "BUY 74% promoted", 74),
    (90550, "TP1 hit conf 78%", 78),
    (91100, "TP2 hit conf 82%", 82),
]
for px, label, conf in flow:
    ev, active = _check_price_events(active, px)
    print(f"  {label} | price={px} event={ev} tp1={active['tp1_hit']} tp2={active['tp2_hit']} pnl={active['current_pnl_points']} conf={conf}%")

print("\n" + "=" * 60)
print("5. BACKGROUND MONITOR (daemon thread, dashboard-independent)")
print("=" * 60)
tick_result = tick()
print("  tick ok:", tick_result.get("ok"), "updated_at:", tick_result.get("updated_at"))
start_background(interval_sec=2)
time.sleep(2.5)
for t in threading.enumerate():
    print(f"  thread {t.name!r} daemon={t.daemon} alive={t.is_alive()}")
st = get_state()
print("  always_on_state:", json.dumps({k: st.get(k) for k in ["ok", "updated_at", "live_price", "news_sentiment"]}, indent=2))

print("\n" + "=" * 60)
print("6. APP.PY STARTUP WIRING (grep proof)")
print("=" * 60)
with open("app.py", encoding="utf-8") as f:
    lines = f.readlines()
for i, line in enumerate(lines[268:282], start=269):
    print(f"  app.py:{i}: {line.rstrip()}")
