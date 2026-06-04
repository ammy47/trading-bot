"""Configuration for the professional BTCUSDT signal system."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env from project root (same folder as this file)
_ROOT = Path(__file__).resolve().parent
_ENV_FILE = _ROOT / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=True)


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _is_placeholder(value: str) -> bool:
    if not value:
        return True
    upper = value.upper()
    placeholders = (
        "PASTE_",
        "YOUR_",
        "CHANGE_ME",
        "REPLACE_",
        "INSERT_",
        "xxx",
    )
    return any(upper.startswith(p) or p in upper for p in placeholders) or value in (
        "your_bot_token",
        "your_chat_id",
        "your_binance_api_key_here",
        "your_binance_secret_here",
    )


def _env_first(*keys: str, default: str = "") -> str:
    """Return first non-empty, non-placeholder env value."""
    for key in keys:
        raw = _clean(os.getenv(key))
        if raw and not _is_placeholder(raw):
            return raw
    return default


# --- Market ---
SYMBOL = "BTCUSDT"
INTERVAL = "15m"
# 7 days of 15m bars (96/day) — market memory lookback
CANDLE_LIMIT = int(os.getenv("CANDLE_LIMIT", "672"))
MEMORY_LOOKBACK_DAYS = int(os.getenv("MEMORY_LOOKBACK_DAYS", "7"))
MEMORY_MIN_DAYS = int(os.getenv("MEMORY_MIN_DAYS", "5"))
MEMORY_WEIGHT_24H = float(os.getenv("MEMORY_WEIGHT_24H", "0.45"))
MEMORY_WEIGHT_3D = float(os.getenv("MEMORY_WEIGHT_3D", "0.30"))
MEMORY_WEIGHT_5D = float(os.getenv("MEMORY_WEIGHT_5D", "0.15"))
MEMORY_WEIGHT_ALLTIME = float(os.getenv("MEMORY_WEIGHT_ALLTIME", "0.10"))
MEMORY_ZONE_FILE = os.getenv("MEMORY_ZONE_FILE", "data/market_memory.json")
MEMORY_ZONE_TOLERANCE_PCT = float(os.getenv("MEMORY_ZONE_TOLERANCE_PCT", "0.35"))
MEMORY_MIN_TOUCHES_STRONG = int(os.getenv("MEMORY_MIN_TOUCHES_STRONG", "3"))

# --- Indicators ---
EMA_FAST = 20
EMA_SLOW = 50
EMA_TREND = 200
RSI_PERIOD = 14
ATR_PERIOD = 14
VOLUME_LOOKBACK = 20

RSI_BULL_MIN = 50
RSI_BULL_MAX = 68
RSI_BEAR_MIN = 32
RSI_BEAR_MAX = 50
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
RSI_EXTREME_OVERSOLD = 25
RSI_EXTREME_OVERBOUGHT = 75

VOLUME_SPIKE_MULTIPLIER = 1.5
TREND_STRENGTH_MIN = 0.08  # % distance EMA20 vs EMA50

# --- Swings / S&R ---
SWING_LOOKBACK = 20
BREAKOUT_PIERCE_PCT = 0.001
FAKE_BREAKOUT_WICK_RATIO = 0.6
SUPPORT_RESISTANCE_BUFFER = 0.0015

# --- Candle patterns ---
DOJI_BODY_RATIO = 0.1
HAMMER_WICK_RATIO = 0.55
HAMMER_MAX_BODY_RATIO = 0.35
HAMMER_OPPOSITE_WICK_MAX = 0.15
STRONG_BODY_RATIO = 0.55
REJECTION_WICK_RATIO = 0.5
LIQUIDITY_SWEEP_PIERCE_PCT = 0.0015
LIQUIDITY_SWEEP_WICK_RATIO = 0.45
MIN_CANDLE_SCORE_CONFIRM = 15
PATTERN_SCORE_ENGULFING = 25
PATTERN_SCORE_HAMMER = 20
PATTERN_SCORE_REJECTION = 22
PATTERN_SCORE_LIQUIDITY = 28
PATTERN_SCORE_BREAKOUT = 24
PATTERN_SCORE_FAKE_TRAP = 18
PATTERN_SCORE_MAX = 50

# --- Risk / levels ---
ATR_SL_MULTIPLIER = 1.5
ATR_TP_MULTIPLIER = 3.0
MIN_RISK_REWARD = 2.0
SWING_SL_BUFFER = 0.0012
MAX_SL_PCT = 2.5
MIN_SL_PCT = 0.35

# --- Late entry / structure ---
PANIC_DUMP_PCT = 2.8
PANIC_DUMP_BARS = 8
LATE_ENTRY_RSI_OVERSOLD = 28
LATE_ENTRY_RSI_OVERBOUGHT = 72
RETEST_EMA_TOLERANCE = 0.004

# --- Balanced Pro Mode ---
BALANCED_PRO_MODE = os.getenv("BALANCED_PRO_MODE", "true").lower() == "true"
CONFIDENCE_WAIT_MAX = float(os.getenv("CONFIDENCE_WAIT_MAX", "59.9"))
EARLY_SIGNAL_MIN_SCORE = float(os.getenv("EARLY_SIGNAL_MIN_SCORE", "62"))
TRAP_BLOCK_SCORE = float(os.getenv("TRAP_BLOCK_SCORE", "52"))
LIVE_MOMENTUM_ATR_RATIO = float(os.getenv("LIVE_MOMENTUM_ATR_RATIO", "0.28"))
LIVE_MOMENTUM_SCORE_BOOST = float(os.getenv("LIVE_MOMENTUM_SCORE_BOOST", "6"))
LIVE_CANDLE_ANALYSIS = os.getenv("LIVE_CANDLE_ANALYSIS", "true").lower() == "true"
MTF_BULL_BOOST = float(os.getenv("MTF_BULL_BOOST", "6"))
MTF_BEAR_BOOST = float(os.getenv("MTF_BEAR_BOOST", "6"))
MTF_CONFLICT_PENALTY = float(os.getenv("MTF_CONFLICT_PENALTY", "10"))
MTF_CONFLICT_PENALTY_TRENDING = float(os.getenv("MTF_CONFLICT_PENALTY_TRENDING", "6"))
CHOPPY_WAIT_BIAS = float(os.getenv("CHOPPY_WAIT_BIAS", "10"))
TRENDING_ENTRY_BOOST = float(os.getenv("TRENDING_ENTRY_BOOST", "5"))
TRENDING_ALIGNED_BOOST = float(os.getenv("TRENDING_ALIGNED_BOOST", "3"))
CHOPPY_MIN_TRADE_SCORE = float(os.getenv("CHOPPY_MIN_TRADE_SCORE", "74"))
CHOPPY_MIN_EARLY_CONFIRMS = int(os.getenv("CHOPPY_MIN_EARLY_CONFIRMS", "5"))
CHOPPY_ALLOW_EARLY_AT = float(os.getenv("CHOPPY_ALLOW_EARLY_AT", "70"))
STRONG_MIN_MTF_ALIGN = int(os.getenv("STRONG_MIN_MTF_ALIGN", "3"))
STRONG_MAX_FAKE_TRAP = float(os.getenv("STRONG_MAX_FAKE_TRAP", "45"))
API_RETRY_COUNT = int(os.getenv("API_RETRY_COUNT", "3"))
API_RETRY_DELAY_SEC = float(os.getenv("API_RETRY_DELAY_SEC", "1.5"))

# --- Signal thresholds (multi-confluence; quality > quantity) ---
CONFIDENCE_TRADE = 70          # BUY / SELL minimum
CONFIDENCE_WATCHLIST = 60      # WATCHLIST BUY / WATCHLIST SELL
CONFIDENCE_STRONG = 85         # STRONG BUY / STRONG SELL
MIN_CONFLUENCE_PILLARS = 3     # of 6 — relaxed for BTC 15m
MIN_EARLY_CONFIRMATIONS = int(os.getenv("MIN_EARLY_CONFIRMATIONS", "4"))
STRUCTURE_CONFIDENCE_BOOST = float(os.getenv("STRUCTURE_CONFIDENCE_BOOST", "10"))
MIN_EDGE_MARGIN = 3            # min PA score edge vs opposite side
VOLUME_MIN_EXECUTION = 1.05    # acceptable volume for fast BTC moves (not full spike)
MAX_FAKE_TRAP_PCT = 55         # block trade above this fake-trap probability
MAX_NEWS_CONFLICT_FOR_TRADE = True  # block if news conflicts unless strong technicals
TECHNICAL_WEIGHT = 0.75
NEWS_WEIGHT = 0.25
NEWS_CONFLICT_PENALTY = 12     # only applied when technicals are NOT strong

# --- Scoring weights (sum 100) ---
WEIGHT_EMA = 14
WEIGHT_RSI = 12
WEIGHT_VOLUME = 10
WEIGHT_TREND = 10
WEIGHT_STRUCTURE = 14
WEIGHT_CANDLE = 18
WEIGHT_NO_FAKE = 12
WEIGHT_NEWS = 10

# --- News ---
NEWS_CACHE_SECONDS = int(os.getenv("NEWS_CACHE_SECONDS", "600"))
CRYPTOCOMPARE_NEWS_URL = "https://min-api.cryptocompare.com/data/v2/news/"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"
CRYPTOPANIC_URL = "https://cryptopanic.com/api/v1/posts/"
CRYPTOPANIC_TOKEN = _env_first("CRYPTOPANIC_TOKEN")

# --- Backtest / paper ---
PAPER_TRADING = os.getenv("PAPER_TRADING", "true").lower() == "true"
SIGNAL_HISTORY_FILE = os.getenv("SIGNAL_HISTORY_FILE", "data/signal_history.json")
SIGNAL_HISTORY_MAX = int(os.getenv("SIGNAL_HISTORY_MAX", "500"))
SIGNAL_HISTORY_DISPLAY = int(os.getenv("SIGNAL_HISTORY_DISPLAY", "50"))
EVALUATION_BARS = 8

# --- Binance (read-only market data) ---
BINANCE_API_KEY = _env_first("BINANCE_API_KEY")
BINANCE_SECRET_KEY = _env_first("BINANCE_SECRET_KEY", "BINANCE_API_SECRET")
BINANCE_BASE_URL = os.getenv("BINANCE_BASE_URL", "https://api.binance.com")

# --- Fallback market data ---
OKX_BASE_URL = os.getenv("OKX_BASE_URL", "https://www.okx.com")
OKX_INST_ID = "BTC-USDT"
COINBASE_BASE_URL = os.getenv("COINBASE_BASE_URL", "https://api.exchange.coinbase.com")

# --- Telegram (BOT_TOKEN / CHAT_ID — primary names) ---
TELEGRAM_ALERTS = os.getenv("TELEGRAM_ALERTS", "true").lower() == "true"
BOT_TOKEN = _env_first("BOT_TOKEN", "TELEGRAM_BOT_TOKEN")
CHAT_ID = _env_first("CHAT_ID", "TELEGRAM_CHAT_ID")
# Back-compat aliases used elsewhere in code
TELEGRAM_BOT_TOKEN = BOT_TOKEN
TELEGRAM_CHAT_ID = CHAT_ID

# --- Signal lifecycle (minute-by-minute re-analysis) ---
SIGNAL_MAX_ACTIVE_HOURS = float(os.getenv("SIGNAL_MAX_ACTIVE_HOURS", "8"))
LIVE_CONFIDENCE_INVALIDATE = float(os.getenv("LIVE_CONFIDENCE_INVALIDATE", "40"))
LIVE_CONFIDENCE_WEAKENING = float(os.getenv("LIVE_CONFIDENCE_WEAKENING", "58"))
CONFIDENCE_DROP_INVALIDATE = float(os.getenv("CONFIDENCE_DROP_INVALIDATE", "28"))
CONFIDENCE_DROP_WEAKENING = float(os.getenv("CONFIDENCE_DROP_WEAKENING", "10"))
REPLACE_CONFIDENCE_DELTA = float(os.getenv("REPLACE_CONFIDENCE_DELTA", "6"))

# --- Signal conviction (institutional hold / anti-chop invalidation) ---
CONVICTION_ENABLED = os.getenv("CONVICTION_ENABLED", "true").lower() == "true"
CONVICTION_GRACE_MINUTES = float(os.getenv("CONVICTION_GRACE_MINUTES", "12"))
CONVICTION_STRONG_GRACE_MINUTES = float(os.getenv("CONVICTION_STRONG_GRACE_MINUTES", "18"))
CONVICTION_REVERSAL_MIN = int(os.getenv("CONVICTION_REVERSAL_MIN", "2"))
CONVICTION_FIRST_CANDLE_MAX_DECAY = float(os.getenv("CONVICTION_FIRST_CANDLE_MAX_DECAY", "8"))
CONVICTION_STRONG_LIVE_FLOOR = float(os.getenv("CONVICTION_STRONG_LIVE_FLOOR", "52"))

# --- Dynamic exit / profit booking ---
EXIT_MIN_PROFIT_POINTS = float(os.getenv("EXIT_MIN_PROFIT_POINTS", "150"))
EXIT_REVERSAL_THRESHOLD_PCT = float(os.getenv("EXIT_REVERSAL_THRESHOLD_PCT", "75"))
EXIT_MIN_CONFIRMATIONS = int(os.getenv("EXIT_MIN_CONFIRMATIONS", "3"))

# --- Professional quality gate ---
QUALITY_MIN_EDGE_FACTORS = int(os.getenv("QUALITY_MIN_EDGE_FACTORS", "3"))
QUALITY_MIN_SCORE = float(os.getenv("QUALITY_MIN_SCORE", "58"))
MAX_TRADE_POINTS = float(os.getenv("MAX_TRADE_POINTS", "8000"))
ALWAYS_ON_INTERVAL_SEC = int(os.getenv("ALWAYS_ON_INTERVAL_SEC", "45"))
WATCHLIST_STATE_FILE = os.getenv("WATCHLIST_STATE_FILE", "data/watchlist_state.json")

# --- Pullback / signal stability ---
PULLBACK_MIN_CONFIRMATIONS = int(os.getenv("PULLBACK_MIN_CONFIRMATIONS", "2"))

# --- Trend filter (entry quality in trending markets) ---
TREND_FILTER_ENABLED = os.getenv("TREND_FILTER_ENABLED", "true").lower() == "true"
TREND_MIN_VOLUME = float(os.getenv("TREND_MIN_VOLUME", "1.05"))
TREND_BLOCK_VOLUME = float(os.getenv("TREND_BLOCK_VOLUME", "1.0"))
TREND_MIN_CONFIRMATIONS = int(os.getenv("TREND_MIN_CONFIRMATIONS", "3"))
TREND_DELTA_MIN = float(os.getenv("TREND_DELTA_MIN", "5.0"))
TREND_RECLAIM_BUFFER = float(os.getenv("TREND_RECLAIM_BUFFER", "0.998"))
TREND_CONF_CAP_STRONG = float(os.getenv("TREND_CONF_CAP_STRONG", "84"))
TREND_CONF_CAP_MEDIUM = float(os.getenv("TREND_CONF_CAP_MEDIUM", "76"))
TREND_CONF_CAP_WEAK = float(os.getenv("TREND_CONF_CAP_WEAK", "68"))
TREND_CONF_CAP_FAIL = float(os.getenv("TREND_CONF_CAP_FAIL", "58"))

# --- Pullback precision (retest timing + zone quality) ---
PULLBACK_PRECISION_ENABLED = os.getenv("PULLBACK_PRECISION_ENABLED", "true").lower() == "true"
PULLBACK_ZONE_HIGH_MIN = int(os.getenv("PULLBACK_ZONE_HIGH_MIN", "3"))
PULLBACK_ZONE_MEDIUM_MIN = int(os.getenv("PULLBACK_ZONE_MEDIUM_MIN", "2"))
PULLBACK_VOL_RECOVERY = float(os.getenv("PULLBACK_VOL_RECOVERY", "1.05"))
PULLBACK_RECLAIM_BUFFER = float(os.getenv("PULLBACK_RECLAIM_BUFFER", "1.001"))
PULLBACK_DELTA_MIN = float(os.getenv("PULLBACK_DELTA_MIN", "5.0"))
PULLBACK_STRONG_TREND_STRENGTH = float(os.getenv("PULLBACK_STRONG_TREND_STRENGTH", "0.12"))
PULLBACK_STRONG_TREND_HIGH = int(os.getenv("PULLBACK_STRONG_TREND_HIGH", "3"))
PULLBACK_STRONG_TREND_MED = int(os.getenv("PULLBACK_STRONG_TREND_MED", "2"))
PULLBACK_WEAK_TREND_HIGH = int(os.getenv("PULLBACK_WEAK_TREND_HIGH", "5"))
PULLBACK_WEAK_TREND_MED = int(os.getenv("PULLBACK_WEAK_TREND_MED", "4"))
PULLBACK_CONF_CAP_HIGH = float(os.getenv("PULLBACK_CONF_CAP_HIGH", "84"))
PULLBACK_CONF_CAP_MED = float(os.getenv("PULLBACK_CONF_CAP_MED", "72"))
PULLBACK_CONF_CAP_LOW = float(os.getenv("PULLBACK_CONF_CAP_LOW", "62"))

# --- Bear pullback precision + TP2 reach (controlled phase) ---
BEAR_PULLBACK_STRICT_ENABLED = os.getenv("BEAR_PULLBACK_STRICT_ENABLED", "true").lower() == "true"
BEAR_SQUEEZE_RSI_MAX = float(os.getenv("BEAR_SQUEEZE_RSI_MAX", "42"))
BEAR_PULLBACK_HIGH_MIN = int(os.getenv("BEAR_PULLBACK_HIGH_MIN", "4"))
BEAR_PULLBACK_MED_MIN = int(os.getenv("BEAR_PULLBACK_MED_MIN", "3"))
TP2_REACH_TUNE_ENABLED = os.getenv("TP2_REACH_TUNE_ENABLED", "true").lower() == "true"
TP2_LOW_VOL_MAX = float(os.getenv("TP2_LOW_VOL_MAX", "1.78"))
TP2_WEAK_TREND_FACTOR = float(os.getenv("TP2_WEAK_TREND_FACTOR", 0.88))
TP2_STRONG_TREND_STRENGTH = float(os.getenv("TP2_STRONG_TREND_STRENGTH", "0.12"))
TP2_STRONG_TREND_FACTOR = float(os.getenv("TP2_STRONG_TREND_FACTOR", 1.06))
TP2_PROTECT_BULL_CONT_MIN = float(os.getenv("TP2_PROTECT_BULL_CONT_MIN", 2.75))

# --- Engine cache TTLs (production performance) ---
CACHE_LIVE_PRICE_SEC = int(os.getenv("CACHE_LIVE_PRICE_SEC", "12"))
CACHE_KLINES_SEC = int(os.getenv("CACHE_KLINES_SEC", "25"))
CACHE_DERIVATIVES_SEC = int(os.getenv("CACHE_DERIVATIVES_SEC", "180"))
CACHE_MTF_SEC = int(os.getenv("CACHE_MTF_SEC", "300"))
CACHE_MEMORY_SEC = int(os.getenv("CACHE_MEMORY_SEC", "900"))
TELEGRAM_STARTUP_TESTS = os.getenv("TELEGRAM_STARTUP_TESTS", "false").lower() == "true"
BTC_BOT_AUTO_START = os.getenv("BTC_BOT_AUTO_START", "true").lower() == "true"

# --- S/R institutional entry gate ---
SR_ENTRY_ENABLED = os.getenv("SR_ENTRY_ENABLED", "true").lower() == "true"
SR_ZONE_TOLERANCE_PCT = float(os.getenv("SR_ZONE_TOLERANCE_PCT", "0.35"))
SR_REJECTION_MIN_CONFIRMATIONS = int(os.getenv("SR_REJECTION_MIN_CONFIRMATIONS", "2"))
SR_MID_RANGE_LOW_PCT = float(os.getenv("SR_MID_RANGE_LOW_PCT", "0.32"))
SR_MID_RANGE_HIGH_PCT = float(os.getenv("SR_MID_RANGE_HIGH_PCT", "0.68"))
SR_SL_BUFFER_POINTS_MIN = float(os.getenv("SR_SL_BUFFER_POINTS_MIN", "100"))
SR_SL_BUFFER_POINTS_MAX = float(os.getenv("SR_SL_BUFFER_POINTS_MAX", "200"))
SR_SL_BUFFER_ATR_MULT = float(os.getenv("SR_SL_BUFFER_ATR_MULT", "0.45"))
SR_LOCATION_BLOCK_DISTANCE_PCT = float(os.getenv("SR_LOCATION_BLOCK_DISTANCE_PCT", "0.40"))
REVERSAL_RISK_STRONG_BLOCK = float(os.getenv("REVERSAL_RISK_STRONG_BLOCK", "65"))
REVERSAL_MIN_CONFIRMS = int(os.getenv("REVERSAL_MIN_CONFIRMS", "3"))
SAME_SIDE_REENTRY_COOLDOWN_MIN = int(os.getenv("SAME_SIDE_REENTRY_COOLDOWN_MIN", "60"))
SAME_SIDE_REENTRY_CONF_DELTA = float(os.getenv("SAME_SIDE_REENTRY_CONF_DELTA", "12"))
SAME_SIDE_REENTRY_MIN_PULLBACK_POINTS = float(os.getenv("SAME_SIDE_REENTRY_MIN_PULLBACK_POINTS", "350"))
SAME_SIDE_SETUP_LEVEL_SHIFT_POINTS = float(os.getenv("SAME_SIDE_SETUP_LEVEL_SHIFT_POINTS", "250"))
PROFIT_PROTECTION_POINTS = float(os.getenv("PROFIT_PROTECTION_POINTS", "250"))
PARTIAL_WIN_POINTS = float(os.getenv("PARTIAL_WIN_POINTS", "180"))
RSI_SELL_BLOCK_MIN = float(os.getenv("RSI_SELL_BLOCK_MIN", "75"))
RSI_BUY_BLOCK_MAX = float(os.getenv("RSI_BUY_BLOCK_MAX", "25"))

# --- Safe continuous learning (proposals only) ---
LEARNING_MIN_TRADES = int(os.getenv("LEARNING_MIN_TRADES", "50"))
LEARNING_MIN_DAYS = int(os.getenv("LEARNING_MIN_DAYS", "7"))
LEARNING_MAX_ADJUST_PCT = float(os.getenv("LEARNING_MAX_ADJUST_PCT", "5.0"))

# --- Runtime ---
SCAN_INTERVAL_SECONDS = int(os.getenv("SCAN_INTERVAL_SECONDS", "30"))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8080"))


def get_env_debug_status() -> dict:
    """Safe env load status for logs and API (no secrets)."""
    return {
        "env_file": str(_ENV_FILE),
        "env_file_exists": _ENV_FILE.is_file(),
        "BOT_TOKEN_loaded": bool(BOT_TOKEN),
        "CHAT_ID_loaded": bool(CHAT_ID),
        "BINANCE_API_KEY_loaded": bool(BINANCE_API_KEY),
        "BINANCE_SECRET_KEY_loaded": bool(BINANCE_SECRET_KEY),
        "telegram_alerts_enabled": TELEGRAM_ALERTS,
        "telegram_fully_configured": bool(
            TELEGRAM_ALERTS and BOT_TOKEN and CHAT_ID
        ),
    }


def log_env_status() -> None:
    status = get_env_debug_status()
    logger.info(
        "ENV loaded from %s (exists=%s) | BOT_TOKEN_loaded=%s | CHAT_ID_loaded=%s | "
        "BINANCE_API_KEY_loaded=%s | BINANCE_SECRET_KEY_loaded=%s",
        status["env_file"],
        status["env_file_exists"],
        status["BOT_TOKEN_loaded"],
        status["CHAT_ID_loaded"],
        status["BINANCE_API_KEY_loaded"],
        status["BINANCE_SECRET_KEY_loaded"],
    )
    if not status["env_file_exists"]:
        logger.warning("Missing .env file at %s — copy from .env.example", _ENV_FILE)
    if TELEGRAM_ALERTS and not status["telegram_fully_configured"]:
        logger.warning(
            "Telegram alerts enabled but BOT_TOKEN or CHAT_ID not set in .env"
        )


log_env_status()
