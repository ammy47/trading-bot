"""
Market data: Binance (primary) → OKX → Coinbase fallback.
Retries + connection health for failsafe recovery.
"""

from __future__ import annotations

import logging

import pandas as pd

import config
from connection_health import record_failure, record_success, with_retries

logger = logging.getLogger(__name__)

LAST_DATA_PROVIDER = "none"
LAST_LIVE_PRICE: float = 0.0
LAST_CLOSED_CANDLE: str = ""


def get_last_provider() -> str:
    return LAST_DATA_PROVIDER


def get_last_live_price() -> float:
    return LAST_LIVE_PRICE


def _fetch_live_price_inner() -> float:
    from binance_data import fetch_live_price as binance_price

    return binance_price()


def fetch_live_price() -> float:
    global LAST_LIVE_PRICE, LAST_DATA_PROVIDER
    try:
        LAST_LIVE_PRICE = with_retries(_fetch_live_price_inner, "live_price")
        if LAST_DATA_PROVIDER == "none":
            LAST_DATA_PROVIDER = "binance"
        record_success(LAST_DATA_PROVIDER)
        return LAST_LIVE_PRICE
    except Exception as exc:
        logger.warning("Binance live price failed: %s", exc)

    df = fetch_klines()
    LAST_LIVE_PRICE = float(df["close"].iloc[-1])
    return LAST_LIVE_PRICE


def _try_binance_klines() -> pd.DataFrame:
    from binance_data import fetch_klines_binance

    return fetch_klines_binance()


def fetch_klines() -> pd.DataFrame:
    global LAST_DATA_PROVIDER, LAST_CLOSED_CANDLE
    errors: list[str] = []

    try:
        df = with_retries(_try_binance_klines, "klines_binance")
        LAST_DATA_PROVIDER = "binance"
        closed_ts = ""
        if len(df) >= 2:
            closed_ts = str(df.index[-2])
        elif len(df) >= 1:
            closed_ts = str(df.index[-1])
        LAST_CLOSED_CANDLE = closed_ts
        record_success("binance", closed_ts)
        return df
    except Exception as exc:
        errors.append(f"binance: {exc}")
        logger.warning("Binance klines failed: %s", exc)

    from market_data_fallback import fetch_okx, fetch_coinbase

    for name, fn in [("okx", fetch_okx), ("coinbase", fetch_coinbase)]:
        try:
            df = fn()
            LAST_DATA_PROVIDER = name
            closed_ts = str(df.index[-2]) if len(df) >= 2 else str(df.index[-1])
            LAST_CLOSED_CANDLE = closed_ts
            record_success(name, closed_ts)
            return df
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    record_failure("; ".join(errors))
    raise RuntimeError("All providers failed — " + "; ".join(errors))
