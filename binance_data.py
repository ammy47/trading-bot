"""
Binance read-only market data (official REST API).

Uses API key header for rate limits — no trading endpoints.
"""

from __future__ import annotations

import logging

import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

if config.BINANCE_API_KEY:
    logger.info("Binance API key loaded — using authenticated read-only requests")
else:
    logger.info("Binance API key not set — using public REST endpoints")

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "BTCProSignalBot/3.0"})


def _headers() -> dict:
    h = {}
    if config.BINANCE_API_KEY:
        h["X-MBX-APIKEY"] = config.BINANCE_API_KEY
    return h


def fetch_live_price() -> float:
    """Latest BTCUSDT ticker price."""
    url = f"{config.BINANCE_BASE_URL}/api/v3/ticker/price"
    r = _SESSION.get(url, params={"symbol": config.SYMBOL}, headers=_headers(), timeout=20)
    r.raise_for_status()
    return float(r.json()["price"])


def fetch_klines_binance(interval: str | None = None, limit: int | None = None) -> pd.DataFrame:
    """BTCUSDT klines from Binance (includes current forming candle as last row)."""
    url = f"{config.BINANCE_BASE_URL}/api/v3/klines"
    r = _SESSION.get(
        url,
        params={
            "symbol": config.SYMBOL,
            "interval": interval or config.INTERVAL,
            "limit": limit or config.CANDLE_LIMIT,
        },
        headers=_headers(),
        timeout=30,
    )
    r.raise_for_status()
    raw = r.json()

    rows = [
        [int(c[0]), c[1], c[2], c[3], c[4], c[5]]
        for c in raw
    ]
    df = pd.DataFrame(
        rows,
        columns=["open_time", "open", "high", "low", "close", "volume"],
    )
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)
    return df.sort_index()


def fetch_derivatives_intel() -> dict:
    """Funding rate + open interest change (Binance futures, public)."""
    out: dict = {"available": False}
    try:
        fund_url = "https://fapi.binance.com/fapi/v1/premiumIndex"
        r = _SESSION.get(fund_url, params={"symbol": config.SYMBOL}, timeout=15)
        r.raise_for_status()
        data = r.json()
        rate = float(data.get("lastFundingRate", 0) or 0) * 100
        out["funding_rate_pct"] = round(rate, 4)
        out["available"] = True
    except Exception as exc:
        logger.debug("Funding fetch: %s", exc)

    try:
        oi_url = "https://fapi.binance.com/futures/data/openInterestHist"
        r = _SESSION.get(
            oi_url,
            params={"symbol": config.SYMBOL, "period": "15m", "limit": 4},
            timeout=15,
        )
        r.raise_for_status()
        rows = r.json()
        if len(rows) >= 2:
            oi0 = float(rows[-2].get("sumOpenInterest", 0) or 0)
            oi1 = float(rows[-1].get("sumOpenInterest", 0) or 0)
            if oi0 > 0:
                out["oi_change_pct"] = round((oi1 - oi0) / oi0 * 100, 2)
    except Exception as exc:
        logger.debug("OI fetch: %s", exc)

    return out


def fetch_klines_with_delta(interval: str | None = None, limit: int | None = None) -> pd.DataFrame:
    """Klines with taker-buy volume for delta imbalance."""
    url = f"{config.BINANCE_BASE_URL}/api/v3/klines"
    r = _SESSION.get(
        url,
        params={
            "symbol": config.SYMBOL,
            "interval": interval or config.INTERVAL,
            "limit": limit or config.CANDLE_LIMIT,
        },
        headers=_headers(),
        timeout=30,
    )
    r.raise_for_status()
    raw = r.json()
    rows = [
        [int(c[0]), c[1], c[2], c[3], c[4], c[5], c[9]]
        for c in raw
    ]
    df = pd.DataFrame(
        rows,
        columns=["open_time", "open", "high", "low", "close", "volume", "taker_buy_volume"],
    )
    for col in ("open", "high", "low", "close", "volume", "taker_buy_volume"):
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)
    vol = df["volume"].replace(0, float("nan"))
    buy_ratio = (df["taker_buy_volume"] / vol).fillna(0.5)
    df["delta_imbalance"] = (buy_ratio - 0.5) * 2
    df["delta_imbalance_pct"] = df["delta_imbalance"] * 100
    return df.sort_index()
