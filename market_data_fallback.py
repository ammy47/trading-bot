"""OKX + Coinbase fallbacks when Binance is unavailable."""

import pandas as pd
import requests

import config

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "BTCProSignalBot/3.0"})


def _frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.set_index("open_time", inplace=True)
    return df.sort_index().tail(config.CANDLE_LIMIT)


def fetch_okx() -> pd.DataFrame:
    url = f"{config.OKX_BASE_URL}/api/v5/market/candles"
    r = _SESSION.get(
        url,
        params={"instId": config.OKX_INST_ID, "bar": "15m", "limit": str(config.CANDLE_LIMIT)},
        timeout=25,
    )
    r.raise_for_status()
    body = r.json()
    if body.get("code") != "0":
        raise RuntimeError(body.get("msg", "OKX error"))
    rows = [[int(c[0]), c[1], c[2], c[3], c[4], c[5]] for c in reversed(body["data"])]
    return _frame(rows)


def fetch_coinbase() -> pd.DataFrame:
    url = f"{config.COINBASE_BASE_URL}/products/BTC-USDT/candles"
    r = _SESSION.get(url, params={"granularity": 900}, timeout=25)
    r.raise_for_status()
    raw = r.json()
    rows = [[int(c[0]) * 1000, c[3], c[2], c[1], c[4], c[5]] for c in raw[-config.CANDLE_LIMIT :]]
    return _frame(rows)
