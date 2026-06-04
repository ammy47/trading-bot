"""Technical indicators: EMA 20/50/200, RSI, ATR, volume, swings, HH/HL structure."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def add_ema(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=config.EMA_FAST, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=config.EMA_SLOW, adjust=False).mean()
    df["ema_200"] = df["close"].ewm(span=config.EMA_TREND, adjust=False).mean()
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    df = df.copy()
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_bull"] = df["macd_hist"] > 0
    df["macd_bear"] = df["macd_hist"] < 0
    return df


def add_momentum_score(df: pd.DataFrame) -> pd.DataFrame:
    """0–100 momentum composite from RSI, MACD hist, trend strength, volume."""
    df = df.copy()
    rsi = df["rsi"].fillna(50)
    rsi_score = (rsi - 50).abs() * 1.2  # distance from neutral
    macd_part = (df["macd_hist"].fillna(0) / df["close"] * 10000).clip(-30, 30).abs() * 2
    trend_part = df["trend_strength"].fillna(0) * 8
    vol_part = (df["volume_ratio"].fillna(1) - 1).clip(0, 2) * 15
    df["momentum_score"] = (rsi_score + macd_part + trend_part + vol_part).clip(0, 100)
    return df


def add_rsi(df: pd.DataFrame, period: int = config.RSI_PERIOD) -> pd.DataFrame:
    df = df.copy()
    delta = df["close"].diff()
    gains = delta.clip(lower=0)
    losses = (-delta).clip(lower=0)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = (100 - (100 / (1 + rs))).fillna(50)
    return df


def add_atr(df: pd.DataFrame, period: int = config.ATR_PERIOD) -> pd.DataFrame:
    df = df.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(span=period, adjust=False).mean()
    df["atr_pct"] = (df["atr"] / df["close"]) * 100
    return df


def add_volume_ratio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    avg_vol = df["volume"].rolling(config.VOLUME_LOOKBACK).mean()
    df["volume_ratio"] = df["volume"] / avg_vol.replace(0, np.nan)
    return df


def add_swing_levels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["swing_high"] = df["high"].shift(1).rolling(config.SWING_LOOKBACK).max()
    df["swing_low"] = df["low"].shift(1).rolling(config.SWING_LOOKBACK).min()
    df["resistance"] = df["swing_high"]
    df["support"] = df["swing_low"]
    return df


def add_trend_strength(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["trend_strength"] = (
        (df["ema_fast"] - df["ema_slow"]).abs() / df["close"] * 100
    ).fillna(0)
    df["trend_bull"] = df["ema_fast"] > df["ema_slow"]
    df["trend_bear"] = df["ema_fast"] < df["ema_slow"]
    df["ema_stack_bull"] = (
        (df["ema_fast"] > df["ema_slow"]) & (df["ema_slow"] > df["ema_200"])
    )
    df["ema_stack_bear"] = (
        (df["ema_fast"] < df["ema_slow"]) & (df["ema_slow"] < df["ema_200"])
    )
    df["price_above_ema200"] = df["close"] > df["ema_200"]
    df["price_below_ema200"] = df["close"] < df["ema_200"]
    return df


def add_swing_structure(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Detect HH/HL/LH/LL from pivot swings."""
    df = df.copy()
    highs = df["high"]
    lows = df["low"]
    pivot_high = (
        (highs > highs.shift(1))
        & (highs > highs.shift(-1))
        & (highs.shift(1) > highs.shift(2))
    )
    pivot_low = (
        (lows < lows.shift(1))
        & (lows < lows.shift(-1))
        & (lows.shift(1) < lows.shift(2))
    )

    ph = highs.where(pivot_high)
    pl = lows.where(pivot_low)
    prev_ph = ph.ffill().shift(1)
    prev_pl = pl.ffill().shift(1)

    df["hh"] = ph > prev_ph
    df["hl"] = pl > prev_pl
    df["lh"] = ph < prev_ph
    df["ll"] = pl < prev_pl

    recent = lookback * 3
    # Full HH+HL / LH+LL = strong; single pivot + trend = early (not a signal blocker)
    df["structure_bullish"] = (
        ((df["hh"].rolling(recent).sum() >= 1) & (df["hl"].rolling(recent).sum() >= 1))
        | (
            ((df["hh"].rolling(recent).sum() >= 1) | (df["hl"].rolling(recent).sum() >= 1))
            & df["trend_bull"].rolling(8, min_periods=1).sum().ge(4)
        )
    )
    df["structure_bearish"] = (
        ((df["lh"].rolling(recent).sum() >= 1) & (df["ll"].rolling(recent).sum() >= 1))
        | (
            ((df["lh"].rolling(recent).sum() >= 1) | (df["ll"].rolling(recent).sum() >= 1))
            & df["trend_bear"].rolling(8, min_periods=1).sum().ge(4)
        )
    )
    df["structure_bias"] = np.where(
        df["structure_bullish"],
        "bullish",
        np.where(df["structure_bearish"], "bearish", "neutral"),
    )
    return df


def add_price_structure(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = config.PANIC_DUMP_BARS
    df["pct_change_n"] = (df["close"] / df["close"].shift(n) - 1) * 100
    df["ema_dist_pct"] = ((df["close"] - df["ema_fast"]) / df["close"] * 100).fillna(0)
    df["near_ema_retest"] = df["ema_dist_pct"].abs() <= config.RETEST_EMA_TOLERANCE * 100
    return df


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    from candle_patterns import enrich_candles
    from market_structure import enrich_market_structure

    df = add_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_atr(df)
    df = add_volume_ratio(df)
    df = add_swing_levels(df)
    df = add_trend_strength(df)
    df = add_momentum_score(df)
    df = add_swing_structure(df)
    df = add_price_structure(df)
    df = enrich_candles(df)
    df = enrich_market_structure(df)
    return df
