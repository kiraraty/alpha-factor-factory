from __future__ import annotations

import numpy as np
import pandas as pd


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = up.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr_like(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    return (series - mean) / std.replace(0.0, np.nan)


def add_base_factors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["ret_1"] = out["close"].pct_change(1)
    out["ret_3"] = out["close"].pct_change(3)
    out["ret_12"] = out["close"].pct_change(12)
    out["ret_24"] = out["close"].pct_change(24)
    out["ret_48"] = out["close"].pct_change(48)

    out["ema_12"] = _ema(out["close"], 12)
    out["ema_26"] = _ema(out["close"], 26)
    out["ema_50"] = _ema(out["close"], 50)
    out["ema_100"] = _ema(out["close"], 100)
    out["ema_spread"] = out["ema_12"] / out["ema_26"] - 1.0
    out["ema_12_slope"] = out["ema_12"].pct_change(6)
    out["ema_26_slope"] = out["ema_26"].pct_change(6)

    out["rsi_14"] = _rsi(out["close"], 14)
    out["rsi_6"] = _rsi(out["close"], 6)
    out["rsi_28"] = _rsi(out["close"], 28)
    out["atr_14"] = _atr_like(out, 14)
    out["atr_norm_14"] = out["atr_14"] / out["close"]
    out["atr_28"] = _atr_like(out, 28)
    out["atr_norm_28"] = out["atr_28"] / out["close"]

    out["hl_range"] = (out["high"] - out["low"]) / out["close"]
    out["oc_change"] = (out["close"] - out["open"]) / out["open"]

    out["vol_z_24"] = (
        (out["volume"] - out["volume"].rolling(24, min_periods=24).mean())
        / out["volume"].rolling(24, min_periods=24).std()
    )
    out["vol_z_48"] = _rolling_zscore(out["volume"], 48)

    ret_1 = out["ret_1"]
    out["ret_vol_24"] = ret_1.rolling(24, min_periods=24).std()
    out["ret_vol_48"] = ret_1.rolling(48, min_periods=48).std()

    out["price_z_60"] = _rolling_zscore(out["close"], 60)
    out["price_z_120"] = _rolling_zscore(out["close"], 120)

    out["close_ema12"] = out["close"] / out["ema_12"] - 1.0
    out["close_ema26"] = out["close"] / out["ema_26"] - 1.0
    out["close_ema50"] = out["close"] / out["ema_50"] - 1.0

    roll_high_24 = out["high"].rolling(24, min_periods=24).max()
    roll_low_24 = out["low"].rolling(24, min_periods=24).min()
    out["breakout_24"] = out["close"] / roll_high_24 - 1.0
    out["breakdown_24"] = out["close"] / roll_low_24 - 1.0
    out["range_pos_24"] = (out["close"] - roll_low_24) / (roll_high_24 - roll_low_24).replace(0.0, np.nan)

    vol_ema_12 = _ema(out["volume"], 12)
    vol_ema_48 = _ema(out["volume"], 48)
    out["vol_trend_12_48"] = vol_ema_12 / vol_ema_48 - 1.0

    return out


def add_target(df: pd.DataFrame, horizon_bars: int) -> pd.DataFrame:
    if horizon_bars <= 0:
        raise ValueError("horizon_bars 必须 > 0")

    out = df.copy()
    out[f"forward_return_{horizon_bars}"] = out["close"].shift(-horizon_bars) / out["close"] - 1.0
    return out


def factor_columns(df: pd.DataFrame) -> list[str]:
    ignored = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }
    return [c for c in df.columns if c not in ignored and not c.startswith("forward_return_")]
