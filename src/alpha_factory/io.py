from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


REQUIRED_OHLCV_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")
    return pd.read_csv(path)


def load_ohlcv(path: str, timestamp_col: str = "timestamp") -> pd.DataFrame:
    df = _read_csv(Path(path))
    missing = REQUIRED_OHLCV_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"OHLCV 缺少字段: {sorted(missing)}")

    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="raise")
    df = df.sort_values(timestamp_col).drop_duplicates(subset=[timestamp_col], keep="last")
    return df.reset_index(drop=True)


def load_external_signal(path: str | None, timestamp_col: str = "timestamp") -> pd.DataFrame | None:
    if not path:
        return None
    signal_path = Path(path)
    if not signal_path.exists():
        return None

    df = _read_csv(signal_path)
    if timestamp_col not in df.columns:
        raise ValueError(f"外部信号缺少时间列: {timestamp_col}")

    df = df.copy()
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="raise")
    df = df.sort_values(timestamp_col).drop_duplicates(subset=[timestamp_col], keep="last")
    return df.reset_index(drop=True)


def align_features(
    ohlcv: pd.DataFrame,
    signal: pd.DataFrame | None,
    timestamp_col: str = "timestamp",
    allow_exact_matches: bool = False,
) -> pd.DataFrame:
    if signal is None or signal.empty:
        return ohlcv.copy()

    left = ohlcv.copy()
    right = signal.copy()
    left[timestamp_col] = (
        pd.to_datetime(left[timestamp_col], utc=True, errors="raise")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .astype("datetime64[ns]")
    )
    right[timestamp_col] = (
        pd.to_datetime(right[timestamp_col], utc=True, errors="raise")
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .astype("datetime64[ns]")
    )

    feature_cols = [
        c
        for c in right.columns
        if c != timestamp_col and (is_numeric_dtype(right[c]) or is_bool_dtype(right[c]))
    ]
    if not feature_cols:
        return left

    renamed = right[[timestamp_col, *feature_cols]].copy()
    for col in feature_cols:
        if is_bool_dtype(renamed[col]):
            renamed[col] = renamed[col].astype(int)
    renamed = renamed.rename(columns={c: f"ext_{c}" for c in feature_cols})

    merged = pd.merge_asof(
        left.sort_values(timestamp_col),
        renamed.sort_values(timestamp_col),
        on=timestamp_col,
        direction="backward",
        allow_exact_matches=allow_exact_matches,
    )
    return merged.reset_index(drop=True)
