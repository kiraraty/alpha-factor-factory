from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DSLOp:
    name: str
    arity: int
    fn: Callable[..., pd.Series]
    desc: str


def _safe_div(x: pd.Series, y: pd.Series) -> pd.Series:
    denom = y.replace(0.0, np.nan)
    return x / denom


def _safe_log1p_signed(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def _delay(x: pd.Series, n: int) -> pd.Series:
    return x.shift(n)


def _decay3(x: pd.Series) -> pd.Series:
    return x + 0.8 * _delay(x, 1) + 0.6 * _delay(x, 2)


def _sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(window=n, min_periods=n).mean()


def _zscore(x: pd.Series, n: int) -> pd.Series:
    m = x.rolling(window=n, min_periods=n).mean()
    s = x.rolling(window=n, min_periods=n).std()
    return (x - m) / s.replace(0.0, np.nan)


def _gate(cond: pd.Series, x: pd.Series, y: pd.Series) -> pd.Series:
    return pd.Series(np.where(cond > 0.0, x, y), index=x.index)


OPS: dict[str, DSLOp] = {
    "ADD": DSLOp("ADD", 2, lambda x, y: x + y, "x+y"),
    "SUB": DSLOp("SUB", 2, lambda x, y: x - y, "x-y"),
    "MUL": DSLOp("MUL", 2, lambda x, y: x * y, "x*y"),
    "DIV": DSLOp("DIV", 2, _safe_div, "safe x/y"),
    "MIN": DSLOp("MIN", 2, lambda x, y: pd.concat([x, y], axis=1).min(axis=1), "min(x,y)"),
    "MAX": DSLOp("MAX", 2, lambda x, y: pd.concat([x, y], axis=1).max(axis=1), "max(x,y)"),
    "NEG": DSLOp("NEG", 1, lambda x: -x, "-x"),
    "ABS": DSLOp("ABS", 1, lambda x: x.abs(), "|x|"),
    "SIGN": DSLOp("SIGN", 1, lambda x: np.sign(x), "sign(x)"),
    "LOG1P": DSLOp("LOG1P", 1, _safe_log1p_signed, "sign(x)*log1p(|x|)"),
    "TANH": DSLOp("TANH", 1, lambda x: np.tanh(x), "tanh(x)"),
    "DELAY1": DSLOp("DELAY1", 1, lambda x: _delay(x, 1), "delay 1 bar"),
    "DELAY3": DSLOp("DELAY3", 1, lambda x: _delay(x, 3), "delay 3 bars"),
    "DECAY3": DSLOp("DECAY3", 1, _decay3, "x+0.8*lag1+0.6*lag2"),
    "SMA5": DSLOp("SMA5", 1, lambda x: _sma(x, 5), "rolling mean 5"),
    "SMA10": DSLOp("SMA10", 1, lambda x: _sma(x, 10), "rolling mean 10"),
    "ZSCORE24": DSLOp("ZSCORE24", 1, lambda x: _zscore(x, 24), "rolling zscore 24"),
    "ZSCORE60": DSLOp("ZSCORE60", 1, lambda x: _zscore(x, 60), "rolling zscore 60"),
    "GATE": DSLOp("GATE", 3, _gate, "cond>0 ? x : y"),
}


def allowed_ops() -> list[str]:
    return sorted(OPS.keys())
