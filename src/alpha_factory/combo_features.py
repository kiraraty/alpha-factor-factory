from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .llm_combo import ComboProposal


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()[:48] or "combo"


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    return (series - mean) / std.replace(0.0, np.nan)


def append_llm_combo_factors(
    df: pd.DataFrame,
    proposals: list[ComboProposal],
    zscore_window: int,
) -> tuple[pd.DataFrame, list[ComboProposal], list[str]]:
    if not proposals:
        return df, [], []

    out = df.copy()
    accepted: list[ComboProposal] = []
    added_cols: list[str] = []

    for i, proposal in enumerate(proposals):
        col = f"llm_combo_{_slug(proposal.name)}_{i}"
        if col in out.columns:
            continue

        valid_legs = [leg for leg in proposal.legs if leg.name in out.columns]
        if len(valid_legs) < 2:
            continue

        # 归一化权重，避免数值尺度失控。
        abs_sum = sum(abs(leg.weight) for leg in valid_legs)
        if abs_sum == 0:
            continue

        combo = pd.Series(0.0, index=out.index)
        for leg in valid_legs:
            z = _rolling_zscore(out[leg.name], window=zscore_window)
            combo = combo + z * (leg.weight / abs_sum)

        if combo.notna().sum() < max(50, zscore_window + 5):
            continue

        out[col] = combo
        accepted.append(proposal)
        added_cols.append(col)

    return out, accepted, added_cols

