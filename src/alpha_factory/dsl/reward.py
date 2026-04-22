from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RewardConfig:
    w_return: float = 0.35
    w_sharpe: float = 0.25
    w_drawdown: float = 0.20
    w_turnover: float = 0.10
    w_complexity: float = 0.10
    max_nodes: int = 64


def reward_from_backtest_row(
    row: dict,
    node_count: int,
    cfg: RewardConfig | None = None,
) -> float:
    c = cfg or RewardConfig()
    total_return = float(np.nan_to_num(row.get("total_return", 0.0), nan=0.0))
    sharpe = float(np.nan_to_num(row.get("sharpe", -5.0), nan=-5.0))
    mdd = float(np.nan_to_num(row.get("max_drawdown", -1.0), nan=-1.0))
    turnover = float(np.nan_to_num(row.get("turnover", 1.0), nan=1.0))
    complexity_penalty = min(max(node_count, 1), c.max_nodes) / float(c.max_nodes)

    reward = (
        c.w_return * total_return
        + c.w_sharpe * sharpe
        - c.w_drawdown * abs(mdd)
        - c.w_turnover * turnover
        - c.w_complexity * complexity_penalty
    )
    return float(reward)
