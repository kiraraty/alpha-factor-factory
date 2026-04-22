from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class FactorScore:
    factor: str
    samples: int
    rank_ic: float
    ic_stability: float
    net_return: float
    strategy_sharpe: float
    max_drawdown: float
    turnover: float
    total_score: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rank_ic(x: pd.Series, y: pd.Series) -> float:
    # 用 rank 后的 Pearson 近似 Spearman，避免额外依赖 scipy。
    if len(x) < 3 or len(y) < 3:
        return float("nan")
    if x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
        return float("nan")
    return float(x.rank().corr(y.rank(), method="pearson"))


def _rolling_ic_stability(x: pd.Series, y: pd.Series, window: int) -> float:
    if len(x) < window:
        return float("nan")
    ics: list[float] = []
    for i in range(window, len(x) + 1):
        ic = _rank_ic(x.iloc[i - window : i], y.iloc[i - window : i])
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 3:
        return float("nan")
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics, ddof=1))
    if std_ic == 0:
        return float("nan")
    return mean_ic / std_ic


def _max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    dd = equity_curve / running_max - 1.0
    return float(dd.min())


def _simple_factor_strategy_return(
    factor: pd.Series,
    forward_ret: pd.Series,
    fee_bps: float,
    slippage_bps: float,
) -> tuple[pd.Series, float]:
    signal = np.sign(factor).replace(0.0, np.nan).ffill().fillna(0.0)
    gross = signal * forward_ret

    turnover = signal.diff().abs().fillna(signal.abs())
    total_cost = turnover * (fee_bps + slippage_bps) / 10000.0
    net = gross - total_cost
    return net, float(turnover.mean())


def evaluate_factor(
    df: pd.DataFrame,
    factor_col: str,
    target_col: str,
    rolling_ic_window: int,
    fee_bps: float,
    slippage_bps: float,
    bars_per_year: float = 365.0,
) -> FactorScore:
    work = df[[factor_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
    x = work[factor_col]
    y = work[target_col]

    rank_ic = _rank_ic(x, y)
    ic_stability = _rolling_ic_stability(x, y, rolling_ic_window)

    net_ret_series, turnover = _simple_factor_strategy_return(
        x, y, fee_bps=fee_bps, slippage_bps=slippage_bps
    )
    equity = (1.0 + net_ret_series.fillna(0.0)).cumprod()
    net_return = float(equity.iloc[-1] - 1.0) if len(equity) else float("nan")
    ret_std = float(net_ret_series.std(ddof=1))
    sharpe_scale = float(np.sqrt(max(bars_per_year, 1.0)))
    sharpe = float(net_ret_series.mean() / ret_std * sharpe_scale) if ret_std > 0 else float("nan")
    mdd = _max_drawdown(equity) if len(equity) else float("nan")

    # 标准化到可比量纲（统一到 ~[-1, 1]）后再加权，避免 net_return 这类
    # 无界指标主导评分。各系数可解释为"单位影响"。
    rank_ic_n = np.clip(np.nan_to_num(rank_ic) * 10.0, -1.0, 1.0)          # 典型 IC ~[-0.1, 0.1]
    ic_stab_n = np.clip(np.nan_to_num(ic_stability) / 3.0, -1.0, 1.0)      # ICIR 典型 [-3, 3]
    sharpe_n = np.clip(np.nan_to_num(sharpe) / 3.0, -1.0, 1.0)             # Sharpe 典型 [-3, 3]
    net_ret_n = float(np.tanh(np.nan_to_num(net_return)))                  # 无界 → tanh 软压到 [-1, 1]
    mdd_n = np.clip(abs(np.nan_to_num(mdd)), 0.0, 1.0)                     # mdd 本就 [-1, 0]
    turnover_n = np.clip(np.nan_to_num(turnover), 0.0, 1.0)                # turnover 本就 [0, 1]

    total_score = (
        0.35 * rank_ic_n
        + 0.35 * ic_stab_n
        + 0.20 * sharpe_n
        + 0.10 * net_ret_n
        - 0.25 * mdd_n
        - 0.20 * turnover_n
    )

    return FactorScore(
        factor=factor_col,
        samples=int(len(work)),
        rank_ic=float(rank_ic),
        ic_stability=float(ic_stability),
        net_return=float(net_return),
        strategy_sharpe=float(sharpe),
        max_drawdown=float(mdd),
        turnover=float(turnover),
        total_score=float(total_score),
    )


def evaluate_all_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    target_col: str,
    rolling_ic_window: int,
    fee_bps: float,
    slippage_bps: float,
    bars_per_year: float = 365.0,
) -> pd.DataFrame:
    rows = []
    for col in factor_cols:
        score = evaluate_factor(
            df=df,
            factor_col=col,
            target_col=target_col,
            rolling_ic_window=rolling_ic_window,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            bars_per_year=bars_per_year,
        )
        rows.append(score.to_dict())
    out = pd.DataFrame(rows)
    return out.sort_values("total_score", ascending=False).reset_index(drop=True)
