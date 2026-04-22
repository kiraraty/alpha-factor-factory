from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import StrategyResult, StrategySpec


@dataclass
class BacktestConfig:
    zscore_window: int
    fee_bps: float
    slippage_bps: float
    bars_per_year: float = 365.0  # 加密 24/7；日线=365，小时=8760，分钟=525600


@dataclass
class ValidationConfig:
    min_total_return: float
    min_sharpe: float
    max_drawdown: float
    min_trades: int
    max_turnover: float


def _max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min()) if len(drawdown) else float("nan")


def _zscore(series: pd.Series, window: int) -> pd.Series:
    rolling_mean = series.rolling(window=window, min_periods=window).mean()
    rolling_std = series.rolling(window=window, min_periods=window).std()
    return (series - rolling_mean) / rolling_std.replace(0.0, np.nan)


def _build_position(spec: StrategySpec, z: pd.Series) -> pd.Series:
    arr = z.to_numpy()
    pos = np.zeros(len(arr), dtype=float)
    state = 0.0
    hold = 0

    for i, value in enumerate(arr):
        if not np.isfinite(value):
            pos[i] = state
            continue

        if state == 0.0:
            if value >= spec.entry_z:
                state = 1.0 if spec.style == "trend_follow" else -1.0
            elif value <= -spec.entry_z:
                state = -1.0 if spec.style == "trend_follow" else 1.0

            if not spec.allow_short and state < 0:
                state = 0.0
            hold = 0 if state == 0.0 else 1
        else:
            hold += 1
            should_exit = abs(value) <= spec.exit_z or hold >= spec.hold_bars
            if should_exit:
                state = 0.0
                hold = 0

        pos[i] = state

    return pd.Series(pos, index=z.index, name="position")


def _validate(metrics: dict, rules: ValidationConfig) -> tuple[bool, str]:
    if metrics["turnover"] > rules.max_turnover:
        return False, "turnover_too_high"
    if metrics["max_drawdown"] < -abs(rules.max_drawdown):
        return False, "drawdown_too_large"
    if metrics["trades"] < rules.min_trades:
        return False, "insufficient_trades"
    if metrics["sharpe"] < rules.min_sharpe:
        return False, "sharpe_below_threshold"
    if metrics["total_return"] < rules.min_total_return:
        return False, "total_return_below_threshold"
    return True, "pass"


def backtest_strategy(
    df: pd.DataFrame,
    spec: StrategySpec,
    target_col: str,
    bt_cfg: BacktestConfig,
    val_cfg: ValidationConfig,
) -> StrategyResult:
    if spec.factor not in df.columns:
        return StrategyResult(
            name=spec.name,
            factor=spec.factor,
            style=spec.style,
            total_return=float("nan"),
            sharpe=float("nan"),
            max_drawdown=float("nan"),
            trades=0,
            turnover=float("nan"),
            pass_gate=False,
            reason="factor_not_found",
        )

    work = df[[spec.factor, "close", target_col]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(work) < max(50, bt_cfg.zscore_window + 5):
        return StrategyResult(
            name=spec.name,
            factor=spec.factor,
            style=spec.style,
            total_return=float("nan"),
            sharpe=float("nan"),
            max_drawdown=float("nan"),
            trades=0,
            turnover=float("nan"),
            pass_gate=False,
            reason="insufficient_samples",
        )

    z = _zscore(work[spec.factor], bt_cfg.zscore_window)
    position = _build_position(spec, z=z)

    bar_ret = work["close"].pct_change().fillna(0.0)
    gross = position.shift(1).fillna(0.0) * bar_ret
    turnover = position.diff().abs().fillna(position.abs())
    costs = turnover * (bt_cfg.fee_bps + bt_cfg.slippage_bps) / 10000.0
    net = gross - costs

    equity = (1.0 + net).cumprod()
    total_return = float(equity.iloc[-1] - 1.0) if len(equity) else float("nan")
    ret_std = float(net.std(ddof=1))
    sharpe_scale = float(np.sqrt(max(bt_cfg.bars_per_year, 1.0)))
    sharpe = float(net.mean() / ret_std * sharpe_scale) if ret_std > 0 else float("nan")
    mdd = _max_drawdown(equity)
    trades = int((turnover > 0).sum())
    avg_turnover = float(turnover.mean())

    metrics = {
        "total_return": np.nan_to_num(total_return, nan=-1.0),
        "sharpe": np.nan_to_num(sharpe, nan=-999.0),
        "max_drawdown": np.nan_to_num(mdd, nan=-1.0),
        "trades": trades,
        "turnover": np.nan_to_num(avg_turnover, nan=np.inf),
    }
    pass_gate, reason = _validate(metrics, val_cfg)

    return StrategyResult(
        name=spec.name,
        factor=spec.factor,
        style=spec.style,
        total_return=float(total_return),
        sharpe=float(sharpe),
        max_drawdown=float(mdd),
        trades=trades,
        turnover=float(avg_turnover),
        pass_gate=pass_gate,
        reason=reason,
    )


def backtest_many(
    df: pd.DataFrame,
    specs: list[StrategySpec],
    target_col: str,
    bt_cfg: BacktestConfig,
    val_cfg: ValidationConfig,
) -> pd.DataFrame:
    rows = []
    for spec in specs:
        rows.append(
            backtest_strategy(
                df=df,
                spec=spec,
                target_col=target_col,
                bt_cfg=bt_cfg,
                val_cfg=val_cfg,
            ).to_dict()
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False]).reset_index(
        drop=True
    )
