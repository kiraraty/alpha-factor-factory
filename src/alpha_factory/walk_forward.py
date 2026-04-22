"""Walk-forward validation for factor discovery and strategy backtesting.

Implements anchored expanding window splits:
  Split 1: [=====train=====][==test==]
  Split 2: [=========train=========][==test==]
  Split 3: [=============train=============][==test==]

Factors are discovered on train, strategies are validated on test.
Only strategies that survive out-of-sample testing enter the pool.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, ValidationConfig, backtest_many
from .evaluator import evaluate_all_factors
from .features import add_base_factors, add_target, factor_columns
from .pipeline import DedupConfig, FactoryConfig, _quality_gate, dedup_factors
from .strategy_generator import StrategyGenConfig, generate_strategy_specs

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    enabled: bool
    n_splits: int
    test_ratio: float
    min_train_bars: int
    min_test_bars: int
    aggregate: str  # "strict" or "mean"


@dataclass
class SplitResult:
    split_idx: int
    train_rows: int
    test_rows: int
    n_candidates: int
    strategy_results: pd.DataFrame


def generate_splits(
    df: pd.DataFrame,
    timestamp_col: str,
    cfg: WalkForwardConfig,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate anchored expanding window (train, test) pairs.

    The training window always starts from the beginning of the data.
    Each successive split extends the training cutoff forward and places
    a fixed-ratio test window after it.
    """
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df_sorted)
    n_splits = cfg.n_splits

    test_size = max(int(n * cfg.test_ratio), cfg.min_test_bars)

    total_needed = cfg.min_train_bars + test_size
    if n < total_needed:
        logger.warning(
            "Data too short for walk-forward: %d rows < %d needed", n, total_needed
        )
        return []

    usable = n - cfg.min_train_bars
    if usable < test_size:
        logger.warning("Not enough data for even one split")
        return []

    step = max(1, (usable - test_size) // max(n_splits - 1, 1))

    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(n_splits):
        train_end = cfg.min_train_bars + i * step
        test_end = min(train_end + test_size, n)

        if train_end >= n or (test_end - train_end) < cfg.min_test_bars:
            break

        train_df = df_sorted.iloc[:train_end].copy()
        test_df = df_sorted.iloc[train_end:test_end].copy()

        if len(train_df) < cfg.min_train_bars or len(test_df) < cfg.min_test_bars:
            continue

        splits.append((train_df, test_df))
        logger.info(
            "Split %d: train [0:%d] (%d rows), test [%d:%d] (%d rows)",
            i, train_end, len(train_df), train_end, test_end, len(test_df),
        )

    return splits


def run_walk_forward(
    df: pd.DataFrame,
    factory_cfg: FactoryConfig,
    wf_cfg: WalkForwardConfig,
    strategy_gen_cfg: StrategyGenConfig,
    bt_cfg: BacktestConfig,
    val_cfg: ValidationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[SplitResult]]:
    """Execute walk-forward validation across all splits.

    Returns:
        aggregated_results: strategy results aggregated across splits
        all_candidates: union of per-split candidates (for reporting)
        split_details: per-split SplitResult list
    """
    splits = generate_splits(df, factory_cfg.timestamp_col, wf_cfg)
    if not splits:
        logger.warning("No valid splits generated, falling back to full-sample")
        return pd.DataFrame(), pd.DataFrame(), []

    target_col = f"forward_return_{factory_cfg.horizon_bars}"
    split_details: list[SplitResult] = []
    all_candidates_list: list[pd.DataFrame] = []
    per_strategy: dict[str, list[dict]] = {}

    for idx, (train_df, test_df) in enumerate(splits):
        logger.info("=== Walk-Forward Split %d/%d ===", idx + 1, len(splits))

        # --- Train phase: discover factors ---
        train_with_factors = add_base_factors(train_df)
        train_with_target = add_target(train_with_factors, horizon_bars=factory_cfg.horizon_bars)
        train_factor_cols = factor_columns(train_with_target)

        train_leaderboard = evaluate_all_factors(
            df=train_with_target,
            factor_cols=train_factor_cols,
            target_col=target_col,
            rolling_ic_window=factory_cfg.rolling_ic_window,
            fee_bps=factory_cfg.fee_bps,
            slippage_bps=factory_cfg.slippage_bps,
            bars_per_year=factory_cfg.bars_per_year,
        )
        train_candidates = _quality_gate(train_leaderboard, factory_cfg)

        if factory_cfg.dedup.enabled and not train_candidates.empty:
            train_candidates = dedup_factors(
                candidates=train_candidates,
                df=train_with_target,
                threshold=factory_cfg.dedup.ic_threshold,
                method=factory_cfg.dedup.method,
            )

        train_candidates_tagged = train_candidates.copy()
        train_candidates_tagged["split_idx"] = idx
        all_candidates_list.append(train_candidates_tagged)

        if train_candidates.empty:
            logger.warning("Split %d: no candidates passed quality gate", idx)
            split_details.append(SplitResult(
                split_idx=idx,
                train_rows=len(train_df),
                test_rows=len(test_df),
                n_candidates=0,
                strategy_results=pd.DataFrame(),
            ))
            continue

        # --- Test phase: generate and backtest strategies on OOS data ---
        test_with_factors = add_base_factors(test_df)
        test_with_target = add_target(test_with_factors, horizon_bars=factory_cfg.horizon_bars)

        specs = generate_strategy_specs(
            candidates=train_candidates,
            leaderboard=train_leaderboard,
            cfg=strategy_gen_cfg,
        )

        test_results = backtest_many(
            df=test_with_target,
            specs=specs,
            target_col=target_col,
            bt_cfg=bt_cfg,
            val_cfg=val_cfg,
        )

        split_details.append(SplitResult(
            split_idx=idx,
            train_rows=len(train_df),
            test_rows=len(test_df),
            n_candidates=len(train_candidates),
            strategy_results=test_results,
        ))

        for _, row in test_results.iterrows():
            name = row["name"]
            if name not in per_strategy:
                per_strategy[name] = []
            per_strategy[name].append(row.to_dict())

        n_passed = int(test_results["pass_gate"].sum()) if not test_results.empty else 0
        logger.info(
            "Split %d: %d candidates, %d strategies, %d passed OOS",
            idx, len(train_candidates), len(test_results), n_passed,
        )

    # --- Aggregate across splits ---
    aggregated = _aggregate_results(per_strategy, wf_cfg, len(splits))

    all_candidates = (
        pd.concat(all_candidates_list, ignore_index=True)
        if all_candidates_list else pd.DataFrame()
    )

    return aggregated, all_candidates, split_details


def _aggregate_results(
    per_strategy: dict[str, list[dict]],
    wf_cfg: WalkForwardConfig,
    n_splits: int,
) -> pd.DataFrame:
    """Aggregate per-split strategy results.

    strict: only strategies that pass_gate in ALL splits survive.
    mean: strategies are ranked by mean Sharpe across splits.
    """
    if not per_strategy:
        return pd.DataFrame()

    rows: list[dict] = []
    for name, split_rows in per_strategy.items():
        if not split_rows:
            continue

        n_appearances = len(split_rows)
        n_passed = sum(1 for r in split_rows if r.get("pass_gate", False))

        avg_sharpe = float(np.nanmean([r["sharpe"] for r in split_rows]))
        avg_return = float(np.nanmean([r["total_return"] for r in split_rows]))
        worst_mdd = float(np.nanmin([r["max_drawdown"] for r in split_rows]))
        avg_turnover = float(np.nanmean([r["turnover"] for r in split_rows]))
        total_trades = int(np.nansum([r["trades"] for r in split_rows]))

        if wf_cfg.aggregate == "strict":
            pass_gate = n_passed == n_appearances and n_appearances == n_splits
            reason = "pass" if pass_gate else f"failed_{n_appearances - n_passed}_of_{n_appearances}_splits"
        else:  # mean
            pass_gate = avg_sharpe > 0 and n_passed >= max(1, n_appearances // 2)
            reason = "pass" if pass_gate else "mean_metrics_insufficient"

        base = split_rows[0]
        rows.append({
            "name": name,
            "factor": base.get("factor", ""),
            "style": base.get("style", ""),
            "total_return": avg_return,
            "sharpe": avg_sharpe,
            "max_drawdown": worst_mdd,
            "trades": total_trades,
            "turnover": avg_turnover,
            "pass_gate": pass_gate,
            "reason": reason,
            "n_splits_tested": n_appearances,
            "n_splits_passed": n_passed,
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(
        ["pass_gate", "sharpe", "total_return"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
