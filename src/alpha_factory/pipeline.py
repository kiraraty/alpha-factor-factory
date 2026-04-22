from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .evaluator import evaluate_all_factors
from .features import add_base_factors, add_target, factor_columns
from .io import align_features, load_external_signal, load_ohlcv


@dataclass
class DedupConfig:
    enabled: bool
    ic_threshold: float
    method: str  # "spearman" or "pearson"


@dataclass
class FactoryConfig:
    ohlcv_path: str
    external_signal_path: str | None
    timestamp_col: str
    horizon_bars: int
    allow_exact_matches: bool
    fee_bps: float
    slippage_bps: float
    bars_per_year: float
    rolling_ic_window: int
    min_samples: int
    min_abs_rank_ic: float
    min_ic_stability: float
    min_net_return: float
    top_n: int
    leaderboard_path: str
    candidates_path: str
    dedup: DedupConfig

    @staticmethod
    def from_yaml(path: str) -> "FactoryConfig":
        config_path = Path(path).resolve()
        base_dir = config_path.parent
        project_root = base_dir.parent if base_dir.name.lower() in {"config", "configs"} else base_dir

        def resolve_path(raw_path: str | None) -> str | None:
            if raw_path is None:
                return None
            p = Path(raw_path)
            if p.is_absolute():
                return str(p)
            return str((project_root / p).resolve())

        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        dd = raw.get("dedup", {})

        return FactoryConfig(
            ohlcv_path=str(resolve_path(raw["data"]["ohlcv_path"])),
            external_signal_path=resolve_path(raw["data"].get("external_signal_path")),
            timestamp_col=raw["data"].get("timestamp_col", "timestamp"),
            horizon_bars=int(raw["target"]["horizon_bars"]),
            allow_exact_matches=bool(raw["alignment"].get("allow_exact_matches", True)),
            fee_bps=float(raw["cost"].get("fee_bps", 0.0)),
            slippage_bps=float(raw["cost"].get("slippage_bps", 0.0)),
            bars_per_year=float(raw["cost"].get("bars_per_year", 365.0)),
            rolling_ic_window=int(raw["evaluation"].get("rolling_ic_window", 120)),
            min_samples=int(raw["evaluation"].get("min_samples", 300)),
            min_abs_rank_ic=float(raw["evaluation"].get("min_abs_rank_ic", 0.02)),
            min_ic_stability=float(raw["evaluation"].get("min_ic_stability", 0.10)),
            min_net_return=float(raw["evaluation"].get("min_net_return", 0.0)),
            top_n=int(raw["selection"].get("top_n", 10)),
            leaderboard_path=str(resolve_path(raw["output"]["leaderboard_path"])),
            candidates_path=str(resolve_path(raw["output"]["candidates_path"])),
            dedup=DedupConfig(
                enabled=bool(dd.get("enabled", True)),
                ic_threshold=float(dd.get("ic_threshold", 0.70)),
                method=str(dd.get("method", "spearman")),
            ),
        )


def _quality_gate(scores: pd.DataFrame, cfg: FactoryConfig) -> pd.DataFrame:
    out = scores.copy()
    out = out[out["samples"] >= cfg.min_samples]
    out = out[out["rank_ic"].abs() >= cfg.min_abs_rank_ic]
    out = out[out["ic_stability"] >= cfg.min_ic_stability]
    out = out[out["net_return"] >= cfg.min_net_return]
    return out.sort_values("total_score", ascending=False).head(cfg.top_n).reset_index(drop=True)


def dedup_factors(
    candidates: pd.DataFrame,
    df: pd.DataFrame,
    threshold: float = 0.70,
    method: str = "spearman",
) -> pd.DataFrame:
    """贪心 IC 去重：按 total_score 降序，逐个检查与已选因子的相关性，
    跳过 max(abs(corr)) >= threshold 的冗余因子。"""
    if candidates.empty:
        return candidates

    factor_names = candidates["factor"].tolist()
    available = [f for f in factor_names if f in df.columns]
    if len(available) < 2:
        return candidates

    selected: list[str] = [available[0]]
    for col in available[1:]:
        is_redundant = False
        for sel in selected:
            if method == "spearman":
                corr = df[col].rank().corr(df[sel].rank())
            else:
                corr = df[col].corr(df[sel])
            if np.isfinite(corr) and abs(corr) >= threshold:
                is_redundant = True
                break
        if not is_redundant:
            selected.append(col)

    return candidates[candidates["factor"].isin(selected)].reset_index(drop=True)


def evaluate_on_df(
    df: pd.DataFrame,
    cfg: FactoryConfig,
    target_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """在给定 DataFrame 上执行因子评估 + 质量门控 + IC 去重。
    供 walk-forward 模块和主 pipeline 共用。"""
    with_factors = add_base_factors(df)
    with_target = add_target(with_factors, horizon_bars=cfg.horizon_bars)

    if target_col is None:
        target_col = f"forward_return_{cfg.horizon_bars}"
    factor_cols = factor_columns(with_target)

    leaderboard = evaluate_all_factors(
        df=with_target,
        factor_cols=factor_cols,
        target_col=target_col,
        rolling_ic_window=cfg.rolling_ic_window,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
        bars_per_year=cfg.bars_per_year,
    )
    candidates = _quality_gate(leaderboard, cfg)

    if cfg.dedup.enabled and not candidates.empty:
        candidates = dedup_factors(
            candidates=candidates,
            df=with_target,
            threshold=cfg.dedup.ic_threshold,
            method=cfg.dedup.method,
        )

    return leaderboard, candidates, target_col


def run_pipeline(config_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    leaderboard, candidates, _, _ = run_pipeline_with_frame(config_path)
    return leaderboard, candidates


def run_pipeline_with_frame(
    config_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    cfg = FactoryConfig.from_yaml(config_path)

    ohlcv = load_ohlcv(cfg.ohlcv_path, timestamp_col=cfg.timestamp_col)
    signal = load_external_signal(cfg.external_signal_path, timestamp_col=cfg.timestamp_col)
    merged = align_features(
        ohlcv=ohlcv,
        signal=signal,
        timestamp_col=cfg.timestamp_col,
        allow_exact_matches=cfg.allow_exact_matches,
    )

    with_factors = add_base_factors(merged)
    with_target = add_target(with_factors, horizon_bars=cfg.horizon_bars)

    target_col = f"forward_return_{cfg.horizon_bars}"
    factor_cols = factor_columns(with_target)

    leaderboard = evaluate_all_factors(
        df=with_target,
        factor_cols=factor_cols,
        target_col=target_col,
        rolling_ic_window=cfg.rolling_ic_window,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
        bars_per_year=cfg.bars_per_year,
    )
    candidates = _quality_gate(leaderboard, cfg)

    if cfg.dedup.enabled and not candidates.empty:
        candidates = dedup_factors(
            candidates=candidates,
            df=with_target,
            threshold=cfg.dedup.ic_threshold,
            method=cfg.dedup.method,
        )

    lb_path = Path(cfg.leaderboard_path)
    c_path = Path(cfg.candidates_path)
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(lb_path, index=False)
    candidates.to_csv(c_path, index=False)

    return leaderboard, candidates, with_target, target_col
