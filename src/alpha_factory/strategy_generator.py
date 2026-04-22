from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .models import StrategySpec


@dataclass
class StrategyGenConfig:
    seed: int
    base_factors_n: int
    strategies_per_factor: int
    max_total_strategies: int
    fallback_top_leaderboard: bool
    allow_short: bool
    hold_bars_choices: list[int]
    entry_z_choices: list[float]
    exit_z_choices: list[float]
    styles: list[str]
    llm_override_path: str | None


def _make_name(factor: str, style: str, entry_z: float, exit_z: float, hold_bars: int, idx: int) -> str:
    return (
        f"stg_{factor}_{style}_ez{entry_z:.1f}_xz{exit_z:.1f}_h{hold_bars}_v{idx}"
        .replace(".", "p")
        .replace("-", "m")
    )


def _sanitize_style(style: str) -> str:
    if style in {"trend_follow", "mean_revert"}:
        return style
    return "trend_follow"


def _sanitize_spec(raw: dict, idx: int) -> StrategySpec | None:
    required = {"factor", "style", "entry_z", "exit_z", "hold_bars"}
    if not required.issubset(raw):
        return None
    factor = str(raw["factor"])
    style = _sanitize_style(str(raw["style"]))
    entry_z = float(raw["entry_z"])
    exit_z = float(raw["exit_z"])
    hold_bars = int(raw["hold_bars"])
    allow_short = bool(raw.get("allow_short", True))
    if hold_bars <= 0:
        return None
    if entry_z <= 0 or exit_z < 0:
        return None
    if exit_z >= entry_z:
        return None
    name = raw.get("name") or _make_name(factor, style, entry_z, exit_z, hold_bars, idx)
    return StrategySpec(
        name=str(name),
        factor=factor,
        style=style,
        entry_z=entry_z,
        exit_z=exit_z,
        hold_bars=hold_bars,
        allow_short=allow_short,
    )


def _load_llm_specs(path: str | None) -> list[StrategySpec]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, list):
        return []

    out: list[StrategySpec] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        spec = _sanitize_spec(item, i)
        if spec:
            out.append(spec)
    return out


def _choose_factors(
    candidates: pd.DataFrame,
    leaderboard: pd.DataFrame,
    cfg: StrategyGenConfig,
) -> list[str]:
    if len(candidates):
        return candidates["factor"].head(cfg.base_factors_n).tolist()
    if cfg.fallback_top_leaderboard and len(leaderboard):
        return leaderboard["factor"].head(cfg.base_factors_n).tolist()
    return []


def generate_strategy_specs(
    candidates: pd.DataFrame,
    leaderboard: pd.DataFrame,
    cfg: StrategyGenConfig,
) -> list[StrategySpec]:
    rng = np.random.default_rng(cfg.seed)
    factors = _choose_factors(candidates=candidates, leaderboard=leaderboard, cfg=cfg)

    specs: list[StrategySpec] = []
    serial = 0
    for factor in factors:
        for _ in range(cfg.strategies_per_factor):
            style = str(rng.choice(cfg.styles))
            entry_z = float(rng.choice(cfg.entry_z_choices))
            exit_z = float(rng.choice(cfg.exit_z_choices))
            hold_bars = int(rng.choice(cfg.hold_bars_choices))
            if exit_z >= entry_z:
                continue
            name = _make_name(factor, style, entry_z, exit_z, hold_bars, serial)
            serial += 1
            specs.append(
                StrategySpec(
                    name=name,
                    factor=factor,
                    style=style,
                    entry_z=entry_z,
                    exit_z=exit_z,
                    hold_bars=hold_bars,
                    allow_short=cfg.allow_short,
                )
            )
            if len(specs) >= cfg.max_total_strategies:
                break
        if len(specs) >= cfg.max_total_strategies:
            break

    # 可选：读取大模型离线产出的策略补丁文件（JSON list）并追加。
    # 这样即使主流程离线，也能通过外部模型参与策略变异。
    llm_specs = _load_llm_specs(cfg.llm_override_path)
    known = {s.name for s in specs}
    for item in llm_specs:
        if item.name in known:
            continue
        specs.append(item)
        known.add(item.name)
        if len(specs) >= cfg.max_total_strategies:
            break

    return specs

