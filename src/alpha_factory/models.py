from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class StrategySpec:
    name: str
    factor: str
    style: str  # trend_follow / mean_revert
    entry_z: float
    exit_z: float
    hold_bars: int
    allow_short: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StrategyResult:
    name: str
    factor: str
    style: str
    total_return: float
    sharpe: float
    max_drawdown: float
    trades: int
    turnover: float
    pass_gate: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)

