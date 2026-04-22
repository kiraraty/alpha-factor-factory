from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.backtest import BacktestConfig, ValidationConfig, backtest_many
from alpha_factory.combo_features import append_llm_combo_factors
from alpha_factory.dsl import canonicalize_expression, eval_expression, expression_signature
from alpha_factory.evaluator import evaluate_all_factors
from alpha_factory.features import add_base_factors, add_target
from alpha_factory.io import align_features, load_external_signal
from alpha_factory.llm_combo import ComboLeg, ComboProposal, LLMComboConfig, generate_llm_combo_proposals
from alpha_factory.models import StrategySpec
from alpha_factory.vector_memory import append_vector_memory_record, build_vector_memory_note


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ReAct-style autonomous combo mining with user-specified market scope.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory of parquet kline files.")
    parser.add_argument("--symbols", type=str, required=True, help="Comma separated symbols, e.g. BTC,ETH,SOL.")
    parser.add_argument("--timeframe-minutes", type=int, required=True, help="Resample timeframe in minutes.")
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai")
    parser.add_argument(
        "--external-signal-path",
        type=str,
        default="data/raw/external_signals.csv",
        help="Optional external signal csv aligned to the same market calendar.",
    )
    parser.add_argument("--start-date", type=str, default="", help="Start date in YYYY-MM-DD (local timezone).")
    parser.add_argument("--end-date", type=str, default="", help="End date in YYYY-MM-DD (local timezone).")
    parser.add_argument("--year", type=int, default=0, help="Optional year filter when start/end not set.")
    parser.add_argument("--horizon-bars", type=int, default=5)
    parser.add_argument("--rolling-ic-window", type=int, default=240)
    parser.add_argument("--fee-bps", type=float, default=4.0)
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--min-bars-per-symbol", type=int, default=10000)
    parser.add_argument("--max-bars-per-symbol", type=int, default=0, help="0 means unlimited; >0 keeps latest N bars.")
    parser.add_argument("--react-rounds", type=int, default=2, help="Number of propose->evaluate refinement rounds.")
    parser.add_argument("--proposal-mode", type=str, default="combo", choices=["combo", "dsl"])

    parser.add_argument("--min-total-return", type=float, default=0.0)
    parser.add_argument("--min-sharpe", type=float, default=0.05)
    parser.add_argument("--max-drawdown", type=float, default=0.40)
    parser.add_argument("--min-trades", type=int, default=5)
    parser.add_argument("--max-turnover", type=float, default=0.03, help="Hard turnover gate, lower means stricter.")

    parser.add_argument("--style-flip-test", dest="style_flip_test", action="store_true")
    parser.add_argument("--no-style-flip-test", dest="style_flip_test", action="store_false")
    parser.set_defaults(style_flip_test=True)

    parser.add_argument("--hold-min-multiplier", type=float, default=1.5, help="Min hold_bars = horizon * this.")
    parser.add_argument("--hold-max-multiplier", type=float, default=6.0, help="Max hold_bars = horizon * this.")
    parser.add_argument("--min-entry-z", type=float, default=1.6)
    parser.add_argument("--max-entry-z", type=float, default=2.8)
    parser.add_argument("--max-exit-z", type=float, default=0.6)
    parser.add_argument("--max-exit-entry-ratio", type=float, default=0.45)
    parser.add_argument("--feedback-top-k", type=int, default=6)
    parser.add_argument("--param-search", dest="param_search", action="store_true")
    parser.add_argument("--no-param-search", dest="param_search", action="store_false")
    parser.set_defaults(param_search=True)
    parser.add_argument("--param-entry-multipliers", type=str, default="0.9,1.0,1.1")
    parser.add_argument("--param-exit-multipliers", type=str, default="0.8,1.0")
    parser.add_argument("--param-hold-multipliers", type=str, default="1.0,1.5")
    parser.add_argument("--param-max-variants", type=int, default=6)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--min-train-bars", type=int, default=5000)
    parser.add_argument("--min-test-bars", type=int, default=1500)
    parser.add_argument("--walk-forward-splits", type=int, default=1, help=">1 enables multi-window walk-forward.")
    parser.add_argument("--oos-required", dest="oos_required", action="store_true")
    parser.add_argument("--no-oos-required", dest="oos_required", action="store_false")
    parser.set_defaults(oos_required=True)
    parser.add_argument("--llm-director", dest="llm_director", action="store_true")
    parser.add_argument("--no-llm-director", dest="llm_director", action="store_false")
    parser.set_defaults(llm_director=True)

    parser.add_argument("--llm-base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--llm-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--llm-fallback-models", type=str, default="")
    parser.add_argument("--llm-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--llm-fallback-base-url", type=str, default="")
    parser.add_argument("--llm-fallback-model", type=str, default="")
    parser.add_argument("--llm-fallback-key-env", type=str, default="")
    parser.add_argument("--llm-no-env-proxy", dest="llm_no_env_proxy", action="store_true")
    parser.add_argument("--no-llm-no-env-proxy", dest="llm_no_env_proxy", action="store_false")
    parser.set_defaults(llm_no_env_proxy=True)
    parser.add_argument("--llm-max-combos", type=int, default=8)
    parser.add_argument("--llm-max-expressions", type=int, default=24)
    parser.add_argument("--llm-timeout-sec", type=float, default=90.0)
    parser.add_argument("--llm-max-retries", type=int, default=1)
    parser.add_argument("--combo-zscore-window", type=int, default=120)
    parser.add_argument("--dsl-expressions-file", type=str, default="")
    parser.add_argument("--dsl-max-nodes", type=int, default=64)
    parser.add_argument("--dsl-max-depth", type=int, default=12)
    parser.add_argument("--dsl-min-valid-samples", type=int, default=300)
    parser.add_argument("--dsl-clip-abs", type=float, default=20.0)
    parser.add_argument("--strategy-memory-file", type=str, default="outputs/react_strategy_memory.csv")
    parser.add_argument("--strategy-memory-top-n", type=int, default=40)
    parser.add_argument("--search-policy-file", type=str, default="outputs/react_search_policy.json")
    parser.add_argument("--memory-file", type=str, default="outputs/react_memory.jsonl")
    parser.add_argument("--memory-lookback-runs", type=int, default=30)
    parser.add_argument("--vector-memory-enabled", dest="vector_memory_enabled", action="store_true")
    parser.add_argument("--no-vector-memory-enabled", dest="vector_memory_enabled", action="store_false")
    parser.set_defaults(vector_memory_enabled=True)
    parser.add_argument("--vector-memory-db", type=str, default="outputs/react_vector_memory.sqlite3")
    parser.add_argument("--vector-memory-top-k", type=int, default=6)
    parser.add_argument("--vector-memory-lookback-rows", type=int, default=500)
    parser.add_argument("--vector-memory-min-similarity", type=float, default=0.05)
    parser.add_argument("--vector-memory-embedding-dim", type=int, default=384)
    parser.add_argument("--paper-whitelist-file", type=str, default="outputs/paper_whitelist.csv")
    parser.add_argument("--paper-whitelist-top-n", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def _parse_date(date_str: str, timezone_name: str) -> pd.Timestamp | None:
    if not date_str:
        return None
    return pd.Timestamp(date_str, tz=timezone_name)


def _bars_per_year(timeframe_minutes: int) -> float:
    return 365.0 * 24.0 * 60.0 / max(float(timeframe_minutes), 1.0)


def _effective_constraints(args: argparse.Namespace, policy: dict | None = None) -> dict:
    policy = policy or {}

    def pick(key: str, default):
        return policy.get(key, default)

    hold_min_mult = float(pick("hold_min_multiplier", args.hold_min_multiplier))
    hold_max_mult = float(pick("hold_max_multiplier", args.hold_max_multiplier))
    hold_min = max(2, int(round(args.horizon_bars * hold_min_mult)))
    hold_max = max(hold_min, int(round(args.horizon_bars * hold_max_mult)))

    min_entry = float(pick("min_entry_z", args.min_entry_z))
    max_entry = float(pick("max_entry_z", args.max_entry_z))
    max_exit_z = float(pick("max_exit_z", args.max_exit_z))
    max_exit_entry_ratio = float(pick("max_exit_entry_ratio", args.max_exit_entry_ratio))

    if "entry_z_range" in policy and isinstance(policy["entry_z_range"], (list, tuple)) and len(policy["entry_z_range"]) == 2:
        try:
            min_entry = float(policy["entry_z_range"][0])
            max_entry = float(policy["entry_z_range"][1])
        except (TypeError, ValueError):
            pass

    if "hold_bars_range" in policy and isinstance(policy["hold_bars_range"], (list, tuple)) and len(policy["hold_bars_range"]) == 2:
        try:
            hold_min = max(2, int(policy["hold_bars_range"][0]))
            hold_max = max(hold_min, int(policy["hold_bars_range"][1]))
        except (TypeError, ValueError):
            pass

    return {
        "max_turnover": float(pick("max_turnover", args.max_turnover)),
        "max_drawdown": float(pick("max_drawdown", args.max_drawdown)),
        "min_sharpe": float(pick("min_sharpe", args.min_sharpe)),
        "min_total_return": float(pick("min_total_return", args.min_total_return)),
        "min_trades": int(pick("min_trades", args.min_trades)),
        "hold_min": hold_min,
        "hold_max": hold_max,
        "min_entry_z": min_entry,
        "max_entry_z": max_entry,
        "max_exit_z": max_exit_z,
        "max_exit_entry_ratio": max_exit_entry_ratio,
        "preferred_styles": policy.get("preferred_styles"),
    }


def _constraint_hint(args: argparse.Namespace, policy: dict | None = None) -> str:
    eff = _effective_constraints(args, policy)
    payload = {
        "hard_constraints": {
            "max_turnover": round(eff["max_turnover"], 4),
            "max_drawdown": round(eff["max_drawdown"], 4),
            "min_sharpe": round(eff["min_sharpe"], 4),
            "min_total_return": round(eff["min_total_return"], 4),
            "min_trades": int(eff["min_trades"]),
            "horizon_bars": int(args.horizon_bars),
            "hold_bars_range": [eff["hold_min"], eff["hold_max"]],
            "entry_z_range": [round(eff["min_entry_z"], 4), round(eff["max_entry_z"], 4)],
            "exit_z_max": round(eff["max_exit_z"], 4),
            "exit_entry_ratio_max": round(eff["max_exit_entry_ratio"], 4),
            "style_flip_test": bool(args.style_flip_test),
        },
        "optimize_focus": [
            "低换手",
            "回撤可控",
            "在多币种上保持一致性",
            "避免高度相似组合",
        ],
    }
    return "系统约束如下，请严格遵守并据此生成下一轮提案: " + json.dumps(payload, ensure_ascii=False)


def _align_proposal(p: ComboProposal, args: argparse.Namespace, policy: dict | None = None) -> ComboProposal:
    eff = _effective_constraints(args, policy)
    hold_min = eff["hold_min"]
    hold_max = eff["hold_max"]

    entry_z = min(max(float(p.entry_z), eff["min_entry_z"]), eff["max_entry_z"])
    exit_cap = min(eff["max_exit_z"], entry_z * eff["max_exit_entry_ratio"])
    exit_floor = 0.05
    if exit_cap <= exit_floor:
        exit_cap = min(entry_z * 0.5, eff["max_exit_z"])
    exit_z = min(max(float(p.exit_z), exit_floor), max(exit_cap, exit_floor))
    if exit_z >= entry_z:
        exit_z = max(exit_floor, min(eff["max_exit_z"], entry_z * 0.5))

    hold_bars = int(min(max(int(p.hold_bars), hold_min), hold_max))
    return ComboProposal(
        name=p.name,
        legs=p.legs,
        style=p.style,
        entry_z=entry_z,
        exit_z=exit_z,
        hold_bars=hold_bars,
        allow_short=p.allow_short,
    )


def _parse_multipliers(raw: str) -> list[float]:
    vals = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    return vals or [1.0]


def _param_variants(p: ComboProposal, args: argparse.Namespace, policy: dict | None = None) -> list[ComboProposal]:
    if not args.param_search:
        return [p]
    entry_ms = _parse_multipliers(args.param_entry_multipliers)
    exit_ms = _parse_multipliers(args.param_exit_multipliers)
    hold_ms = _parse_multipliers(args.param_hold_multipliers)
    variants: list[ComboProposal] = []
    for em in entry_ms:
        for xm in exit_ms:
            for hm in hold_ms:
                v = ComboProposal(
                    name=p.name,
                    legs=p.legs,
                    style=p.style,
                    entry_z=max(0.05, p.entry_z * em),
                    exit_z=max(0.01, p.exit_z * xm),
                    hold_bars=max(1, int(round(p.hold_bars * hm))),
                    allow_short=p.allow_short,
                )
                v = _align_proposal(v, args, policy)
                if v.exit_z >= v.entry_z:
                    v = ComboProposal(
                        name=v.name,
                        legs=v.legs,
                        style=v.style,
                        entry_z=v.entry_z,
                        exit_z=min(v.exit_z, max(0.01, v.entry_z * 0.5)),
                        hold_bars=v.hold_bars,
                        allow_short=v.allow_short,
                    )
                variants.append(v)
                if len(variants) >= args.param_max_variants:
                    return variants
    return variants


def _dsl_param_variants(args: argparse.Namespace, policy: dict | None = None) -> list[dict]:
    eff = _effective_constraints(args, policy)
    base_entry = min(max(1.8, eff["min_entry_z"]), eff["max_entry_z"])
    base_exit_cap = min(eff["max_exit_z"], base_entry * eff["max_exit_entry_ratio"])
    base_exit = min(0.4, base_exit_cap) if base_exit_cap > 0.05 else max(0.05, base_exit_cap)
    base_exit = min(max(base_exit, 0.05), max(0.05, base_exit_cap))
    base_hold = int(min(max(int(round(args.horizon_bars * 2.0)), eff["hold_min"]), eff["hold_max"]))

    entry_ms = _parse_multipliers(args.param_entry_multipliers)
    exit_ms = _parse_multipliers(args.param_exit_multipliers)
    hold_ms = _parse_multipliers(args.param_hold_multipliers)
    out: list[dict] = []
    for em in entry_ms:
        for xm in exit_ms:
            for hm in hold_ms:
                entry = min(max(base_entry * em, eff["min_entry_z"]), eff["max_entry_z"])
                exit_cap = min(eff["max_exit_z"], entry * eff["max_exit_entry_ratio"])
                exit_z = min(max(base_exit * xm, 0.01), max(0.05, exit_cap))
                if exit_z >= entry:
                    exit_z = max(0.01, min(exit_cap, entry * 0.5))
                hold_bars = int(min(max(int(round(base_hold * hm)), eff["hold_min"]), eff["hold_max"]))
                out.append(
                    {
                        "entry_z": float(entry),
                        "exit_z": float(exit_z),
                        "hold_bars": int(hold_bars),
                        "allow_short": True,
                    }
                )
                if len(out) >= args.param_max_variants:
                    return out
    return out or [
        {
            "entry_z": float(base_entry),
            "exit_z": float(base_exit),
            "hold_bars": int(base_hold),
            "allow_short": True,
        }
    ]


def _fallback_proposals(
    leaderboard: pd.DataFrame,
    candidates: pd.DataFrame,
    max_combos: int,
) -> list[ComboProposal]:
    factors = candidates["factor"].dropna().astype(str).tolist()
    if not factors:
        factors = leaderboard["factor"].dropna().astype(str).tolist()
    factors = [f for f in factors if f]
    if len(factors) < 2:
        return []

    weight_patterns = [
        (0.7, 0.3),
        (0.6, -0.4),
        (0.5, 0.5),
        (0.8, -0.2),
    ]

    proposals: list[ComboProposal] = []
    for i in range(len(factors) - 1):
        for j in range(i + 1, len(factors)):
            for k, (w1, w2) in enumerate(weight_patterns):
                name = f"auto_{factors[i]}_{factors[j]}_{k}"
                proposals.append(
                    ComboProposal(
                        name=name,
                        legs=[
                            ComboLeg(name=factors[i], weight=w1),
                            ComboLeg(name=factors[j], weight=w2),
                        ],
                        style="mean_revert",
                        entry_z=1.6,
                        exit_z=0.4,
                        hold_bars=12,
                        allow_short=True,
                    )
                )
                if len(proposals) >= max_combos:
                    return proposals
    return proposals


def _load_seed_expressions(path: Path) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    out: list[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, dict):
                s = str(item.get("expression", "")).strip()
                if s:
                    out.append(s)
    return out


def _load_strategy_memory_expressions(path: Path, top_n: int) -> list[str]:
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return []
    if df.empty:
        return []

    work = df.copy()
    if "pass_gate" in work.columns:
        pass_mask = work["pass_gate"].astype(str).str.lower().isin({"true", "1", "pass"})
        if pass_mask.any():
            work = work[pass_mask]
    if work.empty and "reason" in df.columns:
        work = df[df["reason"].astype(str).str.lower() == "pass"].copy()
    if work.empty:
        work = df.copy()

    sort_cols: list[str] = []
    ascending: list[bool] = []
    for col in ["sharpe", "total_return", "reward", "pass_rate", "turnover"]:
        if col in work.columns:
            sort_cols.append(col)
            ascending.append(False if col != "turnover" else True)
    if sort_cols:
        work = work.sort_values(sort_cols, ascending=ascending)

    out: list[str] = []
    seen: set[str] = set()
    for _, row in work.head(max(top_n, 1)).iterrows():
        raw = str(row.get("expression") or row.get("proposal_name") or "").strip()
        if not raw:
            continue
        try:
            canon = canonicalize_expression(raw)
        except Exception:  # noqa: BLE001
            continue
        sig = expression_signature(canon)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(canon)
    return out


def _update_strategy_memory_file(path: Path, final_df: pd.DataFrame, top_n: int, source_output_dir: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if final_df.empty:
        if not path.exists():
            pd.DataFrame(
                columns=[
                    "updated_at_utc",
                    "source_output_dir",
                    "expression",
                    "expression_signature",
                    "symbol",
                    "style",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "turnover",
                    "trades",
                ]
            ).to_csv(path, index=False)
        return 0

    passed = final_df[final_df["pass_gate"] == True].copy()  # noqa: E712
    if passed.empty:
        if not path.exists():
            pd.DataFrame(
                columns=[
                    "updated_at_utc",
                    "source_output_dir",
                    "expression",
                    "expression_signature",
                    "symbol",
                    "style",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "turnover",
                    "trades",
                ]
            ).to_csv(path, index=False)
        return 0

    sort_cols: list[str] = []
    ascending: list[bool] = []
    for col in ["sharpe", "total_return", "turnover"]:
        if col in passed.columns:
            sort_cols.append(col)
            ascending.append(False if col != "turnover" else True)
    if sort_cols:
        passed = passed.sort_values(sort_cols, ascending=ascending)
    passed = passed.head(max(top_n, 1)).copy()
    passed["updated_at_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    passed["source_output_dir"] = str(source_output_dir)

    rows: list[dict] = []
    for _, r in passed.iterrows():
        raw = str(r.get("expression") or r.get("proposal_name") or "").strip()
        if not raw:
            continue
        try:
            canon = canonicalize_expression(raw)
        except Exception:  # noqa: BLE001
            continue
        rows.append(
            {
                "updated_at_utc": r["updated_at_utc"],
                "source_output_dir": r["source_output_dir"],
                "expression": canon,
                "expression_signature": expression_signature(canon),
                "symbol": str(r.get("symbol", "")),
                "style": str(r.get("style", "")),
                "total_return": float(r.get("total_return", 0.0)),
                "sharpe": float(r.get("sharpe", 0.0)),
                "max_drawdown": float(r.get("max_drawdown", 0.0)),
                "turnover": float(r.get("turnover", 0.0)),
                "trades": int(r.get("trades", 0)),
            }
        )

    if not rows:
        if not path.exists():
            pd.DataFrame(
                columns=[
                    "updated_at_utc",
                    "source_output_dir",
                    "expression",
                    "expression_signature",
                    "symbol",
                    "style",
                    "total_return",
                    "sharpe",
                    "max_drawdown",
                    "turnover",
                    "trades",
                ]
            ).to_csv(path, index=False)
        return 0

    new_df = pd.DataFrame(rows)
    if path.exists():
        try:
            old_df = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            old_df = pd.DataFrame()
        merged = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged = new_df
    if "expression_signature" in merged.columns:
        merged = merged.drop_duplicates(subset=["expression_signature"], keep="last")
    merged = merged.sort_values(["sharpe", "total_return"], ascending=[False, False], na_position="last")
    merged.to_csv(path, index=False)
    return int(len(new_df))


def _fallback_dsl_expressions(
    leaderboard: pd.DataFrame,
    candidates: pd.DataFrame,
    max_expressions: int,
) -> list[str]:
    factors = candidates["factor"].dropna().astype(str).tolist()
    if not factors:
        factors = leaderboard["factor"].dropna().astype(str).tolist()
    factors = [f for f in factors if f][:12]
    if not factors:
        return []
    out: list[str] = []
    for f in factors:
        out.append(f"DECAY3({f})")
        out.append(f"ZSCORE24({f})")
        out.append(f"SMA5({f})")
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            a, b = factors[i], factors[j]
            out.append(f"ADD({a},{b})")
            out.append(f"SUB({a},{b})")
            out.append(f"MUL({a},ZSCORE24({b}))")
            out.append(f"DIV({a},ADD(ABS({b}),1.0))")
            out.append(f"GATE({a},{b},NEG({b}))")
            if len(out) >= max_expressions * 2:
                break
        if len(out) >= max_expressions * 2:
            break
    seen: set[str] = set()
    dedup: list[str] = []
    for x in out:
        if x in seen:
            continue
        seen.add(x)
        dedup.append(x)
        if len(dedup) >= max_expressions:
            break
    return dedup


def _dedupe_canonical_expressions(expressions: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for expr in expressions:
        expr = str(expr).strip()
        if not expr:
            continue
        try:
            canon = canonicalize_expression(expr)
        except Exception:  # noqa: BLE001
            continue
        sig = expression_signature(canon)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(canon)
    return out


def _build_dsl_prompt(
    allowed_factors: list[str],
    candidate_factors: list[str],
    max_expressions: int,
    context_note: str | None = None,
) -> str:
    base = (
        "你是量化研究员。请基于给定候选因子生成可执行 DSL 因子表达式。"
        "必须只使用给定因子名，不允许新增变量。"
        "输出严格 JSON，不要解释。\n"
        "{\n"
        '  "expressions": [\n'
        '    {"name":"expr_001","expression":"DECAY3(ema_spread)"},\n'
        '    {"name":"expr_002","expression":"DIV(ema_12_slope,ADD(ABS(atr_norm_14),1.0))"}\n'
        "  ]\n"
        "}\n"
        "允许算子：ADD,SUB,MUL,DIV,MIN,MAX,NEG,ABS,SIGN,LOG1P,TANH,DELAY1,DELAY3,DECAY3,SMA5,SMA10,ZSCORE24,ZSCORE60,GATE。\n"
        f"要求：最多 {max_expressions} 条；表达式简洁；优先低换手、低回撤、跨币种一致。\n"
        f"优先候选因子: {candidate_factors}\n"
        f"可用因子全集: {allowed_factors}\n"
    )
    if context_note:
        base += f"上一轮反馈（用于改进）: {context_note}\n"
    return base


def _parse_dsl_expressions(raw_text: str, allowed_factors: set[str], max_expressions: int) -> list[str]:
    text = _strip_json_fence(raw_text)
    payload = json.loads(text)
    rows = payload.get("expressions", [])
    if not isinstance(rows, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in rows:
        if not isinstance(item, dict):
            continue
        expr = str(item.get("expression", "")).strip()
        if not expr:
            continue
        # 粗过滤：至少命中一个可用因子，避免无关文本。
        if not any((f in expr) for f in allowed_factors):
            continue
        try:
            canon = canonicalize_expression(expr)
        except Exception:  # noqa: BLE001
            continue
        sig = expression_signature(canon)
        if sig in seen:
            continue
        out.append(canon)
        seen.add(sig)
        if len(out) >= max_expressions:
            break
    return out


def _generate_llm_dsl_expressions(
    leaderboard: pd.DataFrame,
    candidates: pd.DataFrame,
    args: argparse.Namespace,
    context_note: str | None = None,
) -> tuple[list[str], str | None]:
    api_key = os.getenv(args.llm_key_env, "").strip()
    if not api_key:
        return [], f"missing_api_key_env:{args.llm_key_env}"
    try:
        from openai import OpenAI
    except ModuleNotFoundError:
        return [], "openai_sdk_not_installed"

    allowed_factors = leaderboard["factor"].dropna().astype(str).drop_duplicates().head(24).tolist()
    if not allowed_factors:
        return [], "no_factors_available"
    candidate_factors = candidates["factor"].dropna().astype(str).drop_duplicates().head(12).tolist()
    if not candidate_factors:
        candidate_factors = allowed_factors[:8]

    prompt = _build_dsl_prompt(
        allowed_factors=allowed_factors,
        candidate_factors=candidate_factors,
        max_expressions=args.llm_max_expressions,
        context_note=context_note,
    )

    def dedupe_models(models: list[str]) -> list[str]:
        seen: set[str] = set()
        return [m for m in models if m and not (m in seen or seen.add(m))]

    def _openai_client(base_url: str, endpoint_api_key: str):
        kwargs = {
            "base_url": base_url,
            "api_key": endpoint_api_key,
            "timeout": args.llm_timeout_sec,
            "max_retries": args.llm_max_retries,
        }
        if args.llm_no_env_proxy:
            try:
                import httpx

                kwargs["http_client"] = httpx.Client(trust_env=False, timeout=args.llm_timeout_sec)
            except Exception:
                pass
        return OpenAI(**kwargs)

    def try_endpoint(base_url: str, endpoint_api_key: str, model_chain: list[str], tag: str) -> tuple[list[str], list[str]]:
        client = _openai_client(base_url=base_url, endpoint_api_key=endpoint_api_key)
        errors: list[str] = []
        chain = dedupe_models(model_chain)
        for i, model_name in enumerate(chain):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    temperature=0.2,
                    max_tokens=1600,
                    messages=[
                        {"role": "system", "content": "你是谨慎的量化研究助手。只输出合法 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                expressions = _parse_dsl_expressions(
                    raw_text=content,
                    allowed_factors=set(allowed_factors),
                    max_expressions=args.llm_max_expressions,
                )
                if expressions:
                    return expressions, errors
                errors.append(f"{tag}:{model_name}:empty_or_invalid_json")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tag}:{model_name}:{type(exc).__name__}:{exc}")
                if i < len(chain) - 1:
                    time.sleep(1.2)
        return [], errors

    all_errors: list[str] = []
    primary_models = [args.llm_model, *[x.strip() for x in args.llm_fallback_models.split(",") if x.strip()]]
    expressions, errors = try_endpoint(args.llm_base_url, api_key, primary_models, "primary")
    all_errors.extend(errors)
    if expressions:
        return expressions, None

    if args.llm_fallback_base_url and args.llm_fallback_model and args.llm_fallback_key_env:
        fallback_key = os.getenv(args.llm_fallback_key_env, "").strip()
        if fallback_key:
            expressions, errors = try_endpoint(
                args.llm_fallback_base_url,
                fallback_key,
                [args.llm_fallback_model],
                "secondary",
            )
            all_errors.extend(errors)
            if expressions:
                return expressions, None
        else:
            all_errors.append(f"secondary:missing_api_key_env:{args.llm_fallback_key_env}")
    return [], "llm_request_failed_all_models:" + " | ".join(all_errors)


def _load_symbol_ohlcv(args: argparse.Namespace, symbol: str) -> pd.DataFrame:
    p = Path(args.data_dir).resolve() / f"{symbol}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"missing parquet: {p}")

    df = pd.read_parquet(p, columns=["ts", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime(df["ts"], unit="ms", utc=True, errors="coerce").dt.tz_convert(args.timezone)
    df = df.assign(timestamp=ts).dropna(subset=["timestamp"])

    start_ts = _parse_date(args.start_date, args.timezone)
    end_ts = _parse_date(args.end_date, args.timezone)

    if start_ts is not None:
        df = df[df["timestamp"] >= start_ts]
    if end_ts is not None:
        df = df[df["timestamp"] < (end_ts + pd.Timedelta(days=1))]
    if start_ts is None and end_ts is None and args.year > 0:
        df = df[df["timestamp"].dt.year == args.year]

    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")

    if args.timeframe_minutes > 1:
        df = (
            df.set_index("timestamp")
            .resample(f"{args.timeframe_minutes}min")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna(subset=["open", "high", "low", "close"])
            .reset_index()
        )

    if args.max_bars_per_symbol > 0 and len(df) > args.max_bars_per_symbol:
        df = df.tail(args.max_bars_per_symbol)

    df = df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    signal_path = _resolve_path(ROOT, args.external_signal_path) if args.external_signal_path else None
    signal = load_external_signal(str(signal_path) if signal_path is not None else None, timestamp_col="timestamp")
    if signal is not None and not signal.empty:
        signal = signal.copy()
        signal["timestamp"] = signal["timestamp"].dt.tz_convert(args.timezone)
        df = align_features(df, signal, timestamp_col="timestamp", allow_exact_matches=True)
    return df


def _llm_cfg(args: argparse.Namespace) -> LLMComboConfig:
    return LLMComboConfig(
        enabled=True,
        base_url=args.llm_base_url,
        model=args.llm_model,
        fallback_models=[x.strip() for x in args.llm_fallback_models.split(",") if x.strip()],
        api_key_env=args.llm_key_env,
        fallback_base_url=args.llm_fallback_base_url.strip() or None,
        fallback_model=args.llm_fallback_model.strip() or None,
        fallback_api_key_env=args.llm_fallback_key_env.strip() or None,
        max_combos=args.llm_max_combos,
        top_factor_pool=24,
        temperature=0.2,
        timeout_sec=args.llm_timeout_sec,
        max_retries=args.llm_max_retries,
        combo_zscore_window=args.combo_zscore_window,
        disable_env_proxy=bool(args.llm_no_env_proxy),
    )


def _factor_cols(df: pd.DataFrame, target_col: str) -> list[str]:
    ignored = {"timestamp", "open", "high", "low", "close", "volume", target_col}
    return [c for c in df.columns if c not in ignored]


def _resolve_path(root: Path, path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = (root / p).resolve()
    return p


def _read_memory_records(memory_file: Path, lookback_runs: int) -> list[dict]:
    if not memory_file.exists():
        return []
    rows: list[dict] = []
    for line in memory_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if lookback_runs > 0:
        rows = rows[-lookback_runs:]
    return rows


def _build_memory_note(
    memory_file: Path,
    symbols: list[str],
    timeframe_minutes: int,
    horizon_bars: int,
    lookback_runs: int,
) -> str | None:
    rows = _read_memory_records(memory_file, lookback_runs)
    if not rows:
        return None

    scoped = []
    for r in rows:
        if r.get("timeframe_minutes") != timeframe_minutes:
            continue
        if r.get("horizon_bars") != horizon_bars:
            continue
        rs = sorted([str(x) for x in r.get("symbols", [])])
        if rs != sorted(symbols):
            continue
        scoped.append(r)

    if not scoped:
        return None

    tested = sum(int(x.get("tested", 0)) for x in scoped)
    passed = sum(int(x.get("passed", 0)) for x in scoped)
    pass_rate = float(passed / max(tested, 1))

    reason_counts: dict[str, int] = {}
    style_counts: dict[str, int] = {}
    top_names: dict[str, int] = {}
    for r in scoped:
        for k, v in (r.get("reason_counts") or {}).items():
            reason_counts[str(k)] = reason_counts.get(str(k), 0) + int(v)
        for k, v in (r.get("style_counts") or {}).items():
            style_counts[str(k)] = style_counts.get(str(k), 0) + int(v)
        for item in (r.get("top_pass") or []):
            n = str(item.get("proposal_name") or item.get("name") or "")
            if n:
                top_names[n] = top_names.get(n, 0) + 1

    reason_top = sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)[:6]
    style_top = sorted(style_counts.items(), key=lambda x: x[1], reverse=True)[:4]
    names_top = sorted(top_names.items(), key=lambda x: x[1], reverse=True)[:6]

    payload = {
        "lookback_runs": len(scoped),
        "tested_sum": tested,
        "passed_sum": passed,
        "pass_rate": round(pass_rate, 6),
        "reason_top": reason_top,
        "style_top": style_top,
        "repeat_top_strategy_names": names_top,
    }
    return "历史记忆摘要（同市场/同周期）: " + json.dumps(payload, ensure_ascii=False)


def _build_vector_query_text(
    symbols: list[str],
    timeframe_minutes: int,
    horizon_bars: int,
    leaderboard: pd.DataFrame,
    candidates: pd.DataFrame,
    feedback_note: str | None,
    policy: dict | None,
) -> str:
    top_factors = leaderboard["factor"].dropna().astype(str).head(6).tolist() if "factor" in leaderboard.columns else []
    cand_factors = candidates["factor"].dropna().astype(str).head(6).tolist() if "factor" in candidates.columns else []
    policy_txt = json.dumps(policy or {}, ensure_ascii=False)
    feedback_txt = (feedback_note or "")[:2000]
    scope_txt = f"symbols={','.join(sorted(symbols))};tf={int(timeframe_minutes)};h={int(horizon_bars)}"
    return (
        f"{scope_txt} "
        f"top_factors={','.join(top_factors)} "
        f"candidate_factors={','.join(cand_factors)} "
        f"policy={policy_txt} "
        f"feedback={feedback_txt}"
    )


def _append_memory_record(
    memory_file: Path,
    args: argparse.Namespace,
    out_dir: Path,
    final_df: pd.DataFrame,
) -> dict:
    memory_file.parent.mkdir(parents=True, exist_ok=True)
    tested = int(len(final_df))
    passed_df = final_df[final_df["pass_gate"] == True].copy() if tested else pd.DataFrame()  # noqa: E712
    reason_counts = final_df["reason"].value_counts().to_dict() if tested else {}
    style_counts = final_df["style"].value_counts().to_dict() if tested and "style" in final_df.columns else {}
    top_pass = []
    if len(passed_df):
        top = passed_df.sort_values(["sharpe", "total_return"], ascending=[False, False]).head(8)
        for _, r in top.iterrows():
            top_pass.append(
                {
                    "name": str(r.get("name", "")),
                    "proposal_name": str(r.get("proposal_name", "")),
                    "symbol": str(r.get("symbol", "")),
                    "style": str(r.get("style", "")),
                    "total_return": float(r.get("total_return", 0.0)),
                    "sharpe": float(r.get("sharpe", 0.0)),
                    "turnover": float(r.get("turnover", 0.0)),
                }
            )

    rec = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "output_dir": str(out_dir),
        "symbols": [x.strip().upper() for x in args.symbols.split(",") if x.strip()],
        "timeframe_minutes": args.timeframe_minutes,
        "horizon_bars": args.horizon_bars,
        "tested": tested,
        "passed": int(len(passed_df)),
        "pass_rate": float(len(passed_df) / max(tested, 1)),
        "reason_counts": {str(k): int(v) for k, v in reason_counts.items()},
        "style_counts": {str(k): int(v) for k, v in style_counts.items()},
        "top_pass": top_pass,
    }
    with memory_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def _update_paper_whitelist(
    whitelist_file: Path,
    out_dir: Path,
    final_df: pd.DataFrame,
    top_n: int,
) -> None:
    if final_df.empty:
        return
    passed = final_df[final_df["pass_gate"] == True].copy()  # noqa: E712
    if passed.empty:
        return
    passed = passed.sort_values(["sharpe", "total_return"], ascending=[False, False]).head(max(top_n, 1)).copy()
    passed["updated_at_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    passed["source_output_dir"] = str(out_dir)
    for c in ["proposal_name", "legs", "entry_z", "exit_z", "hold_bars", "symbol", "style", "name"]:
        if c not in passed.columns:
            passed[c] = ""
    cols = [
        "updated_at_utc",
        "source_output_dir",
        "name",
        "proposal_name",
        "symbol",
        "style",
        "entry_z",
        "exit_z",
        "hold_bars",
        "legs",
        "total_return",
        "sharpe",
        "max_drawdown",
        "turnover",
        "trades",
        "reason",
    ]
    out = passed[cols].copy()
    whitelist_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(whitelist_file, index=False)


def _split_train_test(
    df: pd.DataFrame,
    ratio: float,
    min_train_bars: int,
    min_test_bars: int,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if ratio <= 0 or ratio >= 1:
        return df, None
    cut = int(len(df) * ratio)
    if cut < min_train_bars or (len(df) - cut) < min_test_bars:
        return df, None
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def _backtest_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    specs: list[StrategySpec],
    target_col: str,
    bt_cfg: BacktestConfig,
    val_cfg: ValidationConfig,
    oos_required: bool,
) -> pd.DataFrame:
    train = backtest_many(
        df=train_df,
        specs=specs,
        target_col=target_col,
        bt_cfg=bt_cfg,
        val_cfg=val_cfg,
    )
    test = backtest_many(
        df=test_df,
        specs=specs,
        target_col=target_col,
        bt_cfg=bt_cfg,
        val_cfg=val_cfg,
    )
    if test.empty:
        return test

    metric_cols = ["total_return", "sharpe", "max_drawdown", "trades", "turnover", "pass_gate", "reason"]
    test = test.rename(columns={c: f"{c}_test" for c in metric_cols})
    train = train.rename(columns={c: f"{c}_train" for c in metric_cols})
    train = train.drop(columns=[c for c in ["factor", "style"] if c in train.columns])

    merged = test.merge(train, on="name", how="left")
    for c in ["total_return", "sharpe", "max_drawdown", "trades", "turnover"]:
        merged[c] = merged[f"{c}_test"]

    merged["pass_gate_test"] = merged["pass_gate_test"].fillna(False)
    merged["pass_gate_train"] = merged.get("pass_gate_train", False)
    merged["pass_gate_train"] = merged["pass_gate_train"].fillna(False)

    if oos_required:
        merged["pass_gate"] = merged["pass_gate_test"] & merged["pass_gate_train"]
        merged["reason"] = merged["reason_test"]
        merged.loc[~merged["pass_gate_test"], "reason"] = "oos_" + merged["reason_test"].astype(str)
        merged.loc[merged["pass_gate_test"] & ~merged["pass_gate_train"], "reason"] = (
            "train_" + merged["reason_train"].astype(str)
        )
    else:
        merged["pass_gate"] = merged["pass_gate_test"]
        merged["reason"] = merged["reason_test"]
        merged.loc[~merged["pass_gate_test"], "reason"] = "oos_" + merged["reason_test"].astype(str)

    return merged


def _walk_forward_slices(
    df: pd.DataFrame,
    train_ratio: float,
    min_train_bars: int,
    min_test_bars: int,
    splits: int,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    if splits <= 1:
        train_df, test_df = _split_train_test(df, train_ratio, min_train_bars, min_test_bars)
        if test_df is None:
            return []
        return [(train_df, test_df)]

    total = len(df)
    if total < (min_train_bars + min_test_bars):
        return []
    initial_train_end = int(total * train_ratio)
    if initial_train_end < min_train_bars:
        return []
    remain = total - initial_train_end
    if remain < min_test_bars * splits:
        return []
    chunk = remain // splits
    if chunk < min_test_bars:
        return []

    windows: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    train_end = initial_train_end
    for i in range(splits):
        test_start = train_end
        test_end = test_start + chunk if i < splits - 1 else total
        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()
        if len(train_df) < min_train_bars or len(test_df) < min_test_bars:
            continue
        windows.append((train_df, test_df))
        train_end = test_end
    return windows


def _backtest_walk_forward(
    df: pd.DataFrame,
    specs: list[StrategySpec],
    target_col: str,
    bt_cfg: BacktestConfig,
    val_cfg: ValidationConfig,
    train_ratio: float,
    min_train_bars: int,
    min_test_bars: int,
    splits: int,
    oos_required: bool,
) -> pd.DataFrame:
    windows = _walk_forward_slices(
        df=df,
        train_ratio=train_ratio,
        min_train_bars=min_train_bars,
        min_test_bars=min_test_bars,
        splits=splits,
    )
    if not windows:
        return pd.DataFrame()

    per_win: list[pd.DataFrame] = []
    for idx, (train_df, test_df) in enumerate(windows, start=1):
        win_df = _backtest_train_test(
            train_df=train_df,
            test_df=test_df,
            specs=specs,
            target_col=target_col,
            bt_cfg=bt_cfg,
            val_cfg=val_cfg,
            oos_required=False,
        )
        if win_df.empty:
            continue
        win_df["wf_split"] = idx
        per_win.append(win_df)
    if not per_win:
        return pd.DataFrame()

    full = pd.concat(per_win, ignore_index=True)
    rows = []
    for name, g in full.groupby("name", as_index=False):
        g2 = g.copy()
        split_n = int(len(g2))
        pass_ratio = float((g2["pass_gate_test"] == True).mean())  # noqa: E712
        reason_counts = g2["reason_test"].astype(str).value_counts().to_dict()
        fail_reason = next(iter(reason_counts.keys()), "unknown")
        rows.append(
            {
                "name": name,
                "factor": str(g2["factor"].iloc[0]),
                "style": str(g2["style"].iloc[0]),
                "total_return": float(pd.to_numeric(g2["total_return"], errors="coerce").mean()),
                "sharpe": float(pd.to_numeric(g2["sharpe"], errors="coerce").mean()),
                "max_drawdown": float(pd.to_numeric(g2["max_drawdown"], errors="coerce").min()),
                "trades": int(pd.to_numeric(g2["trades"], errors="coerce").sum()),
                "turnover": float(pd.to_numeric(g2["turnover"], errors="coerce").mean()),
                "total_return_train": float(pd.to_numeric(g2["total_return_train"], errors="coerce").mean()),
                "sharpe_train": float(pd.to_numeric(g2["sharpe_train"], errors="coerce").mean()),
                "max_drawdown_train": float(pd.to_numeric(g2["max_drawdown_train"], errors="coerce").min()),
                "trades_train": int(pd.to_numeric(g2["trades_train"], errors="coerce").sum()),
                "turnover_train": float(pd.to_numeric(g2["turnover_train"], errors="coerce").mean()),
                "pass_gate_test": bool(pass_ratio >= 1.0 if oos_required else pass_ratio >= 0.5),
                "pass_gate_train": bool((g2["pass_gate_train"] == True).mean() >= (1.0 if oos_required else 0.5)),  # noqa: E712
                "wf_splits_used": split_n,
                "wf_pass_ratio": pass_ratio,
                "reason_test": "wf_" + fail_reason,
                "reason_train": "wf_train_check",
            }
        )
    if not rows:
        return pd.DataFrame()
    agg = pd.DataFrame(rows)
    agg["pass_gate"] = agg["pass_gate_test"] & agg["pass_gate_train"] if oos_required else agg["pass_gate_test"]
    agg["reason"] = "pass"
    agg.loc[~agg["pass_gate_test"], "reason"] = agg["reason_test"]
    agg.loc[agg["pass_gate_test"] & ~agg["pass_gate_train"], "reason"] = agg["reason_train"]
    return agg


def _run_backtest_with_validation(
    frame: pd.DataFrame,
    specs: list[StrategySpec],
    target_col: str,
    args: argparse.Namespace,
    bt_cfg: BacktestConfig,
    val_cfg: ValidationConfig,
) -> pd.DataFrame:
    if args.walk_forward_splits > 1:
        bt = _backtest_walk_forward(
            df=frame,
            specs=specs,
            target_col=target_col,
            bt_cfg=bt_cfg,
            val_cfg=val_cfg,
            train_ratio=args.train_ratio,
            min_train_bars=args.min_train_bars,
            min_test_bars=args.min_test_bars,
            splits=args.walk_forward_splits,
            oos_required=args.oos_required,
        )
    else:
        train_df, test_df = _split_train_test(
            frame,
            ratio=args.train_ratio,
            min_train_bars=args.min_train_bars,
            min_test_bars=args.min_test_bars,
        )
        if test_df is None:
            bt = backtest_many(
                df=train_df,
                specs=specs,
                target_col=target_col,
                bt_cfg=bt_cfg,
                val_cfg=val_cfg,
            )
        else:
            bt = _backtest_train_test(
                train_df=train_df,
                test_df=test_df,
                specs=specs,
                target_col=target_col,
                bt_cfg=bt_cfg,
                val_cfg=val_cfg,
                oos_required=args.oos_required,
            )
    if bt.empty:
        return bt
    if "wf_splits_used" not in bt.columns:
        bt["wf_splits_used"] = 1
    if "wf_pass_ratio" not in bt.columns:
        bt["wf_pass_ratio"] = 1.0 if args.oos_required else 0.5
    return bt


def _pick_best_direction(round_all_df: pd.DataFrame) -> pd.DataFrame:
    if round_all_df.empty:
        return round_all_df
    sorted_df = round_all_df.sort_values(
        ["pass_gate", "sharpe", "total_return"],
        ascending=[False, False, False],
    )
    best = (
        sorted_df.groupby(["round", "symbol", "combo_key"], as_index=False)
        .first()
        .sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return best


def _q(series: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"p10": None, "p50": None, "p90": None}
    return {
        "p10": round(float(s.quantile(0.1)), 6),
        "p50": round(float(s.quantile(0.5)), 6),
        "p90": round(float(s.quantile(0.9)), 6),
    }


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return t


def _sanitize_policy(raw: dict, args: argparse.Namespace) -> dict:
    if not isinstance(raw, dict):
        return {}
    out: dict = {}

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    def take_float(key, lo, hi):
        if key in raw:
            try:
                out[key] = clamp(float(raw[key]), lo, hi)
            except (TypeError, ValueError):
                pass

    def take_int(key, lo, hi):
        if key in raw:
            try:
                out[key] = int(clamp(int(raw[key]), lo, hi))
            except (TypeError, ValueError):
                pass

    take_float("min_entry_z", 0.2, 5.0)
    take_float("max_entry_z", 0.3, 6.0)
    take_float("max_exit_z", 0.05, 2.0)
    take_float("max_exit_entry_ratio", 0.1, 0.9)
    take_float("hold_min_multiplier", 0.5, 20.0)
    take_float("hold_max_multiplier", 0.8, 30.0)
    take_float("max_turnover", 0.001, 0.5)
    take_float("min_sharpe", -1.0, 5.0)
    take_float("max_drawdown", 0.05, 0.9)
    take_float("min_total_return", -0.5, 1.0)
    take_int("min_trades", 1, 1000000)

    if "entry_z_range" in raw and isinstance(raw["entry_z_range"], (list, tuple)) and len(raw["entry_z_range"]) == 2:
        try:
            out["entry_z_range"] = [float(raw["entry_z_range"][0]), float(raw["entry_z_range"][1])]
        except (TypeError, ValueError):
            pass
    if "hold_bars_range" in raw and isinstance(raw["hold_bars_range"], (list, tuple)) and len(raw["hold_bars_range"]) == 2:
        try:
            out["hold_bars_range"] = [int(raw["hold_bars_range"][0]), int(raw["hold_bars_range"][1])]
        except (TypeError, ValueError):
            pass
    if "preferred_styles" in raw and isinstance(raw["preferred_styles"], list):
        styles = [str(x) for x in raw["preferred_styles"] if str(x) in {"trend_follow", "mean_revert"}]
        if styles:
            out["preferred_styles"] = styles

    if "max_entry_z" in out and "min_entry_z" in out and out["max_entry_z"] < out["min_entry_z"]:
        out["max_entry_z"] = out["min_entry_z"]
    return out


def _policy_scope(args: argparse.Namespace) -> dict:
    return {
        "symbols": sorted([x.strip().upper() for x in args.symbols.split(",") if x.strip()]),
        "timeframe_minutes": int(args.timeframe_minutes),
        "horizon_bars": int(args.horizon_bars),
        "proposal_mode": str(args.proposal_mode),
    }


def _policy_scope_matches(a: dict, b: dict) -> bool:
    try:
        return (
            sorted([str(x).upper() for x in a.get("symbols", [])]) == sorted([str(x).upper() for x in b.get("symbols", [])])
            and int(a.get("timeframe_minutes", -1)) == int(b.get("timeframe_minutes", -2))
            and int(a.get("horizon_bars", -1)) == int(b.get("horizon_bars", -2))
        )
    except Exception:  # noqa: BLE001
        return False


def _load_search_policy_file(path: Path, args: argparse.Namespace) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(payload, dict):
        return {}
    scope = payload.get("scope")
    if isinstance(scope, dict) and not _policy_scope_matches(scope, _policy_scope(args)):
        return {}
    raw_policy = payload.get("policy") if isinstance(payload.get("policy"), dict) else payload
    return _sanitize_policy(raw_policy, args)


def _save_search_policy_file(
    path: Path,
    args: argparse.Namespace,
    policy: dict,
    source: str,
    round_idx: int,
    feedback_note: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": _policy_scope(args),
        "round": int(round_idx),
        "source": source,
        "policy": policy,
    }
    if feedback_note:
        payload["feedback_note"] = feedback_note[:4000]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _merge_policies(base_policy: dict | None, extra_policy: dict | None, args: argparse.Namespace) -> dict:
    merged: dict = {}
    if isinstance(base_policy, dict):
        merged.update(base_policy)
    if isinstance(extra_policy, dict):
        merged.update(extra_policy)
    return _sanitize_policy(merged, args)


def _auto_director_suggest(
    round_selected_df: pd.DataFrame,
    round_all_df: pd.DataFrame,
    args: argparse.Namespace,
    current_policy: dict | None = None,
) -> tuple[dict, str | None]:
    base_policy = _sanitize_policy(dict(current_policy or {}), args) if current_policy else {}
    eff = _effective_constraints(args, base_policy)
    hold_min_mult = float(base_policy.get("hold_min_multiplier", args.hold_min_multiplier)) if base_policy else float(args.hold_min_multiplier)
    hold_max_mult = float(base_policy.get("hold_max_multiplier", args.hold_max_multiplier)) if base_policy else float(args.hold_max_multiplier)

    def _clamp_float(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    def _clamp_int(v: float, lo: int, hi: int) -> int:
        return int(max(lo, min(hi, int(round(v)))))

    def _q(series: pd.Series, q: float, default: float) -> float:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return default
        try:
            return float(s.quantile(q))
        except Exception:  # noqa: BLE001
            return default

    policy = dict(base_policy)
    if round_selected_df.empty:
        return _sanitize_policy(policy, args), "auto_director:no_selected_rows"

    pass_df = round_selected_df[round_selected_df["pass_gate"] == True].copy()  # noqa: E712
    fail_df = round_selected_df[round_selected_df["pass_gate"] != True].copy()  # noqa: E712
    total = max(len(round_selected_df), 1)
    pass_rate = float(len(pass_df) / total)
    fail_counts = {str(k): int(v) for k, v in fail_df["reason"].value_counts().to_dict().items()}

    # 当有赢家时，围绕赢家的参数分布收缩搜索空间。
    if not pass_df.empty:
        top = pass_df.sort_values(["sharpe", "total_return"], ascending=[False, False]).head(
            max(4, int(args.feedback_top_k))
        )
        if "entry_z" in top.columns:
            entry_lo = _q(top["entry_z"], 0.25, eff["min_entry_z"])
            entry_hi = _q(top["entry_z"], 0.75, eff["max_entry_z"])
            pad = max(0.05, 0.1 * max(entry_lo, entry_hi, 1.0))
            policy["min_entry_z"] = _clamp_float(entry_lo - pad, 0.2, 6.0)
            policy["max_entry_z"] = _clamp_float(max(entry_hi + pad, policy["min_entry_z"]), policy["min_entry_z"], 6.0)
        if "exit_z" in top.columns:
            exit_hi = _q(top["exit_z"], 0.75, eff["max_exit_z"])
            policy["max_exit_z"] = _clamp_float(min(eff["max_exit_z"], max(0.05, exit_hi * 1.25)), 0.05, 2.0)
            if "entry_z" in top.columns:
                entry_med = max(_q(top["entry_z"], 0.5, eff["max_entry_z"]), 0.05)
                exit_entry_ratio = _q(top["exit_z"] / pd.to_numeric(top["entry_z"], errors="coerce").replace(0.0, np.nan), 0.75, eff["max_exit_entry_ratio"])
                policy["max_exit_entry_ratio"] = _clamp_float(
                    min(eff["max_exit_entry_ratio"], max(0.1, min(exit_entry_ratio * 1.15, 0.9))),
                    0.1,
                    0.9,
                )
                if policy["max_exit_z"] > entry_med * policy["max_exit_entry_ratio"]:
                    policy["max_exit_z"] = _clamp_float(entry_med * policy["max_exit_entry_ratio"], 0.05, 2.0)
        if "hold_bars" in top.columns:
            hold_lo = max(2, _clamp_int(_q(top["hold_bars"], 0.25, eff["hold_min"]), 2, 10_000))
            hold_hi = max(hold_lo, _clamp_int(_q(top["hold_bars"], 0.75, eff["hold_max"]), hold_lo, 10_000))
            policy["hold_min_multiplier"] = _clamp_float(
                min(hold_min_mult, max(0.5, hold_lo / max(float(args.horizon_bars), 1.0))),
                0.5,
                30.0,
            )
            policy["hold_max_multiplier"] = _clamp_float(
                max(policy.get("hold_min_multiplier", hold_min_mult), hold_hi / max(float(args.horizon_bars), 1.0)),
                policy.get("hold_min_multiplier", hold_min_mult),
                30.0,
            )
        if "turnover" in top.columns:
            turnover_cap = _q(top["turnover"], 0.75, eff["max_turnover"])
            policy["max_turnover"] = _clamp_float(min(eff["max_turnover"], max(0.001, turnover_cap * 1.15)), 0.001, 0.5)
        if "sharpe" in top.columns:
            sharpe_med = _q(top["sharpe"], 0.5, eff["min_sharpe"])
            if sharpe_med > 0:
                policy["min_sharpe"] = _clamp_float(
                    max(eff["min_sharpe"], min(sharpe_med * 0.35, eff["min_sharpe"] + 0.5)),
                    -1.0,
                    5.0,
                )
        if "max_drawdown" in top.columns:
            mdd_abs = abs(_q(top["max_drawdown"], 0.75, -abs(eff["max_drawdown"])))
            if np.isfinite(mdd_abs) and mdd_abs > 0:
                policy["max_drawdown"] = _clamp_float(min(eff["max_drawdown"], max(0.08, mdd_abs * 1.25)), 0.05, 0.9)
        if "style" in top.columns:
            styles = [str(x) for x in top["style"].value_counts().index.tolist() if str(x) in {"trend_follow", "mean_revert"}]
            if styles:
                policy["preferred_styles"] = styles[:2]
    else:
        # 没有通过样本时，按失败原因微调搜索宽度。
        turnover_fail = fail_counts.get("turnover_too_high", 0)
        trade_fail = fail_counts.get("insufficient_trades", 0)
        sharpe_fail = fail_counts.get("sharpe_below_threshold", 0)
        dd_fail = fail_counts.get("drawdown_too_large", 0)
        total_fail = max(len(fail_df), 1)

        if turnover_fail / total_fail >= 0.35:
            policy["min_entry_z"] = _clamp_float(eff["min_entry_z"] + 0.15, 0.2, 6.0)
            policy["max_entry_z"] = _clamp_float(max(policy["min_entry_z"], eff["max_entry_z"] + 0.15), policy["min_entry_z"], 6.0)
            policy["hold_min_multiplier"] = _clamp_float(hold_min_mult + 0.4, 0.5, 30.0)
            policy["hold_max_multiplier"] = _clamp_float(max(policy["hold_min_multiplier"], hold_max_mult + 0.6), policy["hold_min_multiplier"], 30.0)
            policy["max_exit_z"] = _clamp_float(max(0.05, eff["max_exit_z"] * 0.9), 0.05, 2.0)
            policy["max_exit_entry_ratio"] = _clamp_float(max(0.1, eff["max_exit_entry_ratio"] * 0.9), 0.1, 0.9)
            policy["max_turnover"] = _clamp_float(max(0.001, eff["max_turnover"] * 0.8), 0.001, 0.5)
        elif trade_fail / total_fail >= 0.35:
            policy["min_entry_z"] = _clamp_float(max(0.2, eff["min_entry_z"] - 0.1), 0.2, 6.0)
            policy["max_entry_z"] = _clamp_float(max(policy["min_entry_z"], eff["max_entry_z"] - 0.05), policy["min_entry_z"], 6.0)
            policy["hold_min_multiplier"] = _clamp_float(max(0.5, hold_min_mult - 0.15), 0.5, 30.0)
            policy["hold_max_multiplier"] = _clamp_float(max(policy["hold_min_multiplier"], hold_max_mult - 0.15), policy["hold_min_multiplier"], 30.0)
            policy["max_turnover"] = _clamp_float(min(0.5, eff["max_turnover"] * 1.1), 0.001, 0.5)
        if sharpe_fail / total_fail >= 0.35 and pass_df.empty:
            policy["min_sharpe"] = _clamp_float(max(-0.2, eff["min_sharpe"] * 0.85), -1.0, 5.0)
        if dd_fail / total_fail >= 0.25:
            policy["hold_min_multiplier"] = _clamp_float(hold_min_mult + 0.15, 0.5, 30.0)
            policy["hold_max_multiplier"] = _clamp_float(max(policy["hold_min_multiplier"], hold_max_mult + 0.25), policy["hold_min_multiplier"], 30.0)

    if "max_entry_z" in policy and "min_entry_z" in policy and policy["max_entry_z"] < policy["min_entry_z"]:
        policy["max_entry_z"] = policy["min_entry_z"]
    if "hold_max_multiplier" in policy and "hold_min_multiplier" in policy and policy["hold_max_multiplier"] < policy["hold_min_multiplier"]:
        policy["hold_max_multiplier"] = policy["hold_min_multiplier"]

    return _sanitize_policy(policy, args), (
        "auto_director:pass=" + str(len(pass_df)) + "/total=" + str(total) + f" fail={fail_counts}" if fail_counts else None
    )


def _director_prompt(feedback: str, args: argparse.Namespace) -> str:
    return (
        "你是量化研究调度官。基于上一轮结构化反馈，输出下一轮约束调整。"
        "只输出 JSON，不要解释。允许的字段如下：\n"
        "{\n"
        '  "min_entry_z": 1.6,\n'
        '  "max_entry_z": 2.8,\n'
        '  "max_exit_z": 0.6,\n'
        '  "max_exit_entry_ratio": 0.45,\n'
        '  "hold_min_multiplier": 1.5,\n'
        '  "hold_max_multiplier": 6.0,\n'
        '  "max_turnover": 0.03,\n'
        '  "min_sharpe": 0.05,\n'
        '  "max_drawdown": 0.40,\n'
        '  "min_total_return": 0.0,\n'
        '  "min_trades": 5,\n'
        '  "preferred_styles": ["trend_follow","mean_revert"]\n'
        "}\n"
        "注意：优先降低换手、控制回撤，并保持跨币种一致性。"
        f"当前时间周期={args.timeframe_minutes}min, horizon={args.horizon_bars}。\n"
        f"上一轮反馈: {feedback}\n"
    )


def _llm_director_suggest(
    llm_cfg: LLMComboConfig,
    args: argparse.Namespace,
    feedback_note: str,
    current_policy: dict | None = None,
) -> tuple[dict, str | None]:
    api_key = os.getenv(llm_cfg.api_key_env, "").strip()
    if not api_key:
        return {}, f"missing_api_key_env:{llm_cfg.api_key_env}"
    try:
        from openai import OpenAI
    except ModuleNotFoundError:
        return {}, "openai_sdk_not_installed"

    prompt = _director_prompt(feedback_note, args)
    if current_policy:
        prompt += "当前自动策略（请在此基础上修正，不要无视）：\n" + json.dumps(current_policy, ensure_ascii=False) + "\n"

    def dedupe_models(models: list[str]) -> list[str]:
        seen: set[str] = set()
        return [m for m in models if m and not (m in seen or seen.add(m))]

    def try_endpoint(base_url: str, endpoint_api_key: str, model_chain: list[str], tag: str) -> tuple[dict, list[str]]:
        kwargs = {
            "base_url": base_url,
            "api_key": endpoint_api_key,
            "timeout": llm_cfg.timeout_sec,
            "max_retries": llm_cfg.max_retries,
        }
        if llm_cfg.disable_env_proxy:
            try:
                import httpx

                kwargs["http_client"] = httpx.Client(trust_env=False, timeout=llm_cfg.timeout_sec)
            except Exception:
                pass
        client = OpenAI(**kwargs)
        errors: list[str] = []
        chain = dedupe_models(model_chain)
        for i, model_name in enumerate(chain):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    temperature=0.1,
                    max_tokens=800,
                    messages=[
                        {"role": "system", "content": "你是谨慎的量化调度官，只输出合法 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                payload = json.loads(_strip_json_fence(content))
                return _sanitize_policy(payload, args), errors
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{tag}:{model_name}:{type(exc).__name__}:{exc}")
                if i < len(chain) - 1:
                    time.sleep(1.2)
        return {}, errors

    all_errors: list[str] = []
    primary_models = [llm_cfg.model, *llm_cfg.fallback_models]
    policy, errs = try_endpoint(llm_cfg.base_url, api_key, primary_models, "primary")
    all_errors.extend(errs)
    if policy:
        return policy, None

    if llm_cfg.fallback_base_url and llm_cfg.fallback_model and llm_cfg.fallback_api_key_env:
        fallback_key = os.getenv(llm_cfg.fallback_api_key_env, "").strip()
        if fallback_key:
            policy, errs = try_endpoint(
                llm_cfg.fallback_base_url,
                fallback_key,
                [llm_cfg.fallback_model],
                "secondary",
            )
            all_errors.extend(errs)
            if policy:
                return policy, None
        else:
            all_errors.append(f"secondary:missing_api_key_env:{llm_cfg.fallback_api_key_env}")

    return {}, "llm_director_failed:" + " | ".join(all_errors)


def _round_feedback(
    round_selected_df: pd.DataFrame,
    round_all_df: pd.DataFrame,
    args: argparse.Namespace,
    policy: dict | None = None,
) -> str:
    if round_selected_df.empty:
        return _constraint_hint(args, policy)

    fail_df = round_selected_df[round_selected_df["pass_gate"] != True]  # noqa: E712
    pass_df = round_selected_df[round_selected_df["pass_gate"] == True]  # noqa: E712
    fail_counts = {str(k): int(v) for k, v in fail_df["reason"].value_counts().to_dict().items()}

    style_win = {}
    if not round_all_df.empty and "style" in round_all_df.columns:
        style_win = {
            str(k): int(v)
            for k, v in round_selected_df["style"].value_counts().to_dict().items()
        }

    top = (
        round_selected_df.sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False])
        .head(max(args.feedback_top_k, 1))
        .copy()
    )
    top_rows = []
    for _, r in top.iterrows():
        top_rows.append(
            {
                "name": str(r.get("proposal_name", r.get("name", ""))),
                "symbol": str(r.get("symbol", "")),
                "style": str(r.get("style", "")),
                "return": round(float(r.get("total_return", 0.0)), 6),
                "sharpe": round(float(r.get("sharpe", 0.0)), 6),
                "max_drawdown": round(float(r.get("max_drawdown", 0.0)), 6),
                "turnover": round(float(r.get("turnover", 0.0)), 6),
                "trades": int(r.get("trades", 0)),
                "reason": str(r.get("reason", "")),
            }
        )

    symbol_stats = (
        round_selected_df.groupby("symbol", as_index=False)
        .agg(
            tested=("name", "count"),
            passed=("pass_gate", lambda x: int((x == True).sum())),  # noqa: E712
            return_median=("total_return", "median"),
            sharpe_median=("sharpe", "median"),
            turnover_median=("turnover", "median"),
            mdd_median=("max_drawdown", "median"),
        )
        .sort_values(["passed", "sharpe_median"], ascending=[False, False])
    )
    symbol_rows = []
    for _, r in symbol_stats.iterrows():
        symbol_rows.append(
            {
                "symbol": str(r["symbol"]),
                "tested": int(r["tested"]),
                "passed": int(r["passed"]),
                "return_median": round(float(r["return_median"]), 6),
                "sharpe_median": round(float(r["sharpe_median"]), 6),
                "turnover_median": round(float(r["turnover_median"]), 6),
                "mdd_median": round(float(r["mdd_median"]), 6),
            }
        )

    guidance = []
    if fail_counts.get("turnover_too_high", 0) > 0:
        guidance.append("换手过高占比大：提高 entry_z，降低 exit_z，适当增大 hold_bars。")
    if fail_counts.get("total_return_below_threshold", 0) > 0:
        guidance.append("收益不足占比大：减少互相抵消腿，提升主导腿权重，避免弱预测因子拼接。")
    if fail_counts.get("drawdown_too_large", 0) > 0:
        guidance.append("回撤过大占比大：降低同向暴露，减少高波动因子权重。")
    if fail_counts.get("insufficient_trades", 0) > 0:
        guidance.append("交易次数不足：在不突破换手上限前提下适度降低 entry_z。")
    if not guidance:
        guidance.append("优先放大通过组合的结构特征，保持低换手并增强跨币种一致性。")

    payload = {
        "round_summary": {
            "tested": int(len(round_selected_df)),
            "passed": int(len(pass_df)),
            "pass_rate": round(float(len(pass_df) / max(len(round_selected_df), 1)), 6),
            "style_winners": style_win,
            "fail_reason_counts": fail_counts,
        },
        "metric_distribution": {
            "total_return": _q(round_selected_df["total_return"]),
            "sharpe": _q(round_selected_df["sharpe"]),
            "turnover": _q(round_selected_df["turnover"]),
            "max_drawdown": _q(round_selected_df["max_drawdown"]),
            "trades": _q(round_selected_df["trades"]),
        },
        "symbol_stats": symbol_rows,
        "top_strategies": top_rows,
        "guidance": guidance,
    }

    if "total_return_train" in round_selected_df.columns:
        payload["train_metric_distribution"] = {
            "total_return": _q(round_selected_df["total_return_train"]),
            "sharpe": _q(round_selected_df["sharpe_train"]),
            "turnover": _q(round_selected_df["turnover_train"]),
            "max_drawdown": _q(round_selected_df["max_drawdown_train"]),
            "trades": _q(round_selected_df["trades_train"]),
        }

    return _constraint_hint(args, policy) + "\n上一轮结构化反馈: " + json.dumps(payload, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    if not symbols:
        raise SystemExit("--symbols 不能为空")

    target_col = f"forward_return_{args.horizon_bars}"
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()
    out_dir = out_root / f"react_autopilot_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    memory_file = _resolve_path(ROOT, args.memory_file)
    vector_memory_db = _resolve_path(ROOT, args.vector_memory_db)
    whitelist_file = _resolve_path(ROOT, args.paper_whitelist_file)
    strategy_memory_file = _resolve_path(ROOT, args.strategy_memory_file)

    print("[A] 加载用户指定范围数据并构建基础因子...")
    symbol_frames: dict[str, pd.DataFrame] = {}
    per_symbol_scores = []
    bars_per_year = _bars_per_year(args.timeframe_minutes)
    for sym in symbols:
        try:
            ohlcv = _load_symbol_ohlcv(args, sym)
        except Exception as exc:
            print(f"  - {sym}: skip ({type(exc).__name__}: {exc})")
            continue
        if len(ohlcv) < args.min_bars_per_symbol:
            print(f"  - {sym}: skip (bars={len(ohlcv)} < min={args.min_bars_per_symbol})")
            continue

        frame = add_target(add_base_factors(ohlcv), horizon_bars=args.horizon_bars)
        scores = evaluate_all_factors(
            df=frame,
            factor_cols=_factor_cols(frame, target_col),
            target_col=target_col,
            rolling_ic_window=args.rolling_ic_window,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            bars_per_year=bars_per_year,
        )
        scores["symbol"] = sym
        symbol_frames[sym] = frame
        per_symbol_scores.append(scores)
        print(f"  - {sym}: bars={len(frame)}, factors={len(scores)}")

    if not per_symbol_scores:
        raise SystemExit("没有足够样本，无法执行自动流程。")

    full_scores = pd.concat(per_symbol_scores, ignore_index=True)
    full_scores.to_csv(out_dir / "single_factor_per_symbol.csv", index=False)
    agg = (
        full_scores.groupby("factor", as_index=False)
        .agg(
            symbols=("symbol", "nunique"),
            rank_ic_mean=("rank_ic", "mean"),
            ic_stability_mean=("ic_stability", "mean"),
            total_score_mean=("total_score", "mean"),
        )
        .sort_values("total_score_mean", ascending=False)
        .reset_index(drop=True)
    )
    leaderboard = agg.rename(columns={"total_score_mean": "total_score"})[
        ["factor", "total_score", "rank_ic_mean", "ic_stability_mean", "symbols"]
    ]
    leaderboard.to_csv(out_dir / "single_factor_aggregate.csv", index=False)
    candidates = leaderboard.head(12)[["factor", "total_score"]].copy()

    print("[B] ReAct 多轮自动提案与回测...")
    llm_cfg = _llm_cfg(args)
    all_round_results: list[pd.DataFrame] = []
    all_round_all_styles: list[pd.DataFrame] = []
    round_summaries = []
    feedback_note: str | None = None
    memory_note = _build_memory_note(
        memory_file=memory_file,
        symbols=symbols,
        timeframe_minutes=args.timeframe_minutes,
        horizon_bars=args.horizon_bars,
        lookback_runs=args.memory_lookback_runs,
    )
    if memory_note:
        (out_dir / "memory_note_used.txt").write_text(memory_note, encoding="utf-8")
    strategy_seed_note = None
    search_policy_file = _resolve_path(ROOT, args.search_policy_file)
    policy: dict | None = _load_search_policy_file(search_policy_file, args)
    if policy:
        (out_dir / "search_policy_seed.json").write_text(
            json.dumps({"scope": _policy_scope(args), "policy": policy}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    bt_cfg = BacktestConfig(
        zscore_window=args.combo_zscore_window,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        bars_per_year=_bars_per_year(args.timeframe_minutes),
    )

    for round_idx in range(1, args.react_rounds + 1):
        if args.llm_director and feedback_note:
            llm_policy, director_err = _llm_director_suggest(llm_cfg, args, feedback_note, current_policy=policy)
            policy = _merge_policies(policy, llm_policy, args)
            if policy:
                (out_dir / f"round_{round_idx}_director_policy.json").write_text(
                    json.dumps(policy, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            if director_err:
                (out_dir / f"round_{round_idx}_director_error.txt").write_text(director_err, encoding="utf-8")

        round_constraints = _effective_constraints(args, policy)
        val_cfg = ValidationConfig(
            min_total_return=round_constraints["min_total_return"],
            min_sharpe=round_constraints["min_sharpe"],
            max_drawdown=round_constraints["max_drawdown"],
            min_trades=round_constraints["min_trades"],
            max_turnover=round_constraints["max_turnover"],
        )

        context_note = _constraint_hint(args, policy)
        if memory_note:
            context_note = context_note + "\n" + memory_note
        if args.vector_memory_enabled:
            vector_query_text = _build_vector_query_text(
                symbols=symbols,
                timeframe_minutes=args.timeframe_minutes,
                horizon_bars=args.horizon_bars,
                leaderboard=leaderboard,
                candidates=candidates,
                feedback_note=feedback_note,
                policy=policy,
            )
            vector_note = build_vector_memory_note(
                db_path=vector_memory_db,
                symbols=symbols,
                timeframe_minutes=args.timeframe_minutes,
                horizon_bars=args.horizon_bars,
                query_text=vector_query_text,
                top_k=args.vector_memory_top_k,
                lookback_rows=args.vector_memory_lookback_rows,
                min_similarity=args.vector_memory_min_similarity,
                embedding_dim=args.vector_memory_embedding_dim,
            )
            if vector_note:
                (out_dir / f"round_{round_idx}_vector_memory_note_used.txt").write_text(vector_note, encoding="utf-8")
                context_note = context_note + "\n" + vector_note
        if feedback_note:
            context_note = context_note + "\n" + feedback_note

        print(f"  [round {round_idx}] requesting proposals mode={args.proposal_mode}...")
        per_round_all_styles: list[pd.DataFrame] = []
        proposal_count = 0
        err: str | None = None

        if args.proposal_mode == "combo":
            proposals_raw, err = generate_llm_combo_proposals(
                leaderboard=leaderboard,
                candidates=candidates,
                cfg=llm_cfg,
                context_note=context_note,
            )
            if not proposals_raw:
                fallback_props = _fallback_proposals(
                    leaderboard=leaderboard,
                    candidates=candidates,
                    max_combos=args.llm_max_combos,
                )
                if fallback_props:
                    proposals_raw = fallback_props
                    err = (err or "") + "|fallback_local_used"
            proposals = [_align_proposal(p, args, policy) for p in proposals_raw]
            proposal_count = len(proposals)
            print(f"    proposals={proposal_count} err={err}")

            proposal_df = pd.DataFrame(
                [
                    {
                        "round": round_idx,
                        "name": p.name,
                        "style": p.style,
                        "entry_z": p.entry_z,
                        "exit_z": p.exit_z,
                        "hold_bars": p.hold_bars,
                        "allow_short": p.allow_short,
                        "legs": ";".join([f"{x.name}:{x.weight}" for x in p.legs]),
                    }
                    for p in proposals
                ]
            )
            proposal_df.to_csv(out_dir / f"round_{round_idx}_llm_proposals.csv", index=False)

            for sym, frame in symbol_frames.items():
                frame2, accepted, combo_cols = append_llm_combo_factors(
                    df=frame,
                    proposals=proposals,
                    zscore_window=args.combo_zscore_window,
                )
                specs = []
                meta_rows = []
                for i, (prop, col) in enumerate(zip(accepted, combo_cols)):
                    combo_key = f"r{round_idx}_combo_{i}_{sym.lower()}"
                    styles = ["trend_follow", "mean_revert"] if args.style_flip_test else [prop.style]
                    if round_constraints.get("preferred_styles"):
                        styles = [s for s in styles if s in round_constraints["preferred_styles"]]
                        if not styles:
                            styles = ["trend_follow", "mean_revert"] if args.style_flip_test else [prop.style]
                    variants = _param_variants(prop, args, policy)
                    for v_idx, variant in enumerate(variants):
                        for style in styles:
                            spec_name = f"{combo_key}_v{v_idx}_{style}"
                            specs.append(
                                StrategySpec(
                                    name=spec_name,
                                    factor=col,
                                    style=style,
                                    entry_z=variant.entry_z,
                                    exit_z=variant.exit_z,
                                    hold_bars=variant.hold_bars,
                                    allow_short=variant.allow_short,
                                )
                            )
                            meta_rows.append(
                                {
                                    "name": spec_name,
                                    "combo_key": combo_key,
                                    "proposal_name": prop.name,
                                    "proposed_style": prop.style,
                                    "legs": ";".join([f"{x.name}:{x.weight}" for x in prop.legs]),
                                    "entry_z": variant.entry_z,
                                    "exit_z": variant.exit_z,
                                    "hold_bars": variant.hold_bars,
                                    "variant_id": v_idx,
                                }
                            )

                if not specs:
                    continue
                bt = _run_backtest_with_validation(
                    frame=frame2,
                    specs=specs,
                    target_col=target_col,
                    args=args,
                    bt_cfg=bt_cfg,
                    val_cfg=val_cfg,
                )
                if bt.empty:
                    continue
                meta_df = pd.DataFrame(meta_rows)
                bt = bt.merge(meta_df, on="name", how="left")
                bt["symbol"] = sym
                bt["round"] = round_idx
                per_round_all_styles.append(bt)
        else:
            seed_expr: list[str] = []
            if args.dsl_expressions_file.strip():
                seed_file = _resolve_path(ROOT, args.dsl_expressions_file)
                if seed_file.exists():
                    seed_expr = _load_seed_expressions(seed_file)
                else:
                    err = f"dsl_seed_file_not_found:{seed_file}"
            strategy_seed_expr = _load_strategy_memory_expressions(strategy_memory_file, args.strategy_memory_top_n)
            whitelist_seed_expr = _load_strategy_memory_expressions(whitelist_file, args.strategy_memory_top_n)
            if strategy_seed_expr or whitelist_seed_expr:
                strategy_seed_note = {
                    "strategy_memory_seeds": len(strategy_seed_expr),
                    "whitelist_seeds": len(whitelist_seed_expr),
                }
                (out_dir / "strategy_seed_note.json").write_text(
                    json.dumps(strategy_seed_note, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            seed_expr = _dedupe_canonical_expressions([*seed_expr, *strategy_seed_expr, *whitelist_seed_expr])

            llm_expr, llm_err = _generate_llm_dsl_expressions(
                leaderboard=leaderboard,
                candidates=candidates,
                args=args,
                context_note=context_note,
            )
            if llm_err:
                err = llm_err if not err else f"{err}|{llm_err}"
            expressions = _dedupe_canonical_expressions([*seed_expr, *llm_expr])
            if not expressions:
                fallback_expr = _fallback_dsl_expressions(
                    leaderboard=leaderboard,
                    candidates=candidates,
                    max_expressions=args.llm_max_expressions,
                )
                if fallback_expr:
                    expressions = _dedupe_canonical_expressions(fallback_expr)
                    err = (err or "") + "|fallback_dsl_template_used"

            proposal_count = len(expressions)
            print(f"    expressions={proposal_count} err={err}")
            pd.DataFrame({"round": round_idx, "expression": expressions}).to_csv(
                out_dir / f"round_{round_idx}_dsl_proposals.csv",
                index=False,
            )

            eval_rows_all: list[dict] = []
            for sym, frame in symbol_frames.items():
                work = frame.copy()
                allowed_vars = set(_factor_cols(work, target_col))
                expr_col_rows: list[dict] = []
                for i, expr in enumerate(expressions):
                    ev = eval_expression(
                        expression=expr,
                        df=work,
                        allowed_vars=allowed_vars,
                        max_nodes=args.dsl_max_nodes,
                        max_tree_depth=args.dsl_max_depth,
                        min_valid_samples=args.dsl_min_valid_samples,
                        clip_abs=args.dsl_clip_abs,
                    )
                    eval_rows_all.append(
                        {
                            "round": round_idx,
                            "symbol": sym,
                            "expression": expr,
                            "ok": bool(ev.ok),
                            "reason": ev.reason,
                            "nodes": ev.nodes,
                            "depth": ev.depth,
                            "valid_samples": ev.valid_samples,
                            "std": ev.std,
                        }
                    )
                    if ev.ok and ev.series is not None:
                        col = f"r{round_idx}_dsl_expr_{i:03d}"
                        work[col] = ev.series
                        expr_col_rows.append(
                            {
                                "expression": expr,
                                "factor_col": col,
                                "nodes": ev.nodes,
                            }
                        )
                if not expr_col_rows:
                    continue
                dsl_variants = _dsl_param_variants(args, policy)
                specs = []
                meta_rows = []
                for i, row in enumerate(expr_col_rows):
                    expr = str(row["expression"])
                    col = str(row["factor_col"])
                    combo_key = f"r{round_idx}_dsl_{i}_{sym.lower()}"
                    styles = ["trend_follow", "mean_revert"] if args.style_flip_test else ["mean_revert"]
                    if round_constraints.get("preferred_styles"):
                        styles = [s for s in styles if s in round_constraints["preferred_styles"]]
                        if not styles:
                            styles = ["trend_follow", "mean_revert"] if args.style_flip_test else ["mean_revert"]
                    for v_idx, variant in enumerate(dsl_variants):
                        for style in styles:
                            spec_name = f"{combo_key}_v{v_idx}_{style}"
                            specs.append(
                                StrategySpec(
                                    name=spec_name,
                                    factor=col,
                                    style=style,
                                    entry_z=float(variant["entry_z"]),
                                    exit_z=float(variant["exit_z"]),
                                    hold_bars=int(variant["hold_bars"]),
                                    allow_short=bool(variant["allow_short"]),
                                )
                            )
                            meta_rows.append(
                                {
                                    "name": spec_name,
                                    "combo_key": combo_key,
                                    "proposal_name": expr,
                                    "proposed_style": "dsl",
                                    "legs": expr,
                                    "entry_z": float(variant["entry_z"]),
                                    "exit_z": float(variant["exit_z"]),
                                    "hold_bars": int(variant["hold_bars"]),
                                    "variant_id": v_idx,
                                    "expression": expr,
                                    "dsl_nodes": int(row["nodes"]),
                                }
                            )
                if not specs:
                    continue
                bt = _run_backtest_with_validation(
                    frame=work,
                    specs=specs,
                    target_col=target_col,
                    args=args,
                    bt_cfg=bt_cfg,
                    val_cfg=val_cfg,
                )
                if bt.empty:
                    continue
                bt = bt.merge(pd.DataFrame(meta_rows), on="name", how="left")
                bt["symbol"] = sym
                bt["round"] = round_idx
                per_round_all_styles.append(bt)

            if eval_rows_all:
                pd.DataFrame(eval_rows_all).to_csv(out_dir / f"round_{round_idx}_dsl_eval.csv", index=False)

        round_all_df = pd.concat(per_round_all_styles, ignore_index=True) if per_round_all_styles else pd.DataFrame()
        round_selected_df = _pick_best_direction(round_all_df) if args.style_flip_test else round_all_df.copy()

        round_all_df.to_csv(out_dir / f"round_{round_idx}_combo_backtest_all_styles.csv", index=False)
        round_selected_df.to_csv(out_dir / f"round_{round_idx}_combo_backtest.csv", index=False)
        all_round_all_styles.append(round_all_df)
        all_round_results.append(round_selected_df)

        passed = int((round_selected_df["pass_gate"] == True).sum()) if len(round_selected_df) else 0  # noqa: E712
        feedback_note = _round_feedback(round_selected_df, round_all_df, args, policy)
        auto_policy, auto_err = _auto_director_suggest(
            round_selected_df=round_selected_df,
            round_all_df=round_all_df,
            args=args,
            current_policy=policy,
        )
        if auto_policy:
            policy = _merge_policies(policy, auto_policy, args)
            _save_search_policy_file(
                path=search_policy_file,
                args=args,
                policy=policy,
                source="auto",
                round_idx=round_idx,
                feedback_note=feedback_note,
            )
            (out_dir / f"round_{round_idx}_auto_policy.json").write_text(
                json.dumps(auto_policy, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if auto_err:
            (out_dir / f"round_{round_idx}_auto_policy_note.txt").write_text(auto_err, encoding="utf-8")
        round_summaries.append(
            {
                "round": round_idx,
                "proposal_mode": args.proposal_mode,
                "proposals": int(proposal_count),
                "tested_best_direction": int(len(round_selected_df)),
                "tested_all_styles": int(len(round_all_df)),
                "passed": passed,
                "style_flip_test": bool(args.style_flip_test),
                "param_search": bool(args.param_search),
                "llm_director": bool(args.llm_director),
                "walk_forward_splits": int(args.walk_forward_splits),
                "llm_error": err,
                "auto_policy_error": auto_err,
            }
        )
        print(f"    tested_best={len(round_selected_df)} tested_all={len(round_all_df)} passed={passed}")

        if len(round_selected_df):
            top_factors = leaderboard["factor"].head(12).tolist()
            candidates = leaderboard[leaderboard["factor"].isin(top_factors)][["factor", "total_score"]].copy()

    final_df = pd.concat(all_round_results, ignore_index=True) if all_round_results else pd.DataFrame()
    final_all_styles_df = pd.concat(all_round_all_styles, ignore_index=True) if all_round_all_styles else pd.DataFrame()
    if len(final_df):
        final_df.to_csv(out_dir / "react_all_rounds_backtest.csv", index=False)
        best = final_df.sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False]).head(20)
        best.to_csv(out_dir / "react_top20.csv", index=False)
        _update_paper_whitelist(
            whitelist_file=whitelist_file,
            out_dir=out_dir,
            final_df=final_df,
            top_n=args.paper_whitelist_top_n,
        )
        memory_seed_count = _update_strategy_memory_file(
            path=strategy_memory_file,
            final_df=final_df,
            top_n=args.strategy_memory_top_n,
            source_output_dir=out_dir,
        )
    if len(final_all_styles_df):
        final_all_styles_df.to_csv(out_dir / "react_all_rounds_backtest_all_styles.csv", index=False)
    pd.DataFrame(round_summaries).to_csv(out_dir / "react_round_summary.csv", index=False)
    memory_record = _append_memory_record(
        memory_file=memory_file,
        args=args,
        out_dir=out_dir,
        final_df=final_df,
    )
    vector_memory_error = None
    if args.vector_memory_enabled:
        try:
            append_vector_memory_record(
                db_path=vector_memory_db,
                record=memory_record,
                output_dir=out_dir,
                embedding_dim=args.vector_memory_embedding_dim,
            )
        except Exception as exc:  # noqa: BLE001
            vector_memory_error = f"{type(exc).__name__}:{exc}"
            (out_dir / "vector_memory_error.txt").write_text(vector_memory_error, encoding="utf-8")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "data_dir": str(Path(args.data_dir).resolve()),
        "symbols": symbols,
        "timeframe_minutes": args.timeframe_minutes,
        "timezone": args.timezone,
        "start_date": args.start_date or None,
        "end_date": args.end_date or None,
        "year": args.year if args.year > 0 else None,
        "horizon_bars": args.horizon_bars,
        "react_rounds": args.react_rounds,
        "proposal_mode": args.proposal_mode,
        "validation": {
            "min_total_return": args.min_total_return,
            "min_sharpe": args.min_sharpe,
            "max_drawdown": args.max_drawdown,
            "min_trades": args.min_trades,
            "max_turnover": args.max_turnover,
        },
        "param_search": {
            "enabled": bool(args.param_search),
            "entry_multipliers": args.param_entry_multipliers,
            "exit_multipliers": args.param_exit_multipliers,
            "hold_multipliers": args.param_hold_multipliers,
            "max_variants": args.param_max_variants,
        },
        "oos_validation": {
            "train_ratio": args.train_ratio,
            "min_train_bars": args.min_train_bars,
            "min_test_bars": args.min_test_bars,
            "walk_forward_splits": args.walk_forward_splits,
            "oos_required": bool(args.oos_required),
        },
        "memory": {
            "memory_file": str(memory_file),
            "memory_lookback_runs": args.memory_lookback_runs,
        },
        "strategy_memory": {
            "path": str(strategy_memory_file),
            "top_n": args.strategy_memory_top_n,
            "seed_note": strategy_seed_note,
        },
        "search_policy": {
            "path": str(search_policy_file),
            "seeded": bool(policy),
        },
        "vector_memory": {
            "enabled": bool(args.vector_memory_enabled),
            "db_path": str(vector_memory_db),
            "top_k": int(args.vector_memory_top_k),
            "lookback_rows": int(args.vector_memory_lookback_rows),
            "min_similarity": float(args.vector_memory_min_similarity),
            "embedding_dim": int(args.vector_memory_embedding_dim),
            "error": vector_memory_error,
        },
        "paper_whitelist": {
            "path": str(whitelist_file),
            "top_n": args.paper_whitelist_top_n,
        },
        "llm_director": bool(args.llm_director),
        "llm_base_url": args.llm_base_url,
        "llm_model": args.llm_model,
        "llm_max_expressions": args.llm_max_expressions,
        "fallback_base_url": args.llm_fallback_base_url,
        "fallback_model": args.llm_fallback_model,
        "llm_no_env_proxy": bool(args.llm_no_env_proxy),
        "external_signal_path": args.external_signal_path,
        "dsl": {
            "expressions_file": args.dsl_expressions_file or None,
            "max_nodes": int(args.dsl_max_nodes),
            "max_depth": int(args.dsl_max_depth),
            "min_valid_samples": int(args.dsl_min_valid_samples),
            "clip_abs": float(args.dsl_clip_abs),
        },
        "output_dir": str(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[C] done")
    print("output=", out_dir)
    if len(final_df):
        passed_total = int((final_df["pass_gate"] == True).sum())  # noqa: E712
        print(f"tested={len(final_df)} passed={passed_total}")
    else:
        print("tested=0 passed=0")


if __name__ == "__main__":
    main()
