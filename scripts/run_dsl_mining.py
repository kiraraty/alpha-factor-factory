from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.backtest import BacktestConfig, ValidationConfig, backtest_many
from alpha_factory.dsl import RewardConfig, canonicalize_expression, eval_expression, expression_signature, reward_from_backtest_row
from alpha_factory.evaluator import evaluate_all_factors
from alpha_factory.features import add_base_factors, add_target, factor_columns
from alpha_factory.models import StrategySpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DSL factor mining on CEX kline data.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--symbols", type=str, required=True, help="Comma separated symbols, e.g. BTC,ETH")
    parser.add_argument("--timeframe-minutes", type=int, required=True)
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai")
    parser.add_argument("--start-date", type=str, default="")
    parser.add_argument("--end-date", type=str, default="")
    parser.add_argument("--year", type=int, default=0)
    parser.add_argument("--horizon-bars", type=int, default=8)
    parser.add_argument("--rolling-ic-window", type=int, default=240)
    parser.add_argument("--fee-bps", type=float, default=4.0)
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--min-bars-per-symbol", type=int, default=5000)
    parser.add_argument("--max-bars-per-symbol", type=int, default=0)

    parser.add_argument("--max-expressions", type=int, default=80)
    parser.add_argument("--expressions-file", type=str, default="", help="JSON list of expressions")
    parser.add_argument("--entry-z", type=float, default=1.8)
    parser.add_argument("--exit-z", type=float, default=0.4)
    parser.add_argument("--hold-bars", type=int, default=16)
    parser.add_argument("--allow-short", dest="allow_short", action="store_true")
    parser.add_argument("--no-allow-short", dest="allow_short", action="store_false")
    parser.set_defaults(allow_short=True)
    parser.add_argument("--style-flip-test", dest="style_flip_test", action="store_true")
    parser.add_argument("--no-style-flip-test", dest="style_flip_test", action="store_false")
    parser.set_defaults(style_flip_test=True)

    parser.add_argument("--min-total-return", type=float, default=0.0)
    parser.add_argument("--min-sharpe", type=float, default=0.05)
    parser.add_argument("--max-drawdown", type=float, default=0.40)
    parser.add_argument("--min-trades", type=int, default=5)
    parser.add_argument("--max-turnover", type=float, default=0.03)

    parser.add_argument("--dsl-max-nodes", type=int, default=64)
    parser.add_argument("--dsl-max-depth", type=int, default=12)
    parser.add_argument("--dsl-min-valid-samples", type=int, default=300)
    parser.add_argument("--dsl-clip-abs", type=float, default=20.0)

    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def _bars_per_year(timeframe_minutes: int) -> float:
    return 365.0 * 24.0 * 60.0 / max(float(timeframe_minutes), 1.0)


def _parse_date(date_str: str, timezone_name: str) -> pd.Timestamp | None:
    if not date_str:
        return None
    return pd.Timestamp(date_str, tz=timezone_name)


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
    return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _pick_best_direction(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    sorted_df = df.sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False])
    return (
        sorted_df.groupby(["symbol", "expression"], as_index=False)
        .first()
        .sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False])
        .reset_index(drop=True)
    )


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


def _gen_template_expressions(factors: list[str], max_n: int) -> list[str]:
    if not factors:
        return []
    f = factors[:12]
    out: list[str] = []
    for x in f:
        out.append(f"DECAY3({x})")
        out.append(f"ZSCORE24({x})")
        out.append(f"SMA5({x})")
    for i in range(len(f)):
        for j in range(i + 1, len(f)):
            a, b = f[i], f[j]
            out.append(f"ADD({a},{b})")
            out.append(f"SUB({a},{b})")
            out.append(f"MUL({a},ZSCORE24({b}))")
            out.append(f"DIV({a},ADD(ABS({b}),1.0))")
            out.append(f"GATE({a},{b},NEG({b}))")
            if len(out) >= max_n * 2:
                break
        if len(out) >= max_n * 2:
            break
    return _dedupe_canonical_expressions(out)[:max_n]


def _load_expression_list(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[str] = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                out.append(item.strip())
            elif isinstance(item, dict):
                exp = str(item.get("expression", "")).strip()
                if exp:
                    out.append(exp)
    return _dedupe_canonical_expressions([x for x in out if x])


def _avg_abs_corr(series_a: pd.Series, series_b: pd.Series) -> float:
    joined = pd.concat([series_a.rename("a"), series_b.rename("b")], axis=1).dropna()
    if len(joined) < 30:
        return 1.0
    if joined["a"].nunique() < 2 or joined["b"].nunique() < 2:
        return 1.0
    corr = joined["a"].corr(joined["b"])
    return float(abs(corr)) if pd.notna(corr) else 1.0


def _build_low_corr_pool(
    leaderboard: pd.DataFrame,
    series_store: dict[tuple[str, str], pd.Series],
    pool_size: int = 20,
    corr_threshold: float = 0.85,
) -> pd.DataFrame:
    if leaderboard.empty:
        return pd.DataFrame()

    ranked = leaderboard.copy()
    sort_cols: list[str] = []
    ascending: list[bool] = []
    for col in ["pass_gate", "symbols_passed", "pass_rate", "reward", "sharpe", "total_return", "total_score"]:
        if col in ranked.columns:
            sort_cols.append(col)
            ascending.append(False)
    if sort_cols:
        ranked = ranked.sort_values(sort_cols, ascending=ascending)

    selected: list[str] = []
    rows: list[dict] = []
    for _, row in ranked.iterrows():
        expr = str(row.get("expression", row.get("factor", ""))).strip()
        if not expr:
            continue
        candidate_corrs: list[float] = []
        for picked in selected:
            per_symbol_corrs: list[float] = []
            for sym in sorted({s for s, e in series_store.keys() if e == expr} & {s for s, e in series_store.keys() if e == picked}):
                per_symbol_corrs.append(_avg_abs_corr(series_store[(sym, expr)], series_store[(sym, picked)]))
            if per_symbol_corrs:
                candidate_corrs.append(float(sum(per_symbol_corrs) / len(per_symbol_corrs)))
        max_corr = max(candidate_corrs) if candidate_corrs else 0.0
        if max_corr <= corr_threshold or not selected:
            selected.append(expr)
            rows.append(
                {
                    **row.to_dict(),
                    "pool_rank": len(selected),
                    "max_abs_corr_to_pool": float(max_corr),
                }
            )
        if len(rows) >= pool_size:
            break
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    if not symbols:
        raise SystemExit("--symbols 不能为空")

    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()
    out_dir = out_root / f"dsl_mining_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    target_col = f"forward_return_{args.horizon_bars}"
    bars_per_year = _bars_per_year(args.timeframe_minutes)

    print("[A] 加载数据并生成基础因子...")
    symbol_frames: dict[str, pd.DataFrame] = {}
    per_symbol_scores = []
    for sym in symbols:
        try:
            ohlcv = _load_symbol_ohlcv(args, sym)
        except Exception as exc:  # noqa: BLE001
            print(f"  - {sym}: skip ({type(exc).__name__}: {exc})")
            continue
        if len(ohlcv) < args.min_bars_per_symbol:
            print(f"  - {sym}: skip (bars={len(ohlcv)} < min={args.min_bars_per_symbol})")
            continue

        frame = add_target(add_base_factors(ohlcv), horizon_bars=args.horizon_bars)
        cols = factor_columns(frame)
        sc = evaluate_all_factors(
            df=frame,
            factor_cols=cols,
            target_col=target_col,
            rolling_ic_window=args.rolling_ic_window,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
            bars_per_year=bars_per_year,
        )
        sc["symbol"] = sym
        symbol_frames[sym] = frame
        per_symbol_scores.append(sc)
        print(f"  - {sym}: bars={len(frame)}, factors={len(cols)}")

    if not symbol_frames:
        raise SystemExit("没有可用样本。")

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

    print("[B] 生成 DSL 表达式候选...")
    expressions: list[str] = []
    if args.expressions_file.strip():
        p = Path(args.expressions_file).resolve()
        expressions.extend(_load_expression_list(p))
    if not expressions:
        expressions.extend(_gen_template_expressions(leaderboard["factor"].head(12).tolist(), args.max_expressions))
    expr_list = _dedupe_canonical_expressions(expressions)[: args.max_expressions]
    pd.DataFrame({"expression": expr_list}).to_csv(out_dir / "expression_candidates.csv", index=False)
    print(f"  expressions={len(expr_list)}")

    print("[C] 执行表达式并回测...")
    bt_cfg = BacktestConfig(
        zscore_window=120,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        bars_per_year=bars_per_year,
    )
    val_cfg = ValidationConfig(
        min_total_return=args.min_total_return,
        min_sharpe=args.min_sharpe,
        max_drawdown=args.max_drawdown,
        min_trades=args.min_trades,
        max_turnover=args.max_turnover,
    )

    eval_rows: list[dict] = []
    all_bt_rows: list[pd.DataFrame] = []
    node_counts: dict[str, int] = {}
    series_store: dict[tuple[str, str], pd.Series] = {}
    for sym, frame in symbol_frames.items():
        work = frame.copy()
        allowed = set(factor_columns(work))
        expr_to_col: dict[str, str] = {}

        for i, expr in enumerate(expr_list):
            canon_expr = canonicalize_expression(expr)
            res = eval_expression(
                expression=canon_expr,
                df=work,
                allowed_vars=allowed,
                max_nodes=args.dsl_max_nodes,
                max_tree_depth=args.dsl_max_depth,
                min_valid_samples=args.dsl_min_valid_samples,
                clip_abs=args.dsl_clip_abs,
            )
            eval_rows.append(
                {
                    "symbol": sym,
                    "expression": canon_expr,
                    "ok": bool(res.ok),
                    "reason": res.reason,
                    "nodes": res.nodes,
                    "depth": res.depth,
                    "valid_samples": res.valid_samples,
                    "std": res.std,
                }
            )
            if not res.ok or res.series is None:
                continue
            col = f"dsl_expr_{i:03d}"
            work[col] = res.series
            expr_to_col[canon_expr] = col
            node_counts[canon_expr] = res.nodes
            series_store[(sym, canon_expr)] = res.series

        if not expr_to_col:
            continue
        specs: list[StrategySpec] = []
        meta_rows: list[dict] = []
        for expr, col in expr_to_col.items():
            styles = ["trend_follow", "mean_revert"] if args.style_flip_test else ["mean_revert"]
            for style in styles:
                name = f"dsl_{sym}_{col}_{style}"
                specs.append(
                    StrategySpec(
                        name=name,
                        factor=col,
                        style=style,
                        entry_z=args.entry_z,
                        exit_z=args.exit_z,
                        hold_bars=args.hold_bars,
                        allow_short=args.allow_short,
                    )
                )
                meta_rows.append({"name": name, "expression": expr, "dsl_factor_col": col})

        bt = backtest_many(df=work, specs=specs, target_col=target_col, bt_cfg=bt_cfg, val_cfg=val_cfg)
        if bt.empty:
            continue
        bt = bt.merge(pd.DataFrame(meta_rows), on="name", how="left")
        bt["symbol"] = sym
        all_bt_rows.append(bt)

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(out_dir / "expression_eval_detail.csv", index=False)

    if not all_bt_rows:
        print("没有可回测表达式。")
        print("output=", out_dir)
        return

    all_styles = pd.concat(all_bt_rows, ignore_index=True)
    all_styles.to_csv(out_dir / "dsl_backtest_all_styles.csv", index=False)
    best_dir = _pick_best_direction(all_styles)
    best_dir.to_csv(out_dir / "dsl_backtest_best_direction.csv", index=False)

    agg_rows = []
    reward_cfg = RewardConfig(max_nodes=args.dsl_max_nodes)
    for expr, g in best_dir.groupby("expression", as_index=False):
        row = {
            "expression": expr,
            "symbols_tested": int(g["symbol"].nunique()),
            "symbols_passed": int((g["pass_gate"] == True).sum()),  # noqa: E712
            "pass_rate": float((g["pass_gate"] == True).mean()),  # noqa: E712
            "total_return": float(pd.to_numeric(g["total_return"], errors="coerce").mean()),
            "sharpe": float(pd.to_numeric(g["sharpe"], errors="coerce").mean()),
            "max_drawdown": float(pd.to_numeric(g["max_drawdown"], errors="coerce").min()),
            "turnover": float(pd.to_numeric(g["turnover"], errors="coerce").mean()),
            "trades": int(pd.to_numeric(g["trades"], errors="coerce").sum()),
            "nodes": int(node_counts.get(expr, 0)),
        }
        row["reward"] = reward_from_backtest_row(row, node_count=row["nodes"], cfg=reward_cfg)
        agg_rows.append(row)

    if agg_rows:
        expr_lb = pd.DataFrame(agg_rows).sort_values(
            ["symbols_passed", "reward", "sharpe"],
            ascending=[False, False, False],
        )
    else:
        expr_lb = pd.DataFrame(
            columns=[
                "expression",
                "symbols_tested",
                "symbols_passed",
                "pass_rate",
                "total_return",
                "sharpe",
                "max_drawdown",
                "turnover",
                "trades",
                "nodes",
                "reward",
            ]
        )
    expr_lb.to_csv(out_dir / "dsl_expression_leaderboard.csv", index=False)

    strategy_pool = _build_low_corr_pool(expr_lb, series_store, pool_size=20, corr_threshold=0.85)
    if not strategy_pool.empty:
        strategy_pool["expression_signature"] = strategy_pool["expression"].map(expression_signature)
    strategy_pool.to_csv(out_dir / "strategy_pool.csv", index=False)

    passed = int((best_dir["pass_gate"] == True).sum())  # noqa: E712
    print("\n[D] done")
    print("output=", out_dir)
    print(f"tested={len(best_dir)} passed={passed}")


if __name__ == "__main__":
    main()
