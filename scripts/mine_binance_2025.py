from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.evaluator import evaluate_all_factors
from alpha_factory.features import add_base_factors, add_target, factor_columns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine 2025 factors from Binance 1m parquet data.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/parquet",
        help="Directory containing symbol parquet files.",
    )
    parser.add_argument("--year", type=int, default=2025, help="Calendar year in local timezone.")
    parser.add_argument(
        "--timezone",
        type=str,
        default="Asia/Shanghai",
        help="Timezone used for year slicing.",
    )
    parser.add_argument("--horizon-bars", type=int, default=5, help="Forward return horizon bars.")
    parser.add_argument("--rolling-ic-window", type=int, default=240, help="Rolling IC window.")
    parser.add_argument("--fee-bps", type=float, default=4.0, help="Fee bps.")
    parser.add_argument("--slippage-bps", type=float, default=2.0, help="Slippage bps.")
    parser.add_argument("--max-symbols", type=int, default=120, help="Maximum number of symbols to process.")
    parser.add_argument("--min-rows", type=int, default=30_000, help="Minimum rows in selected year.")
    parser.add_argument(
        "--symbols",
        type=str,
        default="",
        help="Comma separated symbols, e.g. BTC,ETH. Empty means auto-select by file size.",
    )
    parser.add_argument(
        "--downsample-step",
        type=int,
        default=10,
        help="Take every N bars after year slicing. 1 means no downsampling.",
    )
    parser.add_argument(
        "--bar-minutes",
        type=int,
        default=1,
        help="Resample minute bars into N-minute OHLCV. 1 means keep raw bars.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/binance_2025_mining",
        help="Output directory.",
    )
    return parser.parse_args()


def _resample_ohlcv(df: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    if bar_minutes <= 1:
        return df
    rule = f"{bar_minutes}min"
    out = (
        df.set_index("timestamp")
        .resample(rule)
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
    return out


def _load_symbol_ohlcv(
    path: Path, timezone: str, year: int, downsample_step: int, bar_minutes: int
) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["ts", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime(df["ts"], unit="ms", utc=True, errors="coerce")
    local_ts = ts.dt.tz_convert(timezone)
    df = df.assign(timestamp=local_ts).dropna(subset=["timestamp"])
    df = df[df["timestamp"].dt.year == year].copy()
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    df = _resample_ohlcv(df[["timestamp", "open", "high", "low", "close", "volume"]], bar_minutes)
    if downsample_step > 1:
        df = df.iloc[::downsample_step].copy()
    return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _symbol_files(data_dir: Path, max_symbols: int, symbols: list[str]) -> list[Path]:
    if symbols:
        out = []
        for sym in symbols:
            p = data_dir / f"{sym}.parquet"
            if p.exists():
                out.append(p)
        return out

    files = sorted(data_dir.glob("*.parquet"))
    # 先按文件大小降序取大样本，减少新币短样本噪音。
    files = sorted(files, key=lambda p: p.stat().st_size, reverse=True)
    return files[:max_symbols]


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    out_dir = (ROOT / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    symbol_paths = _symbol_files(data_dir, args.max_symbols, symbols=symbols)
    per_symbol_top_rows = []
    all_rows = []
    skipped_rows = []

    target_col = f"forward_return_{args.horizon_bars}"

    for i, path in enumerate(symbol_paths, start=1):
        symbol = path.stem
        try:
            ohlcv = _load_symbol_ohlcv(
                path=path,
                timezone=args.timezone,
                year=args.year,
                downsample_step=args.downsample_step,
                bar_minutes=args.bar_minutes,
            )
            if len(ohlcv) < args.min_rows:
                skipped_rows.append(
                    {
                        "symbol": symbol,
                        "reason": "insufficient_rows",
                        "rows": int(len(ohlcv)),
                    }
                )
                continue

            data = add_target(add_base_factors(ohlcv), horizon_bars=args.horizon_bars)
            factors = factor_columns(data)
            scores = evaluate_all_factors(
                df=data,
                factor_cols=factors,
                target_col=target_col,
                rolling_ic_window=args.rolling_ic_window,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
            )
            scores["symbol"] = symbol
            scores["rows_in_year"] = len(ohlcv)
            all_rows.append(scores)
            per_symbol_top_rows.append(scores.head(8))
            print(
                f"[{i:03d}/{len(symbol_paths)}] {symbol} done, rows={len(ohlcv)}, factors={len(scores)}",
                flush=True,
            )
        except Exception as exc:
            skipped_rows.append(
                {
                    "symbol": symbol,
                    "reason": f"error:{type(exc).__name__}",
                    "rows": 0,
                }
            )
            print(f"[{i:03d}/{len(symbol_paths)}] {symbol} skipped: {type(exc).__name__}: {exc}", flush=True)

    if not all_rows:
        raise SystemExit("没有可用样本，请调低 --min-rows 或检查数据路径。")

    full = pd.concat(all_rows, ignore_index=True)
    top_by_symbol = pd.concat(per_symbol_top_rows, ignore_index=True)
    skipped = pd.DataFrame(skipped_rows)

    agg = (
        full.groupby("factor", as_index=False)
        .agg(
            symbols=("symbol", "nunique"),
            rank_ic_mean=("rank_ic", "mean"),
            rank_ic_median=("rank_ic", "median"),
            ic_stability_mean=("ic_stability", "mean"),
            sharpe_mean=("strategy_sharpe", "mean"),
            net_return_mean=("net_return", "mean"),
            mdd_mean=("max_drawdown", "mean"),
            total_score_mean=("total_score", "mean"),
        )
        .sort_values(["total_score_mean", "rank_ic_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
    # 在不同币种上方向一致性（rank_ic>0 占比）
    pos = (
        full.assign(rank_ic_pos=(full["rank_ic"] > 0).astype(int))
        .groupby("factor", as_index=False)["rank_ic_pos"]
        .mean()
        .rename(columns={"rank_ic_pos": "rank_ic_positive_ratio"})
    )
    agg = agg.merge(pos, on="factor", how="left")
    agg = agg.sort_values(
        ["total_score_mean", "symbols", "rank_ic_positive_ratio"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    full_path = out_dir / "all_symbol_factor_scores.csv"
    top_path = out_dir / "top8_each_symbol.csv"
    agg_path = out_dir / "factor_aggregate_rank_2025.csv"
    skipped_path = out_dir / "skipped_symbols.csv"

    full.to_csv(full_path, index=False)
    top_by_symbol.to_csv(top_path, index=False)
    agg.to_csv(agg_path, index=False)
    skipped.to_csv(skipped_path, index=False)

    print("\n[summary]")
    print(f"processed_symbols={full['symbol'].nunique()} skipped_symbols={len(skipped)}")
    print(f"output={out_dir}")
    print("\n[top factors aggregated]")
    print(agg.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
