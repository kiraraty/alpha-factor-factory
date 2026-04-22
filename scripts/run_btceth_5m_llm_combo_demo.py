from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.backtest import BacktestConfig, ValidationConfig, backtest_many
from alpha_factory.combo_features import append_llm_combo_factors
from alpha_factory.evaluator import evaluate_all_factors
from alpha_factory.features import add_base_factors, add_target
from alpha_factory.io import align_features, load_external_signal
from alpha_factory.llm_combo import LLMComboConfig, generate_llm_combo_proposals
from alpha_factory.models import StrategySpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BTC/ETH 5m LLM combo mining demo.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/parquet",
        help="Directory containing parquet market data.",
    )
    parser.add_argument("--symbols", type=str, default="BTC,ETH", help="Comma separated symbols.")
    parser.add_argument("--year", type=int, default=2025, help="Year in local timezone.")
    parser.add_argument("--timezone", type=str, default="Asia/Shanghai", help="Timezone for year slicing.")
    parser.add_argument("--bar-minutes", type=int, default=5, help="Resample bar minutes.")
    parser.add_argument(
        "--external-signal-path",
        type=str,
        default="data/raw/external_signals.csv",
        help="Optional external signal csv aligned to the same market calendar.",
    )
    parser.add_argument("--horizon-bars", type=int, default=5, help="Forward return horizon bars.")
    parser.add_argument("--rolling-ic-window", type=int, default=240, help="Rolling IC window.")
    parser.add_argument("--fee-bps", type=float, default=4.0, help="Fee bps.")
    parser.add_argument("--slippage-bps", type=float, default=2.0, help="Slippage bps.")
    parser.add_argument("--llm-base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--llm-model", type=str, default="gpt-4o-mini")
    parser.add_argument(
        "--llm-fallback-models",
        type=str,
        default="",
        help="Comma separated fallback models on primary endpoint.",
    )
    parser.add_argument("--llm-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--llm-fallback-base-url", type=str, default="")
    parser.add_argument("--llm-fallback-model", type=str, default="")
    parser.add_argument("--llm-fallback-key-env", type=str, default="")
    parser.add_argument("--llm-max-combos", type=int, default=6)
    parser.add_argument("--llm-timeout-sec", type=float, default=90.0)
    parser.add_argument("--llm-max-retries", type=int, default=1)
    parser.add_argument("--combo-zscore-window", type=int, default=120)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Base output dir.",
    )
    return parser.parse_args()


def _load_symbol_ohlcv(path: Path, timezone: str, year: int, bar_minutes: int, external_signal_path: str | None) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["ts", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime(df["ts"], unit="ms", utc=True, errors="coerce").dt.tz_convert(timezone)
    df = df.assign(timestamp=ts).dropna(subset=["timestamp"])
    df = df[df["timestamp"].dt.year == year].copy()
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    if bar_minutes > 1:
        df = (
            df.set_index("timestamp")
            .resample(f"{bar_minutes}min")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open", "high", "low", "close"])
            .reset_index()
        )
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
    signal_path = None
    if external_signal_path:
        signal_path = Path(external_signal_path)
        if not signal_path.is_absolute():
            signal_path = (ROOT / signal_path).resolve()
    signal = load_external_signal(str(signal_path) if signal_path is not None else None, timestamp_col="timestamp")
    if signal is not None and not signal.empty:
        signal = signal.copy()
        signal["timestamp"] = signal["timestamp"].dt.tz_convert(timezone)
        df = align_features(df, signal, timestamp_col="timestamp", allow_exact_matches=True)
    return df


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    target_col = f"forward_return_{args.horizon_bars}"

    print("[1/5] loading and evaluating single factors...")
    symbol_frames: dict[str, pd.DataFrame] = {}
    per_symbol_scores = []
    for sym in symbols:
        p = data_dir / f"{sym}.parquet"
        if not p.exists():
            print(f"  - {sym}: missing file {p}")
            continue
        ohlcv = _load_symbol_ohlcv(
            path=p,
            timezone=args.timezone,
            year=args.year,
            bar_minutes=args.bar_minutes,
            external_signal_path=args.external_signal_path,
        )
        frame = add_target(add_base_factors(ohlcv), horizon_bars=args.horizon_bars)
        factors = [
            c
            for c in frame.columns
            if c not in {"timestamp", "open", "high", "low", "close", "volume", target_col}
        ]
        scores = evaluate_all_factors(
            df=frame,
            factor_cols=factors,
            target_col=target_col,
            rolling_ic_window=args.rolling_ic_window,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
        )
        scores["symbol"] = sym
        symbol_frames[sym] = frame
        per_symbol_scores.append(scores)
        print(f"  - {sym}: rows={len(frame)}, factors={len(scores)}")

    if not per_symbol_scores:
        raise SystemExit("No valid symbols loaded.")

    full_scores = pd.concat(per_symbol_scores, ignore_index=True)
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
    candidates = leaderboard.head(8)[["factor", "total_score"]].copy()

    print("[2/5] requesting LLM combo proposals...")
    llm_cfg = LLMComboConfig(
        enabled=True,
        base_url=args.llm_base_url,
        model=args.llm_model,
        fallback_models=[x.strip() for x in args.llm_fallback_models.split(",") if x.strip()],
        api_key_env=args.llm_key_env,
        fallback_base_url=args.llm_fallback_base_url.strip() or None,
        fallback_model=args.llm_fallback_model.strip() or None,
        fallback_api_key_env=args.llm_fallback_key_env.strip() or None,
        max_combos=args.llm_max_combos,
        top_factor_pool=12,
        temperature=0.2,
        timeout_sec=args.llm_timeout_sec,
        max_retries=args.llm_max_retries,
        combo_zscore_window=args.combo_zscore_window,
    )
    proposals, err = generate_llm_combo_proposals(leaderboard=leaderboard, candidates=candidates, cfg=llm_cfg)
    print("  llm_error=", err)
    print("  llm_proposals=", len(proposals))
    for p in proposals[:6]:
        print(
            "   *",
            p.name,
            [(x.name, x.weight) for x in p.legs],
            p.style,
            p.entry_z,
            p.exit_z,
            p.hold_bars,
        )

    print("[3/5] building combo factors and backtesting...")
    all_combo_results = []
    for sym, frame in symbol_frames.items():
        frame2, accepted, combo_cols = append_llm_combo_factors(
            df=frame,
            proposals=proposals,
            zscore_window=args.combo_zscore_window,
        )
        specs = [
            StrategySpec(
                name=f"llm_combo_{i}_{sym.lower()}",
                factor=col,
                style=prop.style,
                entry_z=prop.entry_z,
                exit_z=prop.exit_z,
                hold_bars=prop.hold_bars,
                allow_short=prop.allow_short,
            )
            for i, (prop, col) in enumerate(zip(accepted, combo_cols))
        ]
        if not specs:
            print(f"  - {sym}: no accepted combo factors")
            continue
        res = backtest_many(
            df=frame2,
            specs=specs,
            target_col=target_col,
            bt_cfg=BacktestConfig(
                zscore_window=args.combo_zscore_window,
                fee_bps=args.fee_bps,
                slippage_bps=args.slippage_bps,
            ),
            val_cfg=ValidationConfig(
                min_total_return=0.0,
                min_sharpe=0.05,
                max_drawdown=0.40,
                min_trades=5,
                max_turnover=2.0,
            ),
        )
        res["symbol"] = sym
        all_combo_results.append(res)
        print(f"  - {sym}: combo_cols={len(combo_cols)} tested={len(res)} passed={(res['pass_gate'] == True).sum()}")  # noqa: E712

    print("[4/5] saving outputs...")
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()
    out_dir = out_root / f"btceth_5m_llm_combo_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    leaderboard.to_csv(out_dir / "single_factor_aggregate.csv", index=False)
    full_scores.to_csv(out_dir / "single_factor_per_symbol.csv", index=False)
    pd.DataFrame(
        [
            {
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
    ).to_csv(out_dir / "llm_combo_proposals.csv", index=False)

    print("[5/5] done.")
    print("  output=", out_dir)
    if all_combo_results:
        combo_df = pd.concat(all_combo_results, ignore_index=True)
        combo_df.to_csv(out_dir / "llm_combo_backtest_results.csv", index=False)
        print("\n  top combo results:")
        print(
            combo_df.sort_values(["pass_gate", "sharpe", "total_return"], ascending=[False, False, False])
            .head(10)
            .to_string(index=False)
        )
    else:
        print("  no combo backtest rows generated.")


if __name__ == "__main__":
    main()
