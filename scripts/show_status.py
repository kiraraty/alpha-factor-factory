from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show recent auto-factory run status.")
    parser.add_argument(
        "--db",
        type=str,
        default="outputs/factory_runs.sqlite3",
        help="Path to sqlite db.",
    )
    parser.add_argument("--limit", type=int, default=10, help="Rows to show.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_path = Path(args.db).resolve()
    if not db_path.exists():
        raise SystemExit(f"找不到数据库: {db_path}")

    conn = sqlite3.connect(db_path)
    runs = pd.read_sql_query(
        """
        SELECT id, started_at, finished_at, status, factors_total, factor_candidates,
               strategies_total, strategies_passed, error_message
        FROM runs
        ORDER BY id DESC
        LIMIT ?
        """,
        conn,
        params=(args.limit,),
    )
    print("[runs]")
    print(runs.to_string(index=False))

    passed = pd.read_sql_query(
        """
        SELECT run_id, name, factor, style, total_return, sharpe, max_drawdown, trades
        FROM strategy_results
        WHERE pass_gate = 1
        ORDER BY id DESC
        LIMIT ?
        """,
        conn,
        params=(args.limit,),
    )
    print("\n[passed strategies]")
    if len(passed):
        print(passed.to_string(index=False))
    else:
        print("暂无通过策略。")


if __name__ == "__main__":
    main()

