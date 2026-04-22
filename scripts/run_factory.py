from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AI factor factory pipeline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/factory.yaml",
        help="Path to config yaml.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    leaderboard, candidates = run_pipeline(args.config)
    print(f"[done] leaderboard rows={len(leaderboard)}")
    print(f"[done] candidates rows={len(candidates)}")
    if len(candidates):
        print("[top candidates]")
        print(candidates.head(5).to_string(index=False))
    else:
        print("[warn] 没有因子通过阈值，可下调筛选条件或补充数据。")


if __name__ == "__main__":
    main()

