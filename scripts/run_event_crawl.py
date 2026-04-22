from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.event_crawler import export_event_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crawl and normalize external event sources for backtesting.")
    parser.add_argument("--config", type=str, default="configs/event_sources.yaml", help="Path to event source yaml.")
    parser.add_argument("--bars-path", type=str, default="", help="Optional bar data csv for signal alignment.")
    parser.add_argument(
        "--bars-timestamp-col",
        type=str,
        default="timestamp",
        help="Timestamp column name in bars-path.",
    )
    parser.add_argument(
        "--proxy-url",
        type=str,
        default="http://127.0.0.1:7897",
        help="Optional proxy url for HTTP(S) crawling. Default points to local proxy 7897.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.proxy_url:
        os.environ["AI_FACTOR_FACTORY_PROXY"] = args.proxy_url
    events, signals, manifest = export_event_artifacts(
        args.config,
        bars_path=args.bars_path or None,
        bars_timestamp_col=args.bars_timestamp_col,
    )
    print(f"[done] events rows={len(events)}")
    if signals is not None:
        print(f"[done] signals rows={len(signals)}")
    print(f"[done] manifest={manifest['events_path']}")


if __name__ == "__main__":
    main()
