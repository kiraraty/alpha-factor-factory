from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_factory.orchestrator import load_runtime_config, safe_run_cycle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run automated AI factor factory loop.")
    parser.add_argument("--config", type=str, default="configs/factory.yaml", help="Path to config yaml.")
    parser.add_argument(
        "--run-once",
        action="store_true",
        help="Run a single cycle then exit.",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=0,
        help="Stop after N cycles in scheduler mode (0 means infinite).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime_cfg = load_runtime_config(args.config)

    if args.run_once:
        result = safe_run_cycle(runtime_cfg, trigger_type="manual_once")
        print(result)
        return

    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "缺少 APScheduler。请先执行: pip install -r requirements.txt，"
            "或使用 --run-once 先跑单轮。"
        ) from exc

    scheduler = BlockingScheduler(timezone="UTC")
    cycle_count = {"n": 0}
    stopped = {"flag": False}

    def job() -> None:
        if stopped["flag"]:
            return
        cycle_count["n"] += 1
        result = safe_run_cycle(runtime_cfg, trigger_type="scheduler")
        print(f"[cycle={cycle_count['n']}] {result}")
        if args.max_cycles > 0 and cycle_count["n"] >= args.max_cycles:
            stopped["flag"] = True
            if scheduler.running:
                scheduler.shutdown(wait=False)

    scheduler.add_job(
        job,
        trigger="interval",
        minutes=runtime_cfg.automation.interval_minutes,
        next_run_time=None,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=300,
    )

    # 启动前先跑一轮。
    job()

    def _handle_signal(signum, _frame):
        print(f"[signal] received {signum}, shutting down scheduler...")
        stopped["flag"] = True
        if scheduler.running:
            scheduler.shutdown(wait=False)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    if not stopped["flag"]:
        scheduler.start()


if __name__ == "__main__":
    main()
