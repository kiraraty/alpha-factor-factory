from __future__ import annotations

import argparse
import atexit
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUTOPILOT_SCRIPT = ROOT / "scripts" / "run_react_autopilot.py"


def _now_iso_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _acquire_pid_file(pid_file: Path) -> None:
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    if pid_file.exists():
        old = pid_file.read_text(encoding="utf-8").strip()
        try:
            old_pid = int(old)
        except ValueError:
            old_pid = 0
        if old_pid > 0 and _is_pid_alive(old_pid):
            raise SystemExit(f"已有持续任务在运行 (pid={old_pid})，pid文件: {pid_file}")
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    def _cleanup() -> None:
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except Exception:
            pass

    atexit.register(_cleanup)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ReAct autopilot in continuous loop.")
    parser.add_argument("--interval-minutes", type=float, default=30.0, help="Interval between cycles.")
    parser.add_argument("--max-cycles", type=int, default=0, help="0 means infinite.")
    parser.add_argument("--run-immediately", action="store_true", help="Run first cycle immediately.")
    parser.add_argument("--pid-file", type=str, default="outputs/react_continuous.pid")
    parser.add_argument("--state-file", type=str, default="outputs/react_continuous_state.json")
    parser.add_argument("--log-dir", type=str, default="outputs/react_continuous_logs")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--autopilot-script", type=str, default=str(AUTOPILOT_SCRIPT))
    parser.add_argument(
        "--autopilot-args",
        type=str,
        required=True,
        help="Arguments forwarded to run_react_autopilot.py, e.g. \"--data-dir ... --symbols BTC,ETH ...\"",
    )
    parser.add_argument(
        "--allow-env-proxy",
        action="store_true",
        help="By default, this loop clears HTTP(S)_PROXY env vars for direct connections.",
    )
    return parser.parse_args()


def _clean_env(allow_env_proxy: bool) -> dict[str, str]:
    env = dict(os.environ)
    if allow_env_proxy:
        return env
    for key in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"]:
        env[key] = ""
    return env


def _extract_output_dir(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("output="):
            return line.replace("output=", "", 1).strip()
    return None


def _write_state(state_file: Path, payload: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json_file(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def main() -> None:
    args = parse_args()
    pid_file = (ROOT / args.pid_file).resolve() if not Path(args.pid_file).is_absolute() else Path(args.pid_file)
    state_file = (ROOT / args.state_file).resolve() if not Path(args.state_file).is_absolute() else Path(args.state_file)
    log_dir = (ROOT / args.log_dir).resolve() if not Path(args.log_dir).is_absolute() else Path(args.log_dir)
    autopilot_script = Path(args.autopilot_script).resolve()
    if not autopilot_script.exists():
        raise SystemExit(f"autopilot script not found: {autopilot_script}")

    _acquire_pid_file(pid_file)
    log_dir.mkdir(parents=True, exist_ok=True)

    stop = {"flag": False}

    def _handle_signal(signum, _frame) -> None:
        print(f"[signal] {signum} received, will stop after current cycle.")
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    cycle = 0
    last_status = "init"
    last_state_payload: dict | None = None
    interval_sec = max(args.interval_minutes * 60.0, 1.0)
    cmd = [args.python_bin, str(autopilot_script), *shlex.split(args.autopilot_args)]
    env = _clean_env(args.allow_env_proxy)

    print("[react-continuous] started")
    print("[react-continuous] cmd:", " ".join(cmd))
    print("[react-continuous] interval_minutes:", args.interval_minutes)
    print("[react-continuous] pid_file:", pid_file)
    print("[react-continuous] state_file:", state_file)
    print("[react-continuous] log_dir:", log_dir)

    while not stop["flag"]:
        if cycle > 0 or args.run_immediately:
            cycle += 1
            started = _now_iso_utc()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"cycle_{cycle:04d}_{stamp}.log"
            print(f"[cycle={cycle}] starting at {started}")

            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            merged_log = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
            log_file.write_text(merged_log, encoding="utf-8")
            output_dir = _extract_output_dir(merged_log)
            manifest_path = Path(output_dir) / "manifest.json" if output_dir else None
            manifest = _read_json_file(manifest_path) if manifest_path else None

            ended = _now_iso_utc()
            last_status = "ok" if proc.returncode == 0 else "failed"
            state_payload = {
                "updated_at_utc": ended,
                "running": not stop["flag"],
                "cycle": cycle,
                "last_status": last_status,
                "last_return_code": proc.returncode,
                "last_started_utc": started,
                "last_ended_utc": ended,
                "last_output_dir": output_dir,
                "last_log_file": str(log_file),
                "autopilot_cmd": cmd,
            }
            if manifest:
                state_payload["last_manifest"] = {
                    "proposal_mode": manifest.get("proposal_mode"),
                    "react_rounds": manifest.get("react_rounds"),
                    "symbols": manifest.get("symbols"),
                    "timeframe_minutes": manifest.get("timeframe_minutes"),
                    "horizon_bars": manifest.get("horizon_bars"),
                    "strategy_memory": manifest.get("strategy_memory"),
                    "search_policy": manifest.get("search_policy"),
                    "vector_memory": manifest.get("vector_memory"),
                }
            last_state_payload = state_payload
            _write_state(state_file, state_payload)
            print(
                f"[cycle={cycle}] done status={last_status} rc={proc.returncode} output_dir={output_dir} log={log_file}"
            )

            if args.max_cycles > 0 and cycle >= args.max_cycles:
                print(f"[react-continuous] reached max_cycles={args.max_cycles}, stopping.")
                break

            if stop["flag"]:
                break

            sleep_until = time.time() + interval_sec
            while time.time() < sleep_until:
                if stop["flag"]:
                    break
                time.sleep(min(5.0, max(0.1, sleep_until - time.time())))
            continue

        # run_immediately=False 且是首轮，先等待一个间隔再执行
        sleep_until = time.time() + interval_sec
        while time.time() < sleep_until:
            if stop["flag"]:
                break
            time.sleep(min(5.0, max(0.1, sleep_until - time.time())))

    final_state = {
        "updated_at_utc": _now_iso_utc(),
        "running": False,
        "cycle": cycle,
        "last_status": last_status,
    }
    if last_state_payload:
        for key in [
            "last_return_code",
            "last_started_utc",
            "last_ended_utc",
            "last_output_dir",
            "last_log_file",
            "autopilot_cmd",
            "last_manifest",
        ]:
            if key in last_state_payload:
                final_state[key] = last_state_payload[key]
    _write_state(state_file, final_state)
    print("[react-continuous] stopped")


if __name__ == "__main__":
    main()
