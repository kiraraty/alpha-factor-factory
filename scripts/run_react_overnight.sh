#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$ROOT/.env"
LOOP_LOG="$ROOT/outputs/react_overnight.log"
REPORT_LOG="$ROOT/outputs/react_daily_report.log"
LOOP_PID_FILE="$ROOT/outputs/react_overnight.pid"
REPORT_PID_FILE="$ROOT/outputs/react_daily_report.pid"

if [[ -f "$ENV_FILE" ]]; then
  source "$ENV_FILE"
fi

export HTTPS_PROXY=
export HTTP_PROXY=
export ALL_PROXY=
export https_proxy=
export http_proxy=
export all_proxy=
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/outputs"

target_epoch="$(
  python3 - <<'PY'
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

now = datetime.now(ZoneInfo("Asia/Shanghai"))
target = now.replace(hour=9, minute=0, second=0, microsecond=0)
if now >= target:
    target = target + timedelta(days=1)
print(int(target.timestamp()))
PY
)"

target_readable="$(
  python3 - <<'PY'
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

now = datetime.now(ZoneInfo("Asia/Shanghai"))
target = now.replace(hour=9, minute=0, second=0, microsecond=0)
if now >= target:
    target = target + timedelta(days=1)
print(target.strftime("%Y-%m-%d %H:%M:%S %Z"))
PY
)"

run_cycle_loop() {
  echo "[$(date '+%F %T')] overnight loop start target=${target_readable}" >> "$LOOP_LOG"
  while true; do
    now_epoch="$(date +%s)"
    if (( now_epoch >= target_epoch )); then
      echo "[$(date '+%F %T')] overnight loop stop target reached" >> "$LOOP_LOG"
      break
    fi
    "$ROOT/scripts/run_react_cycle.sh" >> "$LOOP_LOG" 2>&1
    now_epoch="$(date +%s)"
    if (( now_epoch >= target_epoch )); then
      echo "[$(date '+%F %T')] overnight loop stop target reached" >> "$LOOP_LOG"
      break
    fi
    sleep 1800
  done
}

run_report_once() {
  now_epoch="$(date +%s)"
  sleep_sec=$(( target_epoch - now_epoch ))
  if (( sleep_sec > 0 )); then
    sleep "$sleep_sec"
  fi
  echo "[$(date '+%F %T')] daily report start" >> "$REPORT_LOG"
  "$ROOT/scripts/run_react_daily_report.sh" >> "$REPORT_LOG" 2>&1
  echo "[$(date '+%F %T')] daily report done" >> "$REPORT_LOG"
}

run_cycle_loop &
loop_pid=$!
echo "$loop_pid" > "$LOOP_PID_FILE"

run_report_once &
report_pid=$!
echo "$report_pid" > "$REPORT_PID_FILE"

echo "loop_pid=$loop_pid"
echo "report_pid=$report_pid"
echo "report_time=${target_readable}"

wait "$loop_pid" "$report_pid"
