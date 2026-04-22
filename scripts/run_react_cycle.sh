#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$ROOT/.env"
LOG_FILE="$ROOT/outputs/react_cron.log"
LOCK_FILE="$ROOT/outputs/react_cycle.lock"
PYTHON_BIN="${VENV_PYTHON:-$ROOT/.venv/bin/python}"
DATA_DIR="${ALPHA_FACTORY_DATA_DIR:-}"

if [[ -f "$ENV_FILE" ]]; then
  source "$ENV_FILE"
fi

if [[ -z "$DATA_DIR" ]]; then
  echo "ALPHA_FACTORY_DATA_DIR is required" >&2
  exit 1
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

export HTTPS_PROXY=
export HTTP_PROXY=
export ALL_PROXY=
export https_proxy=
export http_proxy=
export all_proxy=
export PYTHONUNBUFFERED=1

# 防重叠：上一轮未结束则跳过本轮。
if [[ -f "$LOCK_FILE" ]]; then
  OLD_PID="$(cat "$LOCK_FILE" 2>/dev/null || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "[$(date '+%F %T')] skip: previous cycle still running pid=${OLD_PID}" >> "$LOG_FILE"
    exit 0
  fi
fi
echo $$ > "$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT INT TERM

"$PYTHON_BIN" "$ROOT/scripts/run_react_autopilot.py" \
  --data-dir "$DATA_DIR" \
  --symbols BTC,ETH \
  --timeframe-minutes 15 \
  --year 2025 \
  --horizon-bars 12 \
  --react-rounds 1 \
  --llm-max-combos 8 \
  --max-turnover 0.03 \
  --walk-forward-splits 3 \
  --no-oos-required \
  >> "$LOG_FILE" 2>&1
