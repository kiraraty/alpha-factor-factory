#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_FILE="$ROOT/outputs/react_daily_report.log"
PYTHON_BIN="${VENV_PYTHON:-$ROOT/.venv/bin/python}"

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

"$PYTHON_BIN" "$ROOT/scripts/build_react_daily_report.py" \
  --outputs-dir "$ROOT/outputs" \
  >> "$LOG_FILE" 2>&1
