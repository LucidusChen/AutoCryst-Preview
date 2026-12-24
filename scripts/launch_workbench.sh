#!/bin/sh
# Launch the CrystalX Scientific Crystallography Workbench (FastAPI + React/WebGL SPA)
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON="$REPO/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "Project Python missing at $PYTHON" >&2
    exit 2
fi
export CRYSTALX_REPO="$REPO"
export CRYSTALX_WORKBENCH_ROOT="${CRYSTALX_WORKBENCH_ROOT:-$REPO/runs/workbench}"
export CRYSTALX_UI_DIST="$REPO/crystalx_ui/dist"
export PYTHONPATH="$REPO/crystalx_core/src:$REPO/crystalx_api/src:$REPO/crystalx_native_tools/src${PYTHONPATH:+:$PYTHONPATH}"
HOST="${CRYSTALX_HOST:-127.0.0.1}"
PORT="${CRYSTALX_PORT:-8765}"
echo "Starting CrystalX Scientific Crystallography Workbench at http://${HOST}:${PORT}/"
exec "$PYTHON" -m crystalx_api.cli --host "$HOST" --port "$PORT" "$@"
