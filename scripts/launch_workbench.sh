#!/bin/sh
# Launch the AutoCryst Scientific Crystallography Workbench (FastAPI + prebuilt React/WebGL SPA)
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if [ -x "$REPO/.venv/bin/python" ]; then
    PYTHON="$REPO/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
    PYTHON="uv run python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
else
    echo "Python environment missing. Run 'sh scripts/bootstrap.sh' first." >&2
    exit 2
fi

if [ ! -f "$REPO/crystalx_ui/dist/index.html" ]; then
    if command -v npm >/dev/null 2>&1; then
        echo "Building crystalx_ui frontend bundle..."
        npm --prefix "$REPO/crystalx_ui" ci
        npm --prefix "$REPO/crystalx_ui" run build
    else
        echo "Warning: crystalx_ui/dist missing and npm not found; API will start without static UI." >&2
    fi
fi

export CRYSTALX_REPO="$REPO"
export CRYSTALX_WORKBENCH_ROOT="${CRYSTALX_WORKBENCH_ROOT:-$REPO/runs/workbench}"
export CRYSTALX_UI_DIST="$REPO/crystalx_ui/dist"
HOST="${CRYSTALX_HOST:-127.0.0.1}"
PORT="${CRYSTALX_PORT:-8765}"
echo "Starting AutoCryst Scientific Crystallography Workbench at http://${HOST}:${PORT}/"
# shellcheck disable=SC2086
exec $PYTHON -m crystalx_api.cli --host "$HOST" --port "$PORT" "$@"
