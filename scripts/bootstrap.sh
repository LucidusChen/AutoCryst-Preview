#!/bin/sh
# Out-of-the-box environment bootstrapper for AutoCryst (preview).
# Creates a self-contained .venv/ from uv.lock (auto-installing Python 3.12 if needed)
# and optionally fetches SHA-256 verified neural weights into ~/.cache/crystalx/.
set -eu

REPO=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$REPO"

OFFLINE=0
SKIP_WEIGHTS=0
WITH_DEV=0
for arg in "$@"; do
    case "$arg" in
        --offline) OFFLINE=1 ;;
        --skip-weights) SKIP_WEIGHTS=1 ;;
        --dev) WITH_DEV=1 ;;
        -h|--help)
            echo "Usage: sh scripts/bootstrap.sh [--offline] [--skip-weights] [--dev]"
            exit 0
            ;;
    esac
done

export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

find_uv() {
    command -v uv 2>/dev/null || true
}

UV_BIN=$(find_uv)
if [ -z "$UV_BIN" ] && [ "$OFFLINE" -eq 0 ]; then
    if command -v curl >/dev/null 2>&1; then
        echo "[AutoCryst] 'uv' not found; installing uv into ~/.local/bin ..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
        UV_BIN=$(find_uv)
    fi
fi

if [ -n "$UV_BIN" ]; then
    echo "[AutoCryst] Syncing locked Python 3.12 environment via uv ($UV_BIN)..."
    SYNC_ARGS="--frozen"
    if [ "$WITH_DEV" -eq 0 ]; then
        SYNC_ARGS="$SYNC_ARGS --no-dev"
    fi
    if [ "$OFFLINE" -eq 1 ]; then
        SYNC_ARGS="$SYNC_ARGS --offline"
    fi
    # shellcheck disable=SC2086
    "$UV_BIN" sync $SYNC_ARGS
else
    echo "[AutoCryst] Falling back to python3 -m venv + pip..."
    PY3=$(command -v python3 || true)
    if [ -z "$PY3" ]; then
        echo "Error: neither 'uv' nor 'python3' was found on PATH." >&2
        exit 2
    fi
    if [ ! -x "$REPO/.venv/bin/python" ]; then
        "$PY3" -m venv "$REPO/.venv"
    fi
    "$REPO/.venv/bin/python" -m pip install --upgrade pip
    "$REPO/.venv/bin/python" -m pip install -e "$REPO/crystalx_core[geo]"         -e "$REPO/crystalx_engine_apple_silicon"         -e "$REPO/crystalx_native_tools"         -e "$REPO/crystalx_api[density]"
fi

if [ "$SKIP_WEIGHTS" -eq 0 ] && [ "$OFFLINE" -eq 0 ]; then
    echo "[AutoCryst] Checking SHA-256 verified MIT GraPhAI-v1 (10-v1) phasing weights..."
    "$REPO/.venv/bin/crystalx" setup --graphai 10-v1 >/dev/null ||         echo "[AutoCryst] Warning: could not download GraPhAI 10-v1 right now (run '.venv/bin/crystalx setup --graphai 10-v1' later)."

    echo "[AutoCryst] Checking upstream CrystalX heavy/hydro assets (non-fatal if offline/firewalled)..."
    if ! "$REPO/.venv/bin/crystalx" setup --weights --crystalx-upstream >/dev/null 2>&1; then
        echo "[AutoCryst] Note: upstream CrystalX checkpoints were not fetched automatically."
        echo "            Retry later with: .venv/bin/crystalx setup --weights --crystalx-upstream"
        echo "            Or via mirror:    HF_ENDPOINT=https://hf-mirror.com .venv/bin/crystalx setup --weights --crystalx-upstream"
    fi
fi

echo ""
"$REPO/.venv/bin/crystalx" setup
