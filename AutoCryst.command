#!/bin/sh
# macOS Finder double-click launcher for AutoCryst Scientific Crystallography Workbench.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$REPO"
HOST="${CRYSTALX_HOST:-127.0.0.1}"
PORT="${CRYSTALX_PORT:-8765}"
URL="http://${HOST}:${PORT}/"

# Open default browser once the local server responds
(
    i=0
    while [ "$i" -lt 60 ]; do
        if command -v curl >/dev/null 2>&1 && curl -fsS "${URL}api/health" >/dev/null 2>&1; then
            open "$URL" >/dev/null 2>&1 || true
            break
        fi
        sleep 1
        i=$((i + 1))
    done
) &

exec sh "$REPO/start.sh" --host "$HOST" --port "$PORT"
