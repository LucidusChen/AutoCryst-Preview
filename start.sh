#!/bin/sh
# One-command out-of-the-box launcher for AutoCryst Scientific Crystallography Workbench.
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

NEED_SYNC=0
if [ ! -x "$REPO/.venv/bin/python" ]; then
    NEED_SYNC=1
fi
for arg in "$@"; do
    if [ "$arg" = "--sync" ]; then
        NEED_SYNC=1
    fi
done

if [ "$NEED_SYNC" -eq 1 ]; then
    sh "$REPO/scripts/bootstrap.sh"
fi

# Strip --sync before forwarding args to launch_workbench.sh
ARGS=""
for arg in "$@"; do
    if [ "$arg" != "--sync" ]; then
        ARGS="$ARGS $arg"
    fi
done

# shellcheck disable=SC2086
exec sh "$REPO/scripts/launch_workbench.sh" $ARGS
