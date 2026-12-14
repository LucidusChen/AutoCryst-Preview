#!/bin/sh
# Create or repair the local development environment, then prove its CLI works.
#
# This script is deliberately local-only. It may download normal Python dependencies through pip,
# but it never downloads model weights and never runs SHELX, PLATON, or any other crystallographic
# executable.
#
# Usage from the repository root:
#   sh crystalx_core/scripts/bootstrap_dev.sh
#
# Optional overrides:
#   PYTHON=/path/to/python3 CRYSTALX_VENV=/path/to/venv sh crystalx_core/scripts/bootstrap_dev.sh

set -eu

REPO=$(cd "$(dirname "$0")/../.." && pwd)
CORE="$REPO/crystalx_core"
VENV="${CRYSTALX_VENV:-$REPO/.venv}"
PYTHON="${PYTHON:-python3}"

if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating virtual environment: $VENV"
    "$PYTHON" -m venv "$VENV"
fi

# Python 3.12 on macOS deliberately skips .pth files carrying the UF_HIDDEN flag. A Finder-hidden
# .venv can pass that flag to the editable-install .pth file, making the installed `crystalx`
# command fail to import the package. Clear the flag before and after pip writes site-packages.
repair_macos_hidden_flags() {
    if [ "$(uname -s)" = "Darwin" ] && command -v chflags >/dev/null 2>&1; then
        chflags -R nohidden "$VENV"
    fi
}

repair_macos_hidden_flags

echo "Installing editable development package"
# A working development venv already has the build backend, so avoid an unnecessary network fetch
# for setuptools. A fresh venv without it will fail with pip's normal, explicit guidance instead
# of silently installing a different package.
"$VENV/bin/python" -m pip install --no-build-isolation -e "$CORE[dev,geo]"
repair_macos_hidden_flags

echo "Verifying import and console command"
"$VENV/bin/python" -c "import crystalx_core; print('crystalx-core', crystalx_core.__version__)"
"$VENV/bin/crystalx" --version

echo "Development environment ready. No crystallographic executable was run."
