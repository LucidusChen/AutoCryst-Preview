#!/bin/sh
# Double-click launcher (browser + console fallback) for CrystalX Scientific Crystallography Workbench
set -eu
REPO=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -z "${CRYSTALX_PORT:-}" ]; then
    PORT=$("$REPO/.venv/bin/python" -c '
import socket
for p in range(8765, 8791):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", p))
        print(p)
        break
    except OSError:
        pass
    finally:
        s.close()
' || echo 8765)
else
    PORT="$CRYSTALX_PORT"
fi
echo "================================================================"
echo "  CrystalX Scientific Crystallography Workbench (GWEN v2.5)"
echo "  URL: http://127.0.0.1:${PORT}/"
echo "  关闭此窗口或按 Ctrl+C 即可停止后台计算引擎"
echo "================================================================"
exec /bin/sh "$REPO/scripts/launch_workbench.sh" --host 127.0.0.1 --port "$PORT" --open
