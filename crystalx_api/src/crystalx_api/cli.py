"""CLI launcher for the CrystalX Scientific Crystallography Workbench."""

from __future__ import annotations

import argparse
import os
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="crystalx-workbench",
        description="Launch the CrystalX Scientific Crystallography Workbench (FastAPI + WebGL UI).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--repo", type=Path, default=None, help="Repository root containing toolbox/ and weights/")
    parser.add_argument("--workbench-root", type=Path, default=None, help="Directory for workbench projects and runs")
    parser.add_argument("--open", dest="open_browser", action="store_true", help="Open browser automatically")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn autoreload (development)")
    args = parser.parse_args()

    if args.repo is not None:
        os.environ["CRYSTALX_REPO"] = str(args.repo.resolve())
    if args.workbench_root is not None:
        os.environ["CRYSTALX_WORKBENCH_ROOT"] = str(args.workbench_root.resolve())

    if args.open_browser:
        url = f"http://{args.host}:{args.port}/"

        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(
        "crystalx_api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
