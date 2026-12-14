"""Supervised, bounded native-worker transport, with independent provenance."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from typing import Callable
import uuid

PROTOCOL = "autocryst-native-1"
REQUEST_LIMIT = 16 * 1024 * 1024
RESPONSE_LIMIT = 32 * 1024 * 1024
STDERR_LIMIT = 2 * 1024 * 1024


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

@dataclass(frozen=True)
class NativeEnvironment:
    # Chosen by trusted host configuration, never a path from a Web request.
    prefix: Path
    lock_sha256: str
    python_sha256: str
    package_manifest_sha256: str
    require_arm64: bool = True

    @property
    def python(self):
        return self.prefix / "bin" / "python3.12"

    def verify(self):
        prefix = self.prefix.resolve(strict=True)
        python = self.python.resolve(strict=True)
        if not python.is_relative_to(prefix) or sha256(python) != self.python_sha256:
            raise ValueError("native_environment_python_pin_mismatch")
        if len(self.lock_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.lock_sha256):
            raise ValueError("native_environment_lock_invalid")
        if package_manifest(prefix) != self.package_manifest_sha256:
            raise ValueError("native_environment_package_manifest_mismatch")
        return python


def package_manifest(prefix: Path) -> str:
    rows = [(p.name, sha256(p)) for p in sorted((prefix / "conda-meta").glob("*.json"))]
    if not rows:
        raise ValueError("native_environment_package_metadata_missing")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def source_manifest() -> str:
    rows = [(p.name, sha256(p)) for p in sorted(Path(__file__).parent.glob("*.py"))]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _stop(process):
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=5)


@dataclass(frozen=True)
class EngineInvocationRecord:
    invocation_id: str
    engine: str
    operation: str
    environment_lock_sha256: str
    package_manifest_sha256: str
    python_sha256: str
    source_sha256: str
    request_sha256: str
    response_sha256: str
    stderr_sha256: str
    elapsed_seconds: float
    exit_code: int
    phase: str
    stop_code: str | None
    architecture: str | None


class NativeWorker:
    def __init__(self, environment: NativeEnvironment, *, expected_source_sha256: str | None = None):
        self.environment = environment
        self.expected_source_sha256 = expected_source_sha256

    def execute(self, operation: str, model_text: str, hkl_text: str, *, parameters=None,
                timeout_seconds: float = 60, cancelled: Callable[[], bool] = lambda: False,
                evidence_root: Path | None = None):
        if not 0 < timeout_seconds <= 3600:
            raise ValueError("native_invalid_timeout")
        python = self.environment.verify()
        frozen_source = source_manifest()
        if self.expected_source_sha256 is not None and frozen_source != self.expected_source_sha256:
            raise ValueError("native_source_differs_from_run_pin")
        request = json.dumps(dict(protocol=PROTOCOL, operation=operation, model_text=model_text,
                                  hkl_text=hkl_text, parameters=parameters or {}),
                             allow_nan=False, separators=(",", ":")).encode()
        if len(request) > REQUEST_LIMIT:
            raise ValueError("native_request_size_limit")
        if cancelled():
            return {"phase": "cancelled", "stop_code": "native_cancelled_before_start"}, None
        source_root = Path(__file__).resolve().parents[2]
        bootstrap = ("import sys,runpy;sys.path.insert(0," + repr(str(source_root)) + ");"
                     "runpy.run_module('crystalx_core.native_engine.worker',run_name='__main__')")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("PYTHON", "DYLD_", "LD_"))}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1")
        started = time.monotonic()
        termination = None
        with tempfile.TemporaryDirectory(prefix="autocryst-native-") as scratch:
            root = Path(scratch)
            (root / "request.json").write_bytes(request)
            with (root / "request.json").open("rb") as stdin, (root / "response.json").open("wb") as stdout, (root / "worker.stderr").open("wb") as stderr:
                process = subprocess.Popen([str(python), "-I", "-B", "-c", bootstrap],
                                           stdin=stdin, stdout=stdout, stderr=stderr, env=env,
                                           cwd=root, start_new_session=(os.name == "posix"))
                try:
                    while process.poll() is None:
                        if cancelled():
                            termination = "native_cancelled"
                        elif time.monotonic() - started > timeout_seconds:
                            termination = "native_worker_timeout"
                        elif (root / "response.json").stat().st_size > RESPONSE_LIMIT or (root / "worker.stderr").stat().st_size > STDERR_LIMIT:
                            termination = "native_transport_size_limit"
                        if termination:
                            _stop(process)
                            break
                        time.sleep(0.02)
                finally:
                    _stop(process)
            with (root / "response.json").open("rb") as f:
                raw = f.read(RESPONSE_LIMIT + 1)
            with (root / "worker.stderr").open("rb") as f:
                diagnostics = f.read(STDERR_LIMIT + 1)
        if len(raw) > RESPONSE_LIMIT or len(diagnostics) > STDERR_LIMIT:
            termination = "native_transport_size_limit"
        if source_manifest() != frozen_source:
            termination = "native_source_changed_during_invocation"
        # Check pins again, rather than quietly using a mutable environment.
        self.environment.verify()
        if termination:
            response = {"phase": "cancelled" if termination == "native_cancelled" else "blocked",
                        "stop_code": termination}
        elif process.returncode != 0:
            response = {"phase": "error", "stop_code": "native_worker_process_failed"}
        else:
            try:
                response = json.loads(raw)
                if response.get("protocol") != PROTOCOL or response.get("engine") != "cctbx_native":
                    raise ValueError("protocol mismatch")
                if self.environment.require_arm64 and response.get("machine") not in {"arm64", "aarch64"}:
                    response = {"phase": "blocked", "stop_code": "native_worker_not_arm64"}
            except (ValueError, AttributeError):
                response = {"phase": "error", "stop_code": "native_invalid_worker_response"}
        record = EngineInvocationRecord(
            uuid.uuid4().hex, "cctbx_native", operation, self.environment.lock_sha256,
            self.environment.package_manifest_sha256, self.environment.python_sha256,
            frozen_source, hashlib.sha256(request).hexdigest(), hashlib.sha256(raw).hexdigest(),
            hashlib.sha256(diagnostics).hexdigest(), time.monotonic() - started,
            process.returncode, response["phase"], response.get("stop_code"), response.get("machine"))
        if evidence_root is not None:
            evidence_root.mkdir(parents=True, exist_ok=False)
            (evidence_root / "request.json").write_bytes(request)
            (evidence_root / "response.json").write_bytes(raw)
            (evidence_root / "worker.stderr").write_bytes(diagnostics)
            (evidence_root / "invocation.json").write_text(json.dumps(asdict(record), indent=2) + "\n")
        return response, record
