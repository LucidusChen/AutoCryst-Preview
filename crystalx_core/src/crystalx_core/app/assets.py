"""Asset discovery, SHA-256 verification, and cache management for neural weights and upstream models.

This module uses only the Python standard library so ``crystalx-core`` remains zero-dependency.
No third-party weights or upstream source trees are bundled inside this repository; users fetch
them explicitly into ``~/.cache/crystalx/`` (or point to an existing local checkout via environment
variables) and every file is SHA-256 verified before use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request
from typing import Any, Literal

from crystalx_core.app.graphai_phasing import GRAPHAI_MODELS, default_graphai_cache_dir
from crystalx_core.app.reconstruction_runtime_inference import (
    OFFICIAL_HEAVY_REVISION,
    OFFICIAL_HEAVY_SHA256,
    OFFICIAL_HYDRO_SHA256,
)
from crystalx_core.workspace.hashing import sha256_file

__all__ = [
    "AssetSpec",
    "CRYSTALX_WEIGHT_SPECS",
    "CRYSTALX_UPSTREAM_REPO_URL",
    "CRYSTALX_UPSTREAM_ARCHIVE_URL",
    "default_cache_root",
    "default_weights_cache_dir",
    "default_inference_repo_cache_dir",
    "resolve_crystalx_source_root",
    "resolve_crystalx_checkpoint",
    "download_verified_file",
    "install_crystalx_upstream_source",
    "inspect_environment",
]


@dataclass(frozen=True)
class AssetSpec:
    name: str
    filename: str
    url: str
    sha256: str
    license_note: str


CRYSTALX_UPSTREAM_REPO_URL = "https://github.com/InternScience/CrystalX"
CRYSTALX_UPSTREAM_GITHUB_COMMIT = "7a4cf5bf3fb49c7c44ec8478e1c30e0532049ef4"
CRYSTALX_UPSTREAM_ARCHIVE_URL = (
    f"https://github.com/InternScience/CrystalX/archive/{CRYSTALX_UPSTREAM_GITHUB_COMMIT}.tar.gz"
)

CRYSTALX_WEIGHT_SPECS: dict[str, AssetSpec] = {
    "heavy": AssetSpec(
        name="crystalx-heavy",
        filename="crystalx-heavy.pth",
        url="https://huggingface.co/Kaipengm2/CrystalX/resolve/main/crystalx-heavy.pth",
        sha256=OFFICIAL_HEAVY_SHA256,
        license_note="Upstream CrystalX (InternScience / Kaipengm2, JACS DOI: 10.1021/jacs.5c21832)",
    ),
    "hydro": AssetSpec(
        name="crystalx-hydro",
        filename="crystalx-hydro.pth",
        url="https://huggingface.co/Kaipengm2/CrystalX/resolve/main/crystalx-hydro.pth",
        sha256=OFFICIAL_HYDRO_SHA256,
        license_note="Upstream CrystalX (InternScience / Kaipengm2, JACS DOI: 10.1021/jacs.5c21832)",
    ),
}


def resolve_weight_url(spec: AssetSpec) -> str:
    """Return the download URL for ``spec``, honoring ``$HF_ENDPOINT`` for Hugging Face mirrors."""
    endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if endpoint and spec.url.startswith("https://huggingface.co/"):
        return endpoint + spec.url[len("https://huggingface.co") :]
    return spec.url

_REQUIRED_INFERENCE_MARKER = Path("crystalx_infer/models/torchmd_et.py")


def default_cache_root() -> Path:
    """Return the user cache root (``$CRYSTALX_CACHE_DIR`` or ``~/.cache/crystalx``)."""
    env = os.environ.get("CRYSTALX_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "crystalx"


def default_weights_cache_dir() -> Path:
    return default_cache_root() / "weights"


def default_inference_repo_cache_dir() -> Path:
    return default_cache_root() / "inference_repo"


def _is_valid_inference_repo(path: Path) -> bool:
    return path.is_dir() and (path / _REQUIRED_INFERENCE_MARKER).is_file()


def resolve_crystalx_source_root(repository: Path | None = None) -> Path | None:
    """Locate the user-installed upstream CrystalX ``inference_repo`` directory.

    Search order:
      1. ``$CRYSTALX_INFERENCE_REPO`` environment variable
      2. ``<repository>/crystalx_engine/inference_repo`` (local development checkout)
      3. ``~/.cache/crystalx/inference_repo`` (standard user cache)
    """
    candidates: list[Path] = []
    env_root = os.environ.get("CRYSTALX_INFERENCE_REPO", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser())
    if repository is not None:
        candidates.append(Path(repository) / "crystalx_engine" / "inference_repo")
    candidates.append(default_inference_repo_cache_dir())

    for candidate in candidates:
        if _is_valid_inference_repo(candidate):
            return candidate.resolve()
    return None


def resolve_crystalx_checkpoint(
    kind: Literal["heavy", "hydro"],
    *,
    repository: Path | None = None,
    explicit: Path | None = None,
) -> Path | None:
    """Locate ``crystalx-heavy.pth`` or ``crystalx-hydro.pth`` without bundling weights in git.

    Search order:
      1. ``explicit`` path if supplied by the caller
      2. ``$CRYSTALX_HEAVY_WEIGHTS`` or ``$CRYSTALX_HYDRO_WEIGHTS``
      3. ``$CRYSTALX_WEIGHTS_DIR/<filename>``
      4. ``<resolved_source_root>/weights/<filename>``
      5. ``~/.cache/crystalx/weights/<filename>``
      6. ``<repository>/crystalx_engine/inference_repo/weights/<filename>``
    """
    if kind not in CRYSTALX_WEIGHT_SPECS:
        raise ValueError(f"Unknown checkpoint kind {kind!r}; expected 'heavy' or 'hydro'")
    if explicit is not None:
        return Path(explicit).expanduser().resolve()

    filename = CRYSTALX_WEIGHT_SPECS[kind].filename
    candidates: list[Path] = []

    env_specific = os.environ.get(f"CRYSTALX_{kind.upper()}_WEIGHTS", "").strip()
    if env_specific:
        candidates.append(Path(env_specific).expanduser())

    env_dir = os.environ.get("CRYSTALX_WEIGHTS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / filename)

    src_root = resolve_crystalx_source_root(repository)
    if src_root is not None:
        candidates.append(src_root / "weights" / filename)

    candidates.append(default_weights_cache_dir() / filename)

    if repository is not None:
        candidates.append(Path(repository) / "crystalx_engine" / "inference_repo" / "weights" / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def download_verified_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str,
    timeout_s: float = 120.0,
) -> Path:
    """Download ``url`` to ``dest`` atomically and verify its SHA-256 digest before installing."""
    dest = Path(dest).expanduser()
    expected = expected_sha256.strip().lower()
    if dest.is_file():
        actual = sha256_file(dest)
        if actual == expected:
            return dest.resolve()

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        hasher = hashlib.sha256()
        req = urllib.request.Request(url, headers={"User-Agent": "CrystalX-Workbench/1.0"})
        with os.fdopen(fd, "wb") as out_fh, urllib.request.urlopen(req, timeout=timeout_s) as resp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                out_fh.write(chunk)
        actual = hasher.hexdigest()
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected}, got {actual}"
            )
        os.replace(tmp_path, dest)
        return dest.resolve()
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def install_crystalx_upstream_source(
    dest: Path | None = None,
    *,
    local_source: Path | None = None,
    timeout_s: float = 120.0,
) -> Path:
    """Install the audited upstream ``inference_repo`` snapshot into the user cache.

    If ``local_source`` is supplied, copies from that existing local checkout (no network).
    Otherwise downloads the pinned GitHub revision tarball and extracts only ``inference_repo/``.
    """
    target = Path(dest or default_inference_repo_cache_dir()).expanduser()
    if local_source is not None:
        src = Path(local_source).expanduser().resolve()
        if not _is_valid_inference_repo(src):
            raise ValueError(f"Not a valid CrystalX inference_repo directory: {src}")
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src,
            target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "weights"),
        )
        return target.resolve()

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as tmp_dir:
        tmp = Path(tmp_dir)
        tarball = tmp / "crystalx-upstream.tar.gz"
        req = urllib.request.Request(
            CRYSTALX_UPSTREAM_ARCHIVE_URL,
            headers={"User-Agent": "CrystalX-Workbench/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tarball.open("wb") as fh:
            shutil.copyfileobj(resp, fh)
        extract_dir = tmp / "extracted"
        extract_dir.mkdir()
        with tarfile.open(tarball, "r:gz") as tf:
            members = [
                m
                for m in tf.getmembers()
                if "/inference_repo/" in m.name and not m.name.startswith("/") and ".." not in Path(m.name).parts
            ]
            if not members:
                raise ValueError("Upstream archive did not contain inference_repo/")
            for member in members:
                if member.issym() or member.islnk():
                    continue
                tf.extract(member, path=extract_dir)
        candidates = list(extract_dir.glob("*/inference_repo"))
        if not candidates or not _is_valid_inference_repo(candidates[0]):
            raise ValueError("Extracted upstream archive is missing crystalx_infer/models/torchmd_et.py")
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(candidates[0]), str(target))
    return target.resolve()


def _pkg_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def inspect_environment(
    *,
    repository: Path | None = None,
    toolbox: Path | None = None,
) -> dict[str, Any]:
    """Collect a zero-network readiness report covering tools, Python packages, and cached weights."""
    from crystalx_core.tools.resolver import ResolverConfig, ToolResolver

    tb = toolbox
    if tb is None:
        env_tb = os.environ.get("CRYSTALX_TOOLBOX", "").strip()
        if env_tb:
            tb = Path(env_tb).expanduser()
        elif repository is not None and (Path(repository) / "toolbox").is_dir():
            tb = Path(repository) / "toolbox"
    report = ToolResolver(ResolverConfig(toolbox_dir=tb)).resolve_all()

    graphai_dir = default_graphai_cache_dir()
    graphai_status: dict[str, dict[str, Any]] = {}
    for name, spec in GRAPHAI_MODELS.items():
        path = graphai_dir / spec.filename
        exists = path.is_file()
        graphai_status[name] = {
            "ready": exists,
            "path": str(path),
            "expected_sha256": spec.sha256,
            "url": spec.url,
        }

    src_root = resolve_crystalx_source_root(repository)
    heavy_ckpt = resolve_crystalx_checkpoint("heavy", repository=repository)
    hydro_ckpt = resolve_crystalx_checkpoint("hydro", repository=repository)

    torch_avail = _pkg_available("torch")
    mps_avail = False
    cuda_avail = False
    if torch_avail:
        try:
            import torch

            mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            cuda_avail = bool(torch.cuda.is_available())
        except Exception:
            pass

    return {
        "host": {
            "system": report.host.system,
            "arch": report.host.arch.value,
            "rosetta_available": report.host.rosetta_available,
        },
        "cache_root": str(default_cache_root()),
        "packages": {
            "torch": torch_avail,
            "mps_available": mps_avail,
            "cuda_available": cuda_avail,
            "gemmi": _pkg_available("gemmi"),
            "numpy": _pkg_available("numpy"),
            "scipy": _pkg_available("scipy"),
            "fastapi": _pkg_available("fastapi"),
            "crystalx_engine_apple_silicon": _pkg_available("crystalx_engine_apple_silicon"),
            "crystalx_native_tools": _pkg_available("crystalx_native_tools"),
            "crystalx_api": _pkg_available("crystalx_api"),
        },
        "tools": {
            name: {
                "usable": res.is_usable,
                "diagnostic": res.diagnostic.kind.value,
                "path": str(res.identity.path) if res.identity else None,
            }
            for name, res in sorted(report.resolutions.items())
        },
        "graphai": graphai_status,
        "crystalx_upstream": {
            "inference_repo_ready": src_root is not None,
            "inference_repo_path": str(src_root) if src_root else str(default_inference_repo_cache_dir()),
            "heavy_weights_ready": heavy_ckpt is not None and heavy_ckpt.is_file(),
            "heavy_weights_path": str(heavy_ckpt) if heavy_ckpt else str(default_weights_cache_dir() / "crystalx-heavy.pth"),
            "hydro_weights_ready": hydro_ckpt is not None and hydro_ckpt.is_file(),
            "hydro_weights_path": str(hydro_ckpt) if hydro_ckpt else str(default_weights_cache_dir() / "crystalx-hydro.pth"),
        },
        "weight_specs": {k: asdict(v) for k, v in CRYSTALX_WEIGHT_SPECS.items()},
    }
