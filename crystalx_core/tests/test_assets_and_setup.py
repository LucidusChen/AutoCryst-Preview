"""Tests for zero-dependency asset discovery, SHA-256 verification, and `crystalx setup` CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from crystalx_core.app.assets import (
    download_verified_file,
    inspect_environment,
    install_crystalx_upstream_source,
    resolve_crystalx_checkpoint,
    resolve_crystalx_source_root,
)
from crystalx_core.cli.main import main as cli_main


def _make_fake_inference_repo(root: Path) -> Path:
    models = root / "crystalx_infer" / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "torchmd_et.py").write_text("# stub\n", encoding="utf-8")
    return root


def test_resolve_source_root_prefers_env_then_repo_then_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_root = tmp_path / "cache"
    repo_root = tmp_path / "repo"
    env_root = tmp_path / "env_repo"

    monkeypatch.setenv("CRYSTALX_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("CRYSTALX_INFERENCE_REPO", raising=False)

    assert resolve_crystalx_source_root(repo_root) is None

    cache_repo = _make_fake_inference_repo(cache_root / "inference_repo")
    assert resolve_crystalx_source_root(repo_root) == cache_repo.resolve()

    local_repo = _make_fake_inference_repo(repo_root / "crystalx_engine" / "inference_repo")
    assert resolve_crystalx_source_root(repo_root) == local_repo.resolve()

    _make_fake_inference_repo(env_root)
    monkeypatch.setenv("CRYSTALX_INFERENCE_REPO", str(env_root))
    assert resolve_crystalx_source_root(repo_root) == env_root.resolve()


def test_resolve_checkpoint_search_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_root = tmp_path / "cache"
    repo_root = tmp_path / "repo"
    monkeypatch.setenv("CRYSTALX_CACHE_DIR", str(cache_root))
    for var in ("CRYSTALX_INFERENCE_REPO", "CRYSTALX_WEIGHTS_DIR", "CRYSTALX_HEAVY_WEIGHTS", "CRYSTALX_HYDRO_WEIGHTS"):
        monkeypatch.delenv(var, raising=False)

    assert resolve_crystalx_checkpoint("heavy", repository=repo_root) is None

    cached = cache_root / "weights" / "crystalx-heavy.pth"
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"cached")
    assert resolve_crystalx_checkpoint("heavy", repository=repo_root) == cached.resolve()

    env_dir = tmp_path / "env_weights"
    env_dir.mkdir()
    env_file = env_dir / "crystalx-heavy.pth"
    env_file.write_bytes(b"envdir")
    monkeypatch.setenv("CRYSTALX_WEIGHTS_DIR", str(env_dir))
    assert resolve_crystalx_checkpoint("heavy", repository=repo_root) == env_file.resolve()

    explicit = tmp_path / "explicit.pth"
    explicit.write_bytes(b"explicit")
    assert resolve_crystalx_checkpoint("heavy", repository=repo_root, explicit=explicit) == explicit.resolve()


def test_download_verified_file_reuses_matching_local_and_rejects_mismatch(tmp_path: Path) -> None:
    payload = b"verified-crystallographic-weights-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    src = tmp_path / "source.bin"
    src.write_bytes(payload)
    dest = tmp_path / "out" / "weights.pt"

    installed = download_verified_file(src.as_uri(), dest, expected_sha256=digest)
    assert installed == dest.resolve()
    assert dest.read_bytes() == payload

    # Re-calling with matching existing file returns immediately even for an unreachable URL
    assert download_verified_file("file:///nonexistent/should-not-read", dest, expected_sha256=digest) == dest.resolve()

    bad_dest = tmp_path / "out" / "bad.pt"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_verified_file(src.as_uri(), bad_dest, expected_sha256="0" * 64)
    assert not bad_dest.exists()


def test_install_local_and_cli_setup_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("CRYSTALX_CACHE_DIR", str(cache_root))
    for var in ("CRYSTALX_INFERENCE_REPO", "CRYSTALX_WEIGHTS_DIR", "CRYSTALX_HEAVY_WEIGHTS", "CRYSTALX_HYDRO_WEIGHTS"):
        monkeypatch.delenv(var, raising=False)

    src_repo = _make_fake_inference_repo(tmp_path / "local_src")
    (src_repo / "weights").mkdir()
    (src_repo / "weights" / "do_not_copy.pth").write_bytes(b"skip-me")

    rc = cli_main(["setup", "--link-local", str(src_repo), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["actions"][0]["status"] == "linked_local"
    assert payload["environment"]["crystalx_upstream"]["inference_repo_ready"] is True
    # Ensure weights inside local_src were NOT duplicated into inference_repo cache
    assert not (cache_root / "inference_repo" / "weights").exists()

    env = inspect_environment(repository=tmp_path)
    assert env["cache_root"] == str(cache_root)
    assert "10-v1" in env["graphai"]
