#!/usr/bin/env python3
"""Zero-leak, no-binary, no-secret public repository hygiene auditor.

Inspects all tracked (or staged) files in a Git repository without modifying
the worktree or index. Optional ``--identifiers`` checks against a local
private-identifier blocklist without ever echoing matched tokens.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

MAX_BLOB_BYTES = 1024 * 1024
FORBIDDEN_ROOTS = frozenset({
    "realdata_examples",
    "runs",
    "paper_ref",
    "platon_instruction",
    "crystalx_engine",
    "crystalx_web",
    "crystalx_bridge",
    "ai_records",
    ".local-engines",
    ".native-engine-env",
})
FORBIDDEN_PARTS = frozenset({
    "__pycache__",
    ".venv",
    "venv",
    ".eggs",
    "node_modules",
    ".pytest_cache",
})
FORBIDDEN_SUFFIXES = (
    ".ckpt",
    ".pt",
    ".pth",
    ".pyc",
    ".pyo",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".zip",
    ".exe",
    ".dylib",
    ".so",
    ".dll",
    ".pdf",
)
ALLOWED_HKL_PREFIXES = (
    "examples/public_cod/",
    "crystalx_core/tests/fixtures/",
)
PERSONAL_PATH_PATTERN = re.compile(
    r"(?:/Users/(?!fictional-owner\b|example\b)[A-Za-z0-9._-]+|"
    r"/home/(?!runner\b|user\b|example\b)[A-Za-z0-9._-]+|"
    r"C:\\\\Users\\\\(?!example\b)[A-Za-z0-9._-]+)"
)
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
)


def _git(repo: Path, *args: str) -> bytes:
    res = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return res.stdout


def audit_repo(repo: Path, *, identifiers_file: Path | None = None) -> tuple[int, list[str]]:
    identifiers: tuple[str, ...] = ()
    if identifiers_file is not None:
        raw_text = identifiers_file.read_text(encoding="utf-8")
        identifiers = tuple(
            dict.fromkeys(
                line.strip().casefold()
                for line in raw_text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
        )

    tracked = [
        os.fsdecode(item)
        for item in _git(repo, "ls-files", "-z").split(b"\0")
        if item
    ]
    violations: list[str] = []

    for idx, rel in enumerate(tracked, 1):
        parts = tuple(p.casefold() for p in PurePosixPath(rel).parts)
        basename = parts[-1]
        if parts[0] in FORBIDDEN_ROOTS:
            violations.append(f"entry {idx}: forbidden root directory ({parts[0]})")
            continue
        if parts[0] == "toolbox" and parts not in {("toolbox", ".gitkeep"), ("toolbox", ".gitignore")}:
            violations.append(f"entry {idx}: forbidden file inside toolbox/ ({rel})")
            continue
        if any(part in FORBIDDEN_PARTS or part.endswith(".egg-info") for part in parts):
            violations.append(f"entry {idx}: forbidden build/cache path ({rel})")
            continue
        if basename in {".ds_store", ".private_identifiers", ".env", "config.local.json"}:
            violations.append(f"entry {idx}: forbidden local file ({rel})")
            continue
        if basename.endswith(FORBIDDEN_SUFFIXES):
            violations.append(f"entry {idx}: forbidden binary/archive/weight suffix ({rel})")
            continue
        if basename.endswith(".hkl") and not rel.startswith(ALLOWED_HKL_PREFIXES):
            violations.append(f"entry {idx}: .hkl outside allowlisted public/fixture dirs ({rel})")
            continue
        if identifiers and any(tok in rel.casefold() for tok in identifiers):
            violations.append(f"entry {idx}: private identifier matched in tracked path")
            continue

        full = repo / rel
        if not full.is_file():
            continue
        data = full.read_bytes()
        if len(data) > MAX_BLOB_BYTES:
            violations.append(f"entry {idx}: file exceeds 1 MiB ({rel}: {len(data)} bytes)")
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            violations.append(f"entry {idx}: non-UTF-8 / binary tracked file ({rel})")
            continue
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in text):
            violations.append(f"entry {idx}: control bytes in tracked file ({rel})")
        if identifiers and any(tok in text.casefold() for tok in identifiers):
            violations.append(f"entry {idx}: private identifier matched in tracked content")
        if PERSONAL_PATH_PATTERN.search(text) and rel != "scripts/verify_public_hygiene.py":
            violations.append(f"entry {idx}: hardcoded personal home path in {rel}")
        if any(pat.search(text) for pat in SECRET_PATTERNS):
            violations.append(f"entry {idx}: potential credential pattern in {rel}")

    return len(tracked), violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--identifiers", type=Path, default=None)
    args = parser.parse_args(argv)
    count, violations = audit_repo(args.repo.resolve(), identifiers_file=args.identifiers)
    print(f"Audited {count} tracked files.")
    for v in violations:
        print(f"FAIL: {v}")
    if violations:
        return 1
    print("PUBLIC HYGIENE AUDIT PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
