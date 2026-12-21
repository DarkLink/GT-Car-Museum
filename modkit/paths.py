# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Shared path, hashing, and plaintext-input helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import Config, ConfigError, get_config, resolve_path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plaintext_archive_path(cfg: Config | None = None) -> Path:
    cfg = cfg or get_config()
    path = cfg.gt7.plaintext_archive
    if path is None:
        raise ConfigError(
            "gt7.plaintext_archive is not configured; provide a user-prepared plaintext "
            "PVFS index via [gt7] plaintext_archive, --plaintext-archive, or "
            "GTCM_GT7_PLAINTEXT"
        )
    if not path.is_file():
        raise ConfigError(f"plaintext archive not found: {path}")
    return path


def open_plaintext_vfs(cfg: Config | None = None, path: str | Path | None = None):
    """Open a plaintext PVFS archive (``.pvfs`` + sibling ``.raw`` volumes)."""
    from .formats.gt7.vfs import GT7Vfs
    target = Path(path) if path is not None else plaintext_archive_path(cfg)
    if not target.is_file():
        raise ConfigError(f"plaintext archive not found: {target}")
    return GT7Vfs.open(target)


def binding_hashes(cfg: Config | None = None) -> tuple[str, str]:
    """Return ``(index_sha256, executable_sha256)`` for runtime-pack binding.

    Only the configured original index/executable are hashed; they are never
    opened as encrypted containers by the public layer.
    """
    cfg = cfg or get_config()
    if cfg.gt7.index is None or cfg.gt7.eboot is None:
        raise ConfigError(
            "gt7.index and gt7.eboot must be configured for runtime-pack binding "
            "(only hashed, never decrypted, by the public layer)"
        )
    for label, path in (("gt7.index", cfg.gt7.index), ("gt7.eboot", cfg.gt7.eboot)):
        if not path.is_file():
            raise ConfigError(f"{label} not found: {path}")
    return sha256_file(cfg.gt7.index), sha256_file(cfg.gt7.eboot)


def resolve_output(value: str | Path | None, default: str | Path, cfg: Config | None = None,
                   *, label: str = "output") -> Path:
    cfg = cfg or get_config()
    chosen = default if value is None else value
    return cfg.ensure_output_path(resolve_path(chosen, cfg), label=label)
