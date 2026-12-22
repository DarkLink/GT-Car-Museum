# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only GT6 PDIPFS reader delegating to user-supplied external GTToolsSharp.

Mirrors the GT5 reader boundary: Python code never parses keys or implements
archive decryption. It launches the configured external ``GTToolsSharp`` binary
with ``[gt6] key_dir`` as its working directory.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
from typing import Iterable

from modkit.config import ConfigError, get_config

_LINE_RE = re.compile(
    r"^(?P<path>.+?)\s+-\s+Flags:\s+[^|]+?\s+\|\s+FileIndex:\s+(?P<fi>\d+)\s+\("
)


def parse_file_index(txt_path: Path | str) -> dict[str, int]:
    """Parse ``GTToolsSharp listfiles`` output into ``{vfs_path: file_index}``."""
    out: dict[str, int] = {}
    with Path(txt_path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _LINE_RE.match(line.strip())
            if m:
                out[m.group("path").replace("\\", "/")] = int(m.group("fi"))
    return out


class Gt6ArchiveReader:
    """Thin read-only wrapper around external ``GTToolsSharp`` for GT6 ``PDIPFS``."""

    def __init__(
        self,
        pdipfs_dir: Path | str | None = None,
        gttools_exe: Path | str | None = None,
        key_dir: Path | str | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        cfg = get_config()

        def required(value: Path | str | None, configured: Path | None, label: str) -> Path:
            chosen = value if value is not None else configured
            if chosen is None:
                raise ConfigError(
                    f"{label} is not configured; set it in config.local.toml, "
                    "a GTCM_* environment variable, or pass it explicitly"
                )
            return Path(chosen)

        self.pdipfs_dir = required(pdipfs_dir, cfg.gt6.pdipfs_dir, "gt6.pdipfs_dir")
        self.gttools_exe = required(gttools_exe, cfg.tools.gttools, "tools.gttools")
        self.key_dir = required(key_dir, cfg.gt6.key_dir, "gt6.key_dir")
        self.cache_dir = required(cache_dir, cfg.gt6.cache_dir, "gt6.cache_dir")
        self.filelist_path = self.cache_dir / "gt6_files.txt"
        self._index: dict[str, int] | None = None

    def ensure_index(self) -> dict[str, int]:
        if self._index is not None:
            return self._index
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.filelist_path.is_file():
            subprocess.run(
                [
                    str(self.gttools_exe),
                    "listfiles",
                    "-i",
                    str(self.pdipfs_dir),
                    "-o",
                    str(self.filelist_path),
                ],
                cwd=str(self.key_dir),
                check=True,
            )
        self._index = parse_file_index(self.filelist_path)
        return self._index

    def extract_files(self, vfs_paths: Iterable[str], out_dir: Path | str) -> dict[str, Path]:
        index = self.ensure_index()
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        result: dict[str, Path] = {}
        needed: list[str] = []
        for raw_path in vfs_paths:
            norm = raw_path.replace("\\", "/")
            dest = out_root / norm
            if dest.is_file():
                result[norm] = dest
            elif norm in index:
                needed.append(str(index[norm]))
                result[norm] = dest
        if needed:
            subprocess.run(
                [
                    str(self.gttools_exe),
                    "unpack",
                    "-i",
                    str(self.pdipfs_dir),
                    "-o",
                    str(out_root),
                    "--indices",
                    *needed,
                ],
                cwd=str(self.key_dir),
                check=True,
            )
        return {k: v for k, v in result.items() if v.is_file()}
