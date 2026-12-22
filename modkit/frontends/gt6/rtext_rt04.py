# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Plaintext UTF-8 RT04 description reader for Gran Turismo 6 ``*.rt2`` files."""

from __future__ import annotations

from pathlib import Path


def lookup_rt04_text(data: bytes, key: str) -> str:
    """Look up a UTF-8 string value by ASCII key inside an unencrypted RT04 blob.

    Returns an empty string if the header is not RT04 or the key is absent.
    """
    if len(data) < 16 or data[:4] != b"RT04":
        return ""
    needle = key.encode("ascii") + b"\x00"
    pos = data.find(needle)
    if pos < 0:
        return ""
    vstart = pos + len(needle)
    while vstart < len(data) and data[vstart] == 0:
        vstart += 1
    vend = data.find(b"\x00", vstart)
    if vend < 0:
        return ""
    return data[vstart:vend].decode("utf-8", errors="replace").strip()


class Gt6RtextReader:
    """Read-only lazy cache over extracted plaintext GT6 ``RT04`` files."""

    def __init__(self, rtext_dir: Path | str) -> None:
        self.rtext_dir = Path(rtext_dir)
        self._cache: dict[str, bytes] = {}

    def _load(self, lang: str) -> bytes:
        key = lang.upper()
        if key not in self._cache:
            path = self.rtext_dir / f"{key}.rt2"
            self._cache[key] = path.read_bytes() if path.is_file() else b""
        return self._cache[key]

    def get_description(self, lang: str, car_label: str) -> str:
        return lookup_rt04_text(self._load(lang), car_label)
