# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Canonical LOD sibling detection for source mesh path names."""

from __future__ import annotations

import re
from collections.abc import Iterable

_LEVEL = re.compile(r"\|LEVEL_(\d+)\|", re.IGNORECASE)


def _segments(name: str) -> list[str]:
    return [segment for segment in name.split("/") if segment]


def _level_prefix(segment: str) -> tuple[int, str] | None:
    """Return (level, prefix before |LEVEL_n|) for one slash-separated segment."""
    match = _LEVEL.search(segment)
    if match is None:
        return None
    return int(match.group(1)), segment[: match.start()]


def level0_prefixes(names: Iterable[str]) -> set[str]:
    """Collect canonical prefixes of every LEVEL_0 segment across all meshes."""
    out: set[str] = set()
    for name in names:
        for segment in _segments(name):
            found = _level_prefix(segment)
            if found is not None and found[0] == 0:
                out.add(found[1])
    return out


def is_lower_lod(name: str, zero_prefixes: set[str]) -> bool:
    """True only when the mesh is a LEVEL>0 duplicate of a LEVEL_0 sibling.

    A mesh made only of LEVEL_1+ segments whose canonical prefixes all exist at
    LEVEL_0 is a lower LOD. A lone LEVEL_1 mesh, or a mesh mixing LEVEL_0 and
    higher levels, is kept.
    """
    levels = []
    for segment in _segments(name):
        found = _level_prefix(segment)
        if found is not None:
            levels.append(found)
    if not levels or any(level == 0 for level, _ in levels):
        return False
    return all(prefix in zero_prefixes for _, prefix in levels)
