# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Gran Turismo generation metadata shared by source/target layers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Generation:
    name: str
    prefix: str
    directory: str
    status: str


GENERATIONS: dict[str, Generation] = {
    "gt5": Generation("Gran Turismo 5", "95", "gt5", "supported-source"),
    "gt7": Generation("Gran Turismo 7", "97", "gt7", "supported-target"),
    "gt4": Generation("Gran Turismo 4", "94", "gt4", "experimental-source"),
    "gt6": Generation("Gran Turismo 6", "96", "gt6", "experimental-source"),
}


def generation_prefix(name: str) -> str:
    try:
        return GENERATIONS[name.lower()].prefix
    except KeyError as exc:
        raise ValueError(f"Unknown generation {name!r}") from exc


def target_model_code(label: str, number: int, generation: str = "gt5") -> str:
    if number < 0:
        raise ValueError("model number must be non-negative")
    return f"{generation_prefix(generation)}{number:06d}"
