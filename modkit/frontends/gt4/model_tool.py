# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Optional GTPS2ModelTool adapter. Decode images only, independent of OBJ output."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image


def _dump(tool, directory, data):
    path = directory / "input"
    path.write_bytes(data)
    try:
        result = subprocess.run([str(tool), "dump", "-i", str(path)], cwd=directory, timeout=90,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("GTPS2ModelTool dump timed out") from exc
    if result.returncode:
        raise ValueError(f"GTPS2ModelTool dump returned {result.returncode}")


def _copy_png(path: Path, dest: Path):
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("Unexpected texture format")
        image.load()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)


def tex1(tool, data, count, dest):
    """Extract a standalone Tex1, preserving its exact index numbers."""
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _dump(tool, directory, data)
        for i in range(count):
            source = directory / "input.png" if count == 1 else directory / "input_textures" / f"{i}.png"
            _copy_png(source, dest / f"{i}.png")


def extract(tool, data, meta, folder):
    """Resolve exact PNG slots and retain the tool's separate command report."""
    issues = []
    images = {}
    if tool is None:
        return images, ["Texture tool not supplied"]
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        dump = directory / "input_dump"
        try:
            _dump(tool, directory, data)
            shutil.copyfile(dump / "model_set.yaml", folder / "model_set.yaml")
        except (ValueError, OSError) as exc:
            issues.append(f"Model dump incomplete ({type(exc).__name__}): {exc}" if isinstance(exc, ValueError)
                          else "Missing model dump output")
        for ts in meta["texture_sets"]:
            if not ts["count"]:
                continue
            color, slot = ts["color"], ts["slot"]
            target = folder / f"color{color}_set{slot}"
            try:
                if color == 0 and all((dump / "Textures" / f"{slot}.{i}.png").is_file()
                                      for i in range(ts["count"])):
                    for i in range(ts["count"]):
                        _copy_png(dump / "Textures" / f"{slot}.{i}.png", target / f"{i}.png")
                else:
                    off = ts["offset"]
                    tex1(tool, data[off:off + ts["size"]], ts["count"], target)
            except (OSError, ValueError):
                issues.append(f"Incomplete Tex1 color {color} slot {slot}")
            for i in range(ts["count"]):
                path = target / f"{i}.png"
                if path.is_file():
                    images[color, slot, i] = path
    return images, issues
