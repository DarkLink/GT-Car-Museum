# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read-only SQLite reader for a user-supplied decrypted GT6 SpecDB file.

This module never decrypts SpecDB databases or embeds any keys. It reads an
already-decrypted SQLite database supplied via ``[gt6] specdb_path`` and
normalizes known GT6 unit differences (such as ``CHASSIS.cd`` stored as
thousandths rather than hundredths).
"""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

UNSET_PART_ID = 0xFFFFFFFF

DEFAULT_PART_TABLE_MAP: dict[str, str] = {
    "ENGINE": "ENGINE",
    "CHASSIS": "CHASSIS",
    "SUSPENSION": "SUSPENSION",
    "GEAR": "GEAR",
    "DRIVETRAIN": "DRIVETRAIN",
    "BRAKE": "BRAKE",
    "LSD": "LSD",
    "MUFFLER": "MUFFLER",
    "CLUTCH": "CLUTCH",
    "STEER": "STEER",
    "TURBINEKIT": "TURBINEKIT",
}


class Gt6SpecDb:
    """Read-only access to a decrypted GT6 SQLite SpecDB."""

    def __init__(self, sqlite_path: Path | str) -> None:
        self.sqlite_path = Path(sqlite_path)
        self._con = sqlite3.connect(f"file:{self.sqlite_path}?mode=ro", uri=True)
        self._con.row_factory = sqlite3.Row

    @classmethod
    def from_connection(cls, connection: sqlite3.Connection) -> Gt6SpecDb:
        """Construct from an existing SQLite connection (for synthetic unit tests)."""
        inst = cls.__new__(cls)
        inst.sqlite_path = Path(":memory:")
        connection.row_factory = sqlite3.Row
        inst._con = connection
        return inst

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Gt6SpecDb:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def list_car_labels(self) -> list[str]:
        rows = self._con.execute("SELECT CarLabel FROM GENERIC_CAR ORDER BY CarLabel").fetchall()
        return [str(r["CarLabel"]) for r in rows]

    def get_car_record(self, car_label: str) -> dict[str, Any]:
        cur = self._con.cursor()
        gc_row = cur.execute("SELECT * FROM GENERIC_CAR WHERE CarLabel = ?", (car_label,)).fetchone()
        if gc_row is None:
            raise KeyError(f"CarLabel {car_label!r} not found in GENERIC_CAR")
        gc = dict(gc_row)
        out: dict[str, Any] = {"GENERIC_CAR": gc}

        maker_row = cur.execute("SELECT * FROM MAKER WHERE ID = ?", (gc["Maker"],)).fetchone()
        if maker_row is not None:
            out["MAKER"] = dict(maker_row)

        if self._table_exists("WHEEL"):
            w_row = cur.execute("SELECT * FROM WHEEL WHERE Label = ?", (car_label,)).fetchone()
            if w_row is not None:
                out["WHEEL"] = dict(w_row)

        if self._table_exists("VARIATION"):
            var_rows = cur.execute(
                "SELECT * FROM VARIATION WHERE Label = ? ORDER BY VarOrder", (car_label,)
            ).fetchall()
            out["VARIATIONS"] = [
                {
                    "var_order": r["VarOrder"],
                    "name_en": r["NameEng"] or "",
                    "name_ja": r["NameJpn"] or "",
                    "is_default": bool(int(r["Flag"] or 0) & 1),
                    "color_chip_int": int(r["ColorChip"] or 0),
                    "color_chip_hex": f"#{int(r['ColorChip'] or 0) & 0xFFFFFF:06X}",
                    "car_color_id": r["CarColorID"],
                    "all_paint_id": r["AllPaintID"],
                }
                for r in var_rows
            ]

        if self._table_exists("DEFAULT_PARTS"):
            dp_row = cur.execute("SELECT * FROM DEFAULT_PARTS WHERE ID = ?", (gc["Defaultparts"],)).fetchone()
            if dp_row is not None:
                dp = dict(dp_row)
                out["DEFAULT_PARTS"] = dp
                for col, tbl in DEFAULT_PART_TABLE_MAP.items():
                    if not self._table_exists(tbl):
                        continue
                    pid = dp.get(col)
                    if isinstance(pid, int) and 0 < pid < UNSET_PART_ID:
                        pr = cur.execute(f"SELECT * FROM {tbl} WHERE ID = ?", (pid,)).fetchone()
                        if pr is not None:
                            out[tbl] = dict(pr)

        # Normalized SI helper fields so downstream targets do not branch on GT6 units.
        normalized: dict[str, Any] = {}
        if "CHASSIS" in out and out["CHASSIS"].get("cd") is not None:
            # GT6 stores aerodynamic drag coefficient as thousandths (e.g. 310 -> 0.310).
            normalized["drag_cd"] = float(out["CHASSIS"]["cd"]) / 1000.0
        if "ENGINE" in out and out["ENGINE"].get("soundNum") is not None:
            normalized["sound_id"] = int(out["ENGINE"]["soundNum"])
        out["normalized"] = normalized
        return out

    def _table_exists(self, name: str) -> bool:
        row = self._con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (name,)
        ).fetchone()
        return row is not None
