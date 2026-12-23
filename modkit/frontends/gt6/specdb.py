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
    "BRAKECONTROLLER": "BRAKECONTROLLER",
    "LSD": "LSD",
    "MUFFLER": "MUFFLER",
    "CLUTCH": "CLUTCH",
    "ASCC": "ASCC",
    "TCSC": "TCSC",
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
            def opt_int(row, key: str) -> int:
                return int(row[key] or 0) if key in row.keys() else 0

            out["VARIATIONS"] = [
                {
                    "var_order": r["VarOrder"],
                    "name_en": r["NameEng"] or "",
                    "name_ja": r["NameJpn"] or "",
                    "is_default": bool(int(r["Flag"] or 0) & 1),
                    "color_chip_int": int(r["ColorChip"] or 0),
                    "color_chip1_int": opt_int(r, "ColorChip1"),
                    "color_chip2_int": opt_int(r, "ColorChip2"),
                    "color_chip3_int": opt_int(r, "ColorChip3"),
                    # GT6 ColorChip is packed little-endian RGB (R in the low byte).
                    "color_chip_hex": "#{:02X}{:02X}{:02X}".format(
                        int(r["ColorChip"] or 0) & 0xFF,
                        (int(r["ColorChip"] or 0) >> 8) & 0xFF,
                        (int(r["ColorChip"] or 0) >> 16) & 0xFF,
                    ),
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
                if all(self._table_exists(t) for t in ("GENERIC_ITEMS", "FRONTTIRE", "REARTIRE", "TIRECOMPOUND")):
                    stock_tires: dict[str, Any] = {}
                    for axle, dp_col, gi_col, direct_col, t_tbl in (
                        ("front", "FRONTTIRE_G", "FrontTireLabel", "FRONTTIRE", "FRONTTIRE"),
                        ("rear", "REARTIRE_G", "RearTireLabel", "REARTIRE", "REARTIRE"),
                    ):
                        tire_id = None
                        direct = dp.get(direct_col)
                        if isinstance(direct, int) and 0 < direct < UNSET_PART_ID:
                            tire_id = int(direct)
                        else:
                            gid = dp.get(dp_col)
                            if isinstance(gid, int) and 0 < gid < UNSET_PART_ID:
                                gi = cur.execute(
                                    f"SELECT {gi_col} AS tid FROM GENERIC_ITEMS WHERE ID = ?", (gid,)
                                ).fetchone()
                                if gi is not None and isinstance(gi["tid"], int) and 0 < gi["tid"] < UNSET_PART_ID:
                                    tire_id = int(gi["tid"])
                        if tire_id is None:
                            continue
                        tr = cur.execute(
                            f"""
                            SELECT t.Label AS tlabel, t.tirecompound0 AS c0,
                                   t.tirecompound1 AS c1, t.tirecompound2 AS c2,
                                   tc.ID AS cid, tc.Label AS clabel
                            FROM {t_tbl} t JOIN TIRECOMPOUND tc ON tc.ID = t.tirecompound0
                            WHERE t.ID = ?
                            """,
                            (tire_id,),
                        ).fetchone()
                        if tr is not None:
                            stock_tires[axle] = str(tr["clabel"])
                            stock_tires[f"{axle}_id"] = int(tr["cid"])
                            stock_tires[f"{axle}_tire"] = str(tr["tlabel"])
                            stock_tires[f"{axle}_compounds"] = [
                                int(tr[k]) if isinstance(tr[k], int) and int(tr[k]) < UNSET_PART_ID else None
                                for k in ("c0", "c1", "c2")
                            ]
                    if stock_tires:
                        out["STOCK_TIRES"] = stock_tires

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


def build_normalized_physics(rec: dict[str, Any]) -> dict[str, Any]:
    """Build generation-neutral physics fields from a raw GT6 SpecDB car record.

    All raw GT6 table dicts remain untouched under ``gt6_raw`` in IR output.
    """
    gc = rec.get("GENERIC_CAR") or {}
    maker = rec.get("MAKER") or {}
    ch = rec.get("CHASSIS") or {}
    en = rec.get("ENGINE") or {}
    ge = rec.get("GEAR") or {}
    lsd = rec.get("LSD") or {}
    dt = rec.get("DRIVETRAIN") or {}
    br = rec.get("BRAKE") or {}
    su = rec.get("SUSPENSION") or {}

    mc_raw = gc.get("ModelCode")
    model_code = f"{int(mc_raw):08d}" if isinstance(mc_raw, int) else str(mc_raw or "")

    # Torque curve (rpmA..rpmX are in 100 rpm steps; torqueA..torqueX in 0.01 kgf*m)
    curve: list[dict[str, float]] = []
    for ch_idx in "ABCDEFGHIJKLMNOPQRSTUVWX":
        rk = en.get(f"rpm{ch_idx}")
        tk = en.get(f"torque{ch_idx}")
        if rk is None or tk is None or int(rk) <= 0:
            continue
        rpm = int(rk) * 100
        kgfm = round(float(tk) / 100.0, 3)
        nm = round(kgfm * 9.80665, 3)
        ps = round(kgfm * rpm / 716.2, 2)
        curve.append({"rpm": rpm, "torque_kgfm": kgfm, "torque_nm": nm, "power_ps": ps})

    gear_count = int(ge.get("Nshift") or 0)
    gear_cols = (
        "Gear1st", "Gear2nd", "Gear3rd", "Gear4th", "Gear5th", "Gear6th",
        "Gear7th", "Gear8th", "Gear9th", "Gear10th", "Gear11th",
    )
    ratios = [round(float(ge[c]) / 1000.0, 4) for c in gear_cols[:gear_count] if ge.get(c)]
    rev_raw = ge.get("GearReverse")
    final_min = float(ge.get("finalgearMIN") or 0) / 1000.0
    final_max = float(ge.get("finalgearMAX") or 0) / 1000.0
    final_df = float(ge.get("finalgearDF") or 0) / 1000.0

    brake_f_nm = int(br.get("BraketorqueF") or 0)
    brake_r_nm = int(br.get("BraketorqueR") or 0)
    max_bt = max(brake_f_nm, brake_r_nm, 1)
    # Preserve GT6 physical torques verbatim; provide bounded 0..255 ratios only for legacy validators.
    front_raw = int(round(brake_f_nm / max_bt * 200)) if brake_f_nm > 0 else 0
    rear_raw = int(round(brake_r_nm / max_bt * 200)) if brake_r_nm > 0 else 0

    def _lsd_triplet(prefix: str, suffix: str) -> list[int]:
        lo = int(lsd.get(f"{prefix}{suffix}MIN") or 0)
        hi = int(lsd.get(f"{prefix}{suffix}MAX") or 0)
        df = int(lsd.get(f"{prefix}{suffix}DF") or 0)
        return [lo, hi, df]

    rear_init = _lsd_triplet("LSDparam", "R")
    rear_acc = _lsd_triplet("LSDparam2", "R")
    rear_brk = _lsd_triplet("LSDparam3", "R")
    lsd_adj = int(any(v[0] != v[1] for v in (rear_init, rear_acc, rear_brk)))

    return {
        "car_id": int(gc.get("CarID") or gc.get("ID") or 0),
        "orig_label": str(gc.get("CarLabel") or ""),
        "model_code": model_code,
        "year": int(gc.get("Year") or 0),
        "price_cr": int(gc.get("Price") or 0),
        "maker_id": int(gc.get("Maker") or 0),
        "maker_code": str(maker.get("MakerString") or ""),
        "tuner_id": int(gc.get("Tuner") or 0),
        "default_part_ids": {
            "2": int(br.get("ID") or 0),
            "4": int(su.get("ID") or 0),
            "11": int(dt.get("ID") or 0),
            "23": int(lsd.get("ID") or 0),
        },
        "engine": {
            "engine_id": int(en.get("ID") or 0),
            "sound_id": int(en["soundNum"]) if en.get("soundNum") is not None else None,
            "displacement": f"{en['displacement']}cc" if en.get("displacement") else "",
            "layout": str(en.get("enginetype") or ""),
            "valvetrain": str(en.get("cam") or ""),
            "aspiration": str(en.get("aspiration") or ""),
            "peak_display_ps": int(en.get("psvalue") or 0),
            "redline_rpm": int(en.get("RedLine") or 0) * 100,
            "limiter_rpm": int(en.get("revlimit") or 0),
            "shift_rpm": int(en.get("shiftlimit") or 0),
            "idle_rpm": int(en.get("idlerpm") or 0),
            "clutch_meet_rpm": int(en.get("clutchmeetrpm") or 0),
            "torque_curve": curve,
        },
        "chassis": {
            "chassis_id": int(ch.get("ID") or 0),
            "length_mm": int(ch.get("length") or 0),
            "width_mm": int(ch.get("width") or 0),
            "height_mm": int(ch.get("height") or 0),
            "wheelbase_mm": int(ch.get("wheelbase") or 0),
            "mass_kg": int(ch.get("mass") or gc.get("Weight") or 0),
            "tread_front_mm": int(ch.get("treadF") or 0),
            "tread_rear_mm": int(ch.get("treadR") or 0),
            "front_weight_pct": round(float(ch.get("percentageF") or 0) / 10.0, 1),
            "ride_height_mm": [
                int(ch.get("original_rideHeight_F") or 0),
                int(ch.get("original_rideHeight_R") or 0),
            ],
            "drag_coefficient": float(ch["cd"]) / 1000.0 if ch.get("cd") is not None else None,
            "front_downforce": [
                float(ch.get("clMINF") or 0) / 1000.0,
                float(ch.get("clMAXF") or 0) / 1000.0,
                float(ch.get("clDFF") or 0) / 1000.0,
            ],
            "rear_downforce": [
                float(ch.get("clMINR") or 0) / 1000.0,
                float(ch.get("clMAXR") or 0) / 1000.0,
                float(ch.get("clDFR") or 0) / 1000.0,
            ],
            "secondary_downforce": [
                float(ch.get("clDFF") or 0) / 1000.0,
                float(ch.get("clDFR") or 0) / 1000.0,
            ],
            "axle_settings": [
                int(ch.get("susarmF") or 20),
                int(ch.get("susarmR") or 20),
            ],
        },
        "gear": (
            {
                "gear_id": int(ge.get("ID") or 0),
                "gear_count": gear_count,
                "ratios": [],
                "reverse_ratio": round(float(rev_raw) / 1000.0, 4) if rev_raw else 0.0,
                "final_drive_min": round(final_min, 4),
                "final_drive_max": round(final_max, 4),
                "final_drive": round(final_df, 4),
                "gear_type": int(ge.get("geartype") or 0),
                "shift_pattern": [
                    int(ge.get("LowGearPos") or 0),
                    int(ge.get("ReverseGearPos") or 0),
                    int(ge.get("GearPattern") or 0),
                ],
                "auto_set": True,
                "speed_range_kmh": [
                    int(ge.get("maxspeedMIN") or 0) * 10,
                    int(ge.get("maxspeedMAX") or 0) * 10,
                    int(ge.get("maxspeedDF") or 0) * 10,
                ],
            }
            if (not ratios and int(ge.get("gearflag") or 0) == 1)
            else {
                "gear_id": int(ge.get("ID") or 0),
                "gear_count": gear_count,
                "ratios": ratios,
                "reverse_ratio": round(float(rev_raw) / 1000.0, 4) if rev_raw else 0.0,
                "final_drive_min": round(final_min, 4),
                "final_drive_max": round(final_max, 4),
                "final_drive": round(final_df, 4),
                "gear_type": int(ge.get("geartype") or 0),
                "shift_pattern": [
                    int(ge.get("LowGearPos") or 0),
                    int(ge.get("ReverseGearPos") or 0),
                    int(ge.get("GearPattern") or 0),
                ],
                "auto_set": False,
            }
        ),
        "lsd": {
            "lsd_id": int(lsd.get("ID") or 0),
            "category": lsd_adj,
            "front": {
                "type_code": int(lsd.get("difftypeF") or 0),
                "initial_torque": _lsd_triplet("LSDparam", "F"),
                "acceleration": _lsd_triplet("LSDparam2", "F"),
                "braking": _lsd_triplet("LSDparam3", "F"),
            },
            "rear": {
                "type_code": int(lsd.get("difftypeR") or 0),
                "initial_torque": rear_init,
                "acceleration": rear_acc,
                "braking": rear_brk,
            },
        },
        "drivetrain": {
            "drivetrain_id": int(dt.get("ID") or 0),
            "layout": int(dt.get("drivetype") or 0),
            "layout_name": str(dt.get("DriveTypeName") or ""),
            "inertia": round(float(dt.get("iflywheel") or 0) / 1000.0, 4),
        },
        "brake": {
            "brake_id": int(br.get("ID") or 0),
            "brake_torque_f_nm": brake_f_nm,
            "brake_torque_r_nm": brake_r_nm,
            "sidebrake_torque_nm": int(br.get("Sidebraketorque") or 0),
            "front_raw": front_raw,
            "rear_raw": rear_raw,
        },
        "suspension": {
            "suspension_id": int(su.get("ID") or 0),
            "front_height_mm": [
                int(su.get("rideheightMINF") or 0),
                int(su.get("rideheightMAXF") or 0),
                int(su.get("rideheightDFF") or 0),
            ],
            "rear_height_mm": [
                int(su.get("rideheightMINR") or 0),
                int(su.get("rideheightMAXR") or 0),
                int(su.get("rideheightDFR") or 0),
            ],
            "front_camber_deg": [
                round(float(su.get("camberMINF") or 0) / 10.0, 2),
                round(float(su.get("camberMAXF") or 0) / 10.0, 2),
                round(float(su.get("camberDFF") or 0) / 10.0, 2),
            ],
            "rear_camber_deg": [
                round(float(su.get("camberMINR") or 0) / 10.0, 2),
                round(float(su.get("camberMAXR") or 0) / 10.0, 2),
                round(float(su.get("camberDFR") or 0) / 10.0, 2),
            ],
            "front_toe_deg": [
                round(float(su.get("toeMINF") or 0) / 100.0, 2),
                round(float(su.get("toeMAXF") or 0) / 100.0, 2),
                round(float(su.get("toeDFF") or 0) / 100.0, 2),
            ],
            "rear_toe_deg": [
                round(float(su.get("toeMINR") or 0) / 100.0, 2),
                round(float(su.get("toeMAXR") or 0) / 100.0, 2),
                round(float(su.get("toeDFR") or 0) / 100.0, 2),
            ],
            "front_spring_kgf_per_mm": [
                round(float(su.get("springrateMINF") or 0) / 100.0, 2),
                round(float(su.get("springrateMAXF") or 0) / 100.0, 2),
                round(float(su.get("springrateDFF") or 0) / 100.0, 2),
            ],
            "rear_spring_kgf_per_mm": [
                round(float(su.get("springrateMINR") or 0) / 100.0, 2),
                round(float(su.get("springrateMAXR") or 0) / 100.0, 2),
                round(float(su.get("springrateDFR") or 0) / 100.0, 2),
            ],
            "front_motion_ratio": round(float(su.get("leverratioDFF") or 750) / 1000.0, 3),
            "rear_motion_ratio": round(float(su.get("leverratioDFR") or 750) / 1000.0, 3),
            "damper_adjusters": [
                {
                    "levels": int(su.get("damplevelBF") or 1),
                    "bands": [
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF1BMINF") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF1BMAXF") or 0) / 50)))), "setting": int(su.get("dampF1BDFF") or 1)},
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF2BMINF") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF2BMAXF") or 0) / 50)))), "setting": int(su.get("dampF2BDFF") or 1)},
                    ],
                },
                {
                    "levels": int(su.get("damplevelRF") or 1),
                    "bands": [
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF1RMINF") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF1RMAXF") or 0) / 50)))), "setting": int(su.get("dampF1RDFF") or 1)},
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF2RMINF") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF2RMAXF") or 0) / 50)))), "setting": int(su.get("dampF2RDFF") or 1)},
                    ],
                },
                {
                    "levels": int(su.get("damplevelBR") or 1),
                    "bands": [
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF1BMINR") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF1BMAXR") or 0) / 50)))), "setting": int(su.get("dampF1BDFR") or 1)},
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF2BMINR") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF2BMAXR") or 0) / 50)))), "setting": int(su.get("dampF2BDFR") or 1)},
                    ],
                },
                {
                    "levels": int(su.get("damplevelRR") or 1),
                    "bands": [
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF1RMINR") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF1RMAXR") or 0) / 50)))), "setting": int(su.get("dampF1RDFR") or 1)},
                        {"min_raw": max(1, min(255, int(round(int(su.get("dampF2RMINR") or 0) / 50)))), "max_raw": max(1, min(255, int(round(int(su.get("dampF2RMAXR") or 0) / 50)))), "setting": int(su.get("dampF2RDFR") or 1)},
                    ],
                },
            ],
            "front_anti_roll_bar": {
                "levels": int(su.get("stabilizerFlevel") or 1),
                "bands": [
                    {
                        "min_raw": int(su.get("stabilizerMINF") or 0),
                        "max_raw": int(su.get("stabilizerMAXF") or 0),
                        "setting": int(su.get("stabilizerDFF") or 1),
                    }
                ],
            },
            "rear_anti_roll_bar": {
                "levels": int(su.get("stabilizerRlevel") or 1),
                "bands": [
                    {
                        "min_raw": int(su.get("stabilizerMINR") or 0),
                        "max_raw": int(su.get("stabilizerMAXR") or 0),
                        "setting": int(su.get("stabilizerDFR") or 1),
                    }
                ],
            },
        },
        "gt6_raw": rec,
    }
