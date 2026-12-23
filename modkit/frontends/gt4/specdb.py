# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Read a GTSpecDB.Sqlite export of the retail GT4 US database."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import re
import sqlite3
import struct

# DEFAULT_PARTS column captions in the SQLite export can be misleading.
# A reference names its actual table, including for the two tire records.
PART_TABLES = {
    1: "BRAKE", 2: "BRAKECONTROLLER", 3: "SUSPENSION", 4: "ASCC", 5: "TCSC",
    6: "CHASSIS", 7: "RACINGMODIFY", 8: "LIGHTWEIGHT", 9: "STEER", 10: "DRIVETRAIN",
    11: "GEAR", 12: "ENGINE", 13: "NATUNE", 14: "TURBINEKIT", 15: "PORTPOLISH",
    16: "ENGINEBALANCE", 17: "DISPLACEMENT", 18: "COMPUTER", 19: "INTERCOOLER",
    20: "MUFFLER", 21: "CLUTCH", 22: "FLYWHEEL", 23: "PROPELLERSHAFT", 24: "LSD",
    25: "FRONTTIRE", 26: "REARTIRE", 27: "NOS", 28: "SUPERCHARGER", 29: "WHEEL",
    30: "WING", 31: "TIRESIZE", 32: "TIRECOMPOUND", 33: "TIREFORCEVOL",
}
LOCALES = ("american", "big5", "british", "french", "german", "italian", "japanese", "korean", "spanish")


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,100}", value):
        raise ValueError(f"Invalid GT4 identifier {value!r}")
    return value


def link(value: str, expected: int | None = None) -> tuple[int, int]:
    match = re.fullmatch(r"Table([0-9]+):([0-9]+)", str(value))
    if not match or (expected is not None and int(match[1]) != expected):
        raise ValueError(f"Invalid GT4 reference {value!r}, expected table {expected}")
    return int(match[1]), int(match[2])


def parts_list(data: bytes) -> list[dict]:
    if len(data) < 8 or len(data) != 8 + int.from_bytes(data[:4], "little") * 16:
        raise ValueError("Invalid GT4 CARS size")
    return [dict(row_id=row, table_id=table, slot=slot, flags=flags)
            for row, table, slot, flags in struct.iter_unpack("<4I", data[8:])]


def _one(db, sql, *values, optional=False):
    result = db.execute(sql, values).fetchmany(2)
    if optional and not result:
        return None
    if len(result) != 1:
        raise ValueError(f"Expected exactly one row for {sql} {values}")
    return dict(result[0])


def _by_id(db, table, row_id):
    return _one(db, f'SELECT * FROM "{identifier(table)}" WHERE RowId=?', row_id)


def _part(db, ref, tables):
    table_id, row_id = link(ref)
    table = PART_TABLES.get(table_id)
    if table is None or tables.get(table) != table_id:
        raise ValueError(f"Unknown or mismatched part table {ref}")
    return table, _by_id(db, table, row_id)


def read_record(path: Path, label: str) -> dict:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        return vehicle_record(db, label)


def vehicle_record(db, label):
    build = _one(db, "SELECT SpecDBName FROM _DatabaseInfo")["SpecDBName"]
    if build != "GT4_US2560":
        raise ValueError(f"Unverified GT4 SpecDB layout {build!r}")
    tables = dict(db.execute("SELECT TableName, TableID FROM _DatabaseTableInfo"))
    car = _one(db, "SELECT * FROM GENERIC_CAR WHERE Label=?", identifier(label))
    if tables.get("GENERIC_CAR") != 0 or tables.get("DEFAULT_PARTS") != 36:
        raise ValueError("Unexpected GT4 table IDs")
    car_id = car["RowId"]
    names, variants, links = {}, {}, {}
    for locale in LOCALES:
        name, mapping, table = "CAR_NAME_" + locale, "CAR_VARIATION_" + locale, "VARIATION" + locale
        if locale != "american" and not any(k in tables for k in (name, mapping, table)):
            continue
        if [tables.get(t) for t in (name, mapping, table)] != [39, 41, 42]:
            raise ValueError(f"Missing or inconsistent GT4 locale {locale}")
        names[locale] = _one(db, f'SELECT * FROM "{name}" WHERE RowId=?', car_id, optional=locale != "american")
        ref = links[locale] = _by_id(db, mapping, car_id)
        if (names[locale] and names[locale]["Label"] != label) or ref["Label"] != label:
            raise ValueError(f"GT4 identity mismatch in {locale}")
        _, row_id = link(ref["VariationID"], 42)
        colors = [dict(r) for r in db.execute(f'SELECT * FROM "{table}" WHERE RowId=? ORDER BY _rowid_', (row_id,))]
        if not colors or len({r["VarOrder"] for r in colors}) != len(colors):
            raise ValueError(f"Missing or duplicate GT4 variations in {locale}")
        variants[locale] = colors
    models = {identifier(r["ModelCode"]) for colors in variants.values() for r in colors}
    if len(models) != 1:
        raise ValueError(f"Multiple GT4 model codes for {label}, split required")
    _, parts_id = link(car["DefaultParts"], 36)
    defaults = _by_id(db, "DEFAULT_PARTS", parts_id)
    parts, tires = {}, {}
    for column, value in defaults.items():
        if column in ("RowId", "Label") or value == "Table-1:-1":
            continue
        table, row = _part(db, value, tables)
        if table in parts:
            raise ValueError(f"Duplicate default link to {table}")
        parts[table] = row
        if table in ("FRONTTIRE", "REARTIRE"):
            tires[table] = {}
            for key, table_id in (("tiresize", 31), *((f"tirecompound{i}", 32) for i in range(3)),
                                  *((f"tireforcevol{i}", 33) for i in range(3))):
                link(row[key], table_id)
                tires[table][key] = _part(db, row[key], tables)[1]
    missing = {"CHASSIS", "RACINGMODIFY", "ENGINE", "GEAR", "FRONTTIRE", "REARTIRE"} - parts.keys()
    if missing:
        raise ValueError(f"Missing GT4 default parts {sorted(missing)}")
    return dict(build=build, car=car, model_code=models.pop(), names=names, variation_links=links,
                variants=variants, defaults=defaults, parts=parts, tire_links=tires)


def normalized_physics(record):
    car, parts = record["car"], record["parts"]
    chassis, rm = parts["CHASSIS"], parts["RACINGMODIFY"]
    engine, gears = parts["ENGINE"], parts["GEAR"]
    layout = chassis["WheelLayout"]
    front, rear = rm["chassisTreadF"], rm["chassisThreadR"]
    if layout == 2 and front == 0 and rear > 0:
        topology = "single_front"
    elif layout == 0 and front > 0 and rear > 0:
        topology = "four_wheels"
    else:
        topology = "unresolved"
    count = gears["Nshift"]
    points = engine["torquepoint"]
    if not 1 <= count <= 11 or not 0 <= points <= 24:
        raise ValueError("Unsupported GT4 gear or torque point count")
    columns = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th", "11th")
    return dict(
        car_id=car["RowId"], orig_label=car["Label"], model_code=record["model_code"],
        year=car["Year"], price_cr=car["Price"], maker_id=car["Maker"], category_raw=car["Category"],
        chassis=dict(length_mm=chassis["length"], height_mm=chassis["height"], width_mm=rm["chassisWidth"],
                     wheelbase_mm=chassis["wheelbase"], mass_kg=chassis["mass"], tread_front_mm=front,
                     tread_rear_mm=rear, wheel_layout_raw=layout, topology=topology),
        gear=dict(gear_count=count, ratios=[gears["Gear" + k] / 1000 for k in columns[:count]],
                  reverse_ratio=gears["GearReverse"] / 1000, final_drive=gears["finalgearDF"] / 1000,
                  final_drive_min=gears["finalgearMIN"] / 1000, final_drive_max=gears["finalgearMAX"] / 1000,
                  gearflag_raw=gears["gearflag"]),
        engine=dict(sound_num=engine["soundNum"], ps_value_raw=engine["psvalue"],
                    torque_points_raw=[[engine["rpm" + c], engine["torque" + c]]
                                       for c in "ABCDEFGHIJKLMNOPQRSTUVWX"[:points]]),
        gt4_raw=dict(car=car, default_parts=record["defaults"], parts=parts, tires=record["tire_links"]),
    )
