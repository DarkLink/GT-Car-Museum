# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Normalize retained GT4 SpecDB rows toward the GT7 target physics schema.

GT4's SUSPENSION/BRAKE/DRIVETRAIN/LSD columns mirror the GT5 raw table
layouts, while ENGINE/CHASSIS/GEAR follow the same unit conventions as the
GT5/GT6 normalizers. Keep the raw record under ``gt4_raw`` and do not fill
fields whose source meaning is not established.
"""

from __future__ import annotations

DRIVETRAIN_NAMES = {0: "FR", 1: "FF", 2: "4WD", 3: "MR", 4: "RR"}
DAMPER_COLUMNS = (
    ("damplevelBF", "dampF1BMINF", "dampF1BMAXF", "dampF1BDFF",
     "dampF2BMINF", "dampF2BMAXF", "dampF2BDFF"),
    ("damplevelRF", "damplevelF1RMINF", "damplevelF1RMAXF", "damplevelF1RDFF",
     "damplevelF2RMINF", "damplevelF2RMAXF", "damplevelF2RDFF"),
    ("damplevelBR", "damplevelF1BMINR", "damplevelF1BMAXR", "damplevelF1BDFF",
     "damplevelF2BMINR", "damplevelF2BMAXR", "damplevelF2BDFR"),
    ("damplevelRR", "damplevelF1RMINR", "damplevelF1RMAXR", "damplevelF1RDFF_1",
     "damplevelF2RMINR", "damplevelF2RMAXR", "damplevelF2BRFR"),
)


def _int(value, default=0):
    if value is None or value == "" or value == "-":
        return default
    return int(value)


def _float(value, default=0.0):
    if value is None or value == "" or value == "-":
        return default
    return float(value)


def _triplet(row, lo_key, hi_key, default_key, scale=1.0):
    return [round(_float(row.get(lo_key)) * scale, 4),
            round(_float(row.get(hi_key)) * scale, 4),
            round(_float(row.get(default_key)) * scale, 4)]


def _lsd_triplet(lsd, prefix, suffix):
    return [_int(lsd.get(f"{prefix}{suffix}MIN")),
            _int(lsd.get(f"{prefix}{suffix}MAX")),
            _int(lsd.get(f"{prefix}{suffix}DF"))]


def _damper_adjuster(row, keys):
    level_key, a_min, a_max, a_set, b_min, b_max, b_set = keys
    levels = _int(row.get(level_key), 1)
    bands = [
        {"min_raw": _int(row.get(a_min)), "max_raw": _int(row.get(a_max)),
         "setting": _int(row.get(a_set), 1)},
        {"min_raw": _int(row.get(b_min)), "max_raw": _int(row.get(b_max)),
         "setting": _int(row.get(b_set), 1)},
    ]
    for band in bands:
        if not (0 < band["min_raw"] <= band["max_raw"] <= 255
                and 1 <= band["setting"] <= levels):
            raise ValueError(f"GT4 damper range {level_key} is unresolved: {band}")
    return {"levels": levels, "bands": bands}


def _anti_roll(row, axle):
    levels = _int(row.get(f"stabilizer{axle}level"), 1)
    lo = _int(row.get(f"stabilizerMIN{axle}"))
    hi = _int(row.get(f"stabilizerMAX{axle}"))
    setting = _int(row.get(f"stabilizerDF{axle}"), 1)
    if not (0 <= lo <= hi <= 255 and 1 <= setting <= levels):
        raise ValueError(f"Unresolved GT4 {axle} anti-roll bar range: {lo}..{hi} / {setting} of {levels}")
    return {"levels": levels, "bands": [{"min_raw": lo, "max_raw": hi, "setting": setting}]}


def target_physics(record: dict) -> dict:
    """Build normalized target physics from a GT4 ``read_record`` result."""
    car = record["car"]
    parts = record["parts"]
    ch, rm = parts["CHASSIS"], parts["RACINGMODIFY"]
    engine, gear = parts["ENGINE"], parts["GEAR"]
    su, lsd, dt, br = parts["SUSPENSION"], parts["LSD"], parts["DRIVETRAIN"], parts["BRAKE"]

    if _int(engine.get("torquevol"), 100) != 100:
        raise ValueError("GT4 torquevol scaling is unresolved")
    points = _int(engine.get("torquepoint"))
    curve = []
    for suffix in "ABCDEFGHIJKLMNOPQRSTUVWX"[:points]:
        rpm_raw = _int(engine.get(f"rpm{suffix}"))
        torque_raw = _int(engine.get(f"torque{suffix}"))
        if rpm_raw <= 0 or torque_raw < 0:
            raise ValueError(f"Invalid GT4 torque sample {suffix}")
        rpm = rpm_raw * 100
        kgfm = round(torque_raw / 100.0, 3)
        if curve and rpm <= curve[-1]["rpm"]:
            raise ValueError("GT4 torque samples are not increasing")
        curve.append({"rpm": rpm, "torque_kgfm": kgfm,
                      "torque_nm": round(kgfm * 9.80665, 3),
                      "power_ps": round(kgfm * rpm / 716.2, 2)})

    count = _int(gear.get("Nshift"))
    columns = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th", "11th")
    ratios = [round(_float(gear.get("Gear" + k)) / 1000.0, 4)
              for k in columns[:count] if _float(gear.get("Gear" + k)) > 0]
    reverse = round(_float(gear.get("GearReverse")) / 1000.0, 4)
    final_min = round(_float(gear.get("finalgearMIN")) / 1000.0, 4)
    final_max = round(_float(gear.get("finalgearMAX")) / 1000.0, 4)
    final_default = round(_float(gear.get("finalgearDF")) / 1000.0, 4)
    shift = [_int(gear.get("LowGearPos")), _int(gear.get("ReverseGearPos")),
             _int(gear.get("GearPattern"))]
    auto_set = bool(_int(gear.get("gearflag")) == 1 and not ratios)

    rear_init = _lsd_triplet(lsd, "LSDparam", "R")
    rear_acc = _lsd_triplet(lsd, "LSDparam2", "R")
    rear_brk = _lsd_triplet(lsd, "LSDparam3", "R")
    lsd_adj = int(any(v[0] != v[1] for v in (rear_init, rear_acc, rear_brk)))

    drivetype = _int(dt.get("drivetype"))
    displacement_raw = str(engine.get("discplacement") or "").strip()
    displacement = (displacement_raw if displacement_raw.endswith("cc")
                    else f"{displacement_raw}cc" if displacement_raw else "")

    suspension = {
        "suspension_id": _int(su.get("RowId")),
        "front_height_mm": [_int(su.get("rideheightMINF")), _int(su.get("rideheightMAXF")),
                            _int(su.get("rideheightDFF"))],
        "rear_height_mm": [_int(su.get("rideheightMINR")), _int(su.get("rideheightMAXR")),
                           _int(su.get("rideheightMDFR"))],
        "front_camber_deg": _triplet(su, "camberMINF", "camberMAXF", "camberDFF", 0.1),
        "rear_camber_deg": _triplet(su, "camberMINR", "camberMAXR", "camberDFR", 0.1),
        # GT4 toe columns are unsigned with 128 as zero.
        "front_toe_deg": [round((_int(su.get(k)) - 128) / 100.0, 4)
                          for k in ("toeMINF", "toeMAXF", "toeDFF")],
        "rear_toe_deg": [round((_int(su.get(k)) - 128) / 100.0, 4)
                         for k in ("toeMINR", "toeMAXR", "toeDFR")],
        "front_spring_kgf_per_mm": _triplet(su, "springrateMINF", "springrateMAXF", "springrateDFF", 0.1),
        "rear_spring_kgf_per_mm": _triplet(su, "springrateMINR", "springrateMAXR", "springrateDFR", 0.1),
        "front_motion_ratio": round(_int(su.get("leverratioDFF"), 75) / 100.0, 3),
        "rear_motion_ratio": round(_int(su.get("leverratioDFR"), 75) / 100.0, 3),
        "damper_adjusters": [_damper_adjuster(su, keys) for keys in DAMPER_COLUMNS],
        "front_anti_roll_bar": _anti_roll(su, "F"),
        "rear_anti_roll_bar": _anti_roll(su, "R"),
    }

    layout = _int(ch.get("WheelLayout"))
    tread_front, tread_rear = _int(rm.get("chassisTreadF")), _int(rm.get("chassisThreadR"))
    if layout == 2 and tread_front == 0 and tread_rear > 0:
        topology = "single_front"
    elif layout == 0 and tread_front > 0 and tread_rear > 0:
        topology = "four_wheels"
    else:
        topology = "unresolved"
    raw = dict(record)
    raw["tires"] = record.get("tire_links") or {}
    raw["default_parts"] = record.get("defaults") or {}
    # GT4 categories 0/1/2 correspond to GT7 road/race/tuned classes.
    # Category 100 is GT4's special/classic/novelty class (Tank Car, Model T,
    # Midget, Daimler Motor Carriage, Benz Patent Motor Wagen); GT7 has no
    # equivalent class, so map it to road with an explicit audit record.
    category_raw = _int(car.get("Category"))
    if category_raw in (0, 1, 2):
        category_kind, category_status = category_raw, "mapped"
    elif category_raw == 100:
        category_kind, category_status = 0, "special_to_road_fallback"
    else:
        category_kind, category_status = None, "unresolved"
    return {
        "car_id": _int(car.get("RowId")),
        "orig_label": str(car.get("Label") or ""),
        "model_code": str(record["model_code"]),
        "year": _int(car.get("Year")),
        "price_cr": _int(car.get("Price")),
        "maker_id": _int(car.get("Maker")),
        "maker_code": None,
        "vehicle_category": {
            "source_raw": category_raw,
            "target_kind": category_kind,
            "status": category_status,
        },
        "default_part_ids": {
            "2": _int(br.get("RowId")),
            "4": _int(su.get("RowId")),
            "11": _int(dt.get("RowId")),
            "23": _int(lsd.get("RowId")),
        },
        "engine": {
            "engine_id": _int(engine.get("RowId")),
            "sound_id": _int(engine.get("soundNum")),
            "displacement": displacement,
            "layout": str(engine.get("enginetype") or ""),
            "valvetrain": str(engine.get("cam") or ""),
            "aspiration": str(engine.get("aspiration") or ""),
            "peak_display_ps": _int(engine.get("psvalue")),
            "redline_rpm": _int(engine.get("RedLine")) * 100,
            "limiter_rpm": _int(engine.get("revlimit")) * 100,
            "shift_rpm": _int(engine.get("shiftlimit")) * 100,
            "idle_rpm": 0,
            "clutch_meet_rpm": _int(engine.get("clutchmeetrpm")) * 10,
            "torque_curve": curve,
        },
        "chassis": {
            "chassis_id": _int(ch.get("RowId")),
            "length_mm": _int(ch.get("length")),
            "width_mm": _int(rm.get("chassisWidth")),
            "height_mm": _int(ch.get("height")),
            "wheelbase_mm": _int(ch.get("wheelbase")),
            "mass_kg": _int(ch.get("mass")),
            "tread_front_mm": tread_front,
            "tread_rear_mm": tread_rear,
            "wheel_layout_raw": layout,
            "topology": topology,
            "front_weight_pct": _float(ch.get("percentageF")),
            "ride_height_mm": [_int(su.get("rideheightDFF")), _int(su.get("rideheightMDFR"))],
            "drag_coefficient": round(_float(rm.get("cd")) / 100.0, 4),
            "front_downforce": _triplet(rm, "clMINF", "clMAXF", "clDFF", 0.01),
            "rear_downforce": _triplet(rm, "clMINR", "clMAXR", "clDFR", 0.01),
            "secondary_downforce": [round(_float(rm.get("clDFF")) * 0.01, 4),
                                    round(_float(rm.get("clDFR")) * 0.01, 4)],
            "axle_settings": [_int(rm.get("susarmF"), 20), _int(rm.get("susarmR"), 20)],
        },
        "gear": (
            {"gear_id": _int(gear.get("RowId")), "gear_count": count, "ratios": [],
             "reverse_ratio": reverse, "final_drive_min": final_min,
             "final_drive_max": final_max, "final_drive": final_default,
             "gear_type": _int(gear.get("geartype")), "shift_pattern": None,
             "shift_code": shift,
             "auto_set": True,
             "speed_range_kmh": [_int(gear.get("maxspeedMIN")) * 10,
                                 _int(gear.get("maxspeedMAX")) * 10,
                                 _int(gear.get("maxspeedDF")) * 10]}
            if auto_set else
            {"gear_id": _int(gear.get("RowId")), "gear_count": count, "ratios": ratios,
             "reverse_ratio": reverse, "final_drive_min": final_min,
             "final_drive_max": final_max, "final_drive": final_default,
             "gear_type": _int(gear.get("geartype")), "shift_pattern": None,
             "shift_code": shift,
             "auto_set": False}
        ),
        "lsd": {
            "lsd_id": _int(lsd.get("RowId")), "category": lsd_adj,
            "front": {"type_code": _int(lsd.get("difftypeF")),
                      "initial_torque": _lsd_triplet(lsd, "LSDparam", "F"),
                      "acceleration": _lsd_triplet(lsd, "LSDparam2", "F"),
                      "braking": _lsd_triplet(lsd, "LSDparam3", "F")},
            "rear": {"type_code": _int(lsd.get("difftypeR")),
                     "initial_torque": rear_init, "acceleration": rear_acc,
                     "braking": rear_brk},
        },
        "drivetrain": {
            "drivetrain_id": _int(dt.get("RowId")),
            "layout": drivetype,
            "layout_name": DRIVETRAIN_NAMES.get(drivetype, ""),
            "inertia": round(_float(dt.get("iflywheel")) / 1000.0, 4),
            "type4wd": _int(dt.get("type4WD"), 254),
            "parameters_raw": [_int(dt.get(k)) for k in
                               ("iflywheel", "enginebrake", "iwheelF", "iwheelR",
                                "ipropF", "ipropR")],
        },
        "brake": {
            "brake_id": _int(br.get("RowId")),
            "front_raw": _int(br.get("BraketorqueF")),
            "rear_raw": _int(br.get("BraketorqueR")),
            "sidebrake_raw": _int(br.get("Sidebraketorque")),
        },
        "suspension": suspension,
        "gt4_raw": raw,
    }
