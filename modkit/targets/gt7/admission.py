# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Generation-neutral admission checks for assembled GT7 tables and previews.

The six-car flow originally owned both the six-car baseline policy and the
per-vehicle table verification. Keep the reusable graph checks here so a
single vehicle, an extra source generation, or a merged preview can run the
same final readback without depending on the six-car reference pack.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any, Callable

from modkit.formats.gt7 import dmsb_writer as writer
from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.formats.gt7 import vfs as pvfs


UNSET = 0xFFFFFFFF


def _table(editor: Callable[[str], Any], name: str):
    try:
        return editor(name)
    except (KeyError, TypeError):
        return None


def _by_id(ed, offset: int = 0) -> dict[int, Any]:
    return {ed.u32(row, offset): row for row in ed.rows}


def _by_str(ed, offset: int = 8) -> dict[str, Any]:
    return {ed.get_str(row, offset): row for row in ed.rows}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _verify_gt4_motion(label, spec, chassis, gear):
    from modkit.targets.gt7 import stock_import
    _require(chassis is not None and len(chassis) == 464, f"{label}: missing GT4 chassis")
    if spec.get("gt4_basic_kinematics"):
        _require(chassis[0x194:0x1CC] == stock_import.GT4_BASIC_KINEMATICS,
                 f"{label}: GT4 kinematics readback mismatch")
    fixed = spec.get("gt4_fixed_short_gear")
    if fixed:
        _require(struct.unpack_from("<I", chassis, 0xA4)[0] > 0, f"{label}: empty stock fuel tank")
        count = fixed["gear_count"]
        _require(gear is not None and len(gear) == 304 and count in (1, 2)
                 and struct.unpack_from("<3I", gear, 0x18) == (8000, 0, count)
                 and gear[0xD0:0xDC] == bytes(12), f"{label}: GT4 short gearbox mismatch")
        ratios = (*fixed["ratios"], *([0.0] * (11 - count)), fixed["reverse_ratio"],
                  fixed["final_drive_min"], fixed["final_drive_max"], fixed["final_drive"])
        _require(struct.unpack_from("<15d", gear, 0x28) == ratios,
                 f"{label}: GT4 fixed ratios mismatch")


def _verify_gt4_tire(label, spec, axle, wheel, material):
    from modkit.targets.gt7 import stock_import
    rim, _, width, diameter = spec["stock_axles"][axle]
    if rim > 25:
        mode = struct.unpack_from("<I", wheel, 0x34 + 4 * axle)[0]
        outer = struct.unpack_from("<f", wheel, 0x3C + 4 * axle)[0]
        size = struct.unpack_from("<3f", wheel, 0x1C + 12 * axle)
        _require(mode == 1 and math.isclose(outer, diameter, abs_tol=1e-3)
                 and size == (stock_import.GT4_CLAMPED_TIRE_RIM_IN, 0.0, width),
                 f"{label}: GT4 explicit diameter mismatch")
    _require(material is not None and len(material) >= 0x3C, f"{label}: missing GT4 tire material")
    profile = struct.unpack_from("<9f", material, 0x18)
    swap_flags = struct.unpack_from("<I", wheel, 0x54)[0]
    if spec.get("gt4_invisible_tire"):
        expected_model = spec.get("gt4_invisible_tire_model_id")
        _require(expected_model is not None and swap_flags == 0,
                 f"{label}: GT4 invisible tire requires wheel-swap lock (+0x54=0) and model id")
        expected = stock_import.GT4_INVISIBLE_TIRE_PROFILE
    else:
        expected_model = stock_import.GT4_TUCKED_TIRE_MODEL_ID
        _require(swap_flags == 0x101,
                 f"{label}: GT4 tucked tire expected wheel-swap flag 0x101, got {swap_flags:#x}")
        expected = stock_import.gt4_tire_profile(rim, diameter)
    _require(profile[0] == expected[0] == spec["gt4_tire_lips_mm"][axle]
             and all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(profile, expected))
             and struct.unpack_from("<I", material, 0x04)[0] == stock_import.GT4_TIRE_MATERIAL_DONOR_FAMILY
             and struct.unpack_from("<I", material, 0x10)[0] == expected_model,
             f"{label}: GT4 tire profile mismatch")
    stock_import.verify_tire_material_profile(
        profile, rim_in=rim, outer_diameter_mm=diameter, section_width_mm=width,
    )


def verify_car_links(editor: Callable[[str], Any], cars: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Verify per-car identity and cross-table links in final GPB/DMSB tables.

    ``editor(name)`` returns a DmsbEditor-like object for a table basename
    without the ``.dmsb`` suffix. ``cars`` is the manifest ``cars`` mapping
    (label -> at least ``car_id`` and ``model_code``). Returns a small report
    with the number of cars checked. Raises ``ValueError`` on the first
    broken link; all table structure assumptions are explicit rather than
    inferred from row contents.
    """
    required = ("CarCodeList", "MODEL_INFO", "VARIATION_CARLIST", "PerformanceInfo",
                "NormalWHEEL", "ENGINE", "EngineList", "EnginePartsList",
                "PartsList", "PartsCategoryList")
    tables = {name: _table(editor, name) for name in required}
    missing = [name for name, ed in tables.items() if ed is None]
    if missing:
        raise ValueError("Missing required tables: " + ", ".join(missing))
    cc = tables["CarCodeList"]
    mi = tables["MODEL_INFO"]
    vc = tables["VARIATION_CARLIST"]
    pi = tables["PerformanceInfo"]
    nw = tables["NormalWHEEL"]
    eng = tables["ENGINE"]
    el = tables["EngineList"]
    epl = tables["EnginePartsList"]
    pl = tables["PartsList"]
    pcl = tables["PartsCategoryList"]
    gear = _table(editor, "GEAR")
    chassis = _table(editor, "CHASSIS")
    var = _table(editor, "VARIATION")
    su = _table(editor, "SUSPENSION")
    tk = _table(editor, "TURBINEKIT")
    aw = _table(editor, "ACTIVEWING")
    steer = _table(editor, "STEER")
    side_brake = _table(editor, "SIDE_BRAKE")
    custom = _table(editor, "CARCUSTOM_INFO")
    tire = _table(editor, "TIRE")
    compound = _table(editor, "TIRECOMPOUND")
    tire_set = _table(editor, "TIRE_SET")
    tire_material = _table(editor, "TIRE_MATERIAL")

    ids = [cc.u32(row, 0) for row in cc.rows]
    _require(len(ids) == len(set(ids)), "Duplicate vehicle IDs in CarCodeList")
    cc_by_label = _by_str(cc, 8)
    mi_by_code = _by_str(mi, 8)
    nw_by_label = _by_str(nw, 8)
    vc_by_label = _by_str(vc, 8)
    el_by_id = _by_id(el)
    epl_by_id = _by_id(epl)
    side_by_id = {} if side_brake is None else _by_id(side_brake)
    pl_by_id = _by_id(pl)
    pcl_by_id = _by_id(pcl)
    eng_by_id = _by_id(eng)
    gear_by_id = {} if gear is None else _by_id(gear)
    chassis_by_id = {} if chassis is None else _by_id(chassis)
    pi_by_label: dict[str, list[Any]] = {}
    for row in pi.rows:
        pi_by_label.setdefault(pi.get_str(row, 0x18), []).append(row)

    var_ids = set() if var is None else {var.u32(row, 0) for row in var.rows}
    su_by_id = {} if su is None else _by_id(su)
    tk_ids = set() if tk is None else {tk.u32(row, 0) for row in tk.rows}
    aw_ids = set() if aw is None else {aw.u32(row, 0) for row in aw.rows}
    steer_ids = set() if steer is None else {steer.u32(row, 0) for row in steer.rows}
    custom_ids = set() if custom is None else {custom.u32(row, 0) for row in custom.rows}
    tire_ids = set() if tire is None else {tire.u32(row, 0) for row in tire.rows}
    tire_by_id = {} if tire is None else _by_id(tire)
    compound_ids = set() if compound is None else {compound.u32(row, 0) for row in compound.rows}
    tire_set_by_id = {} if tire_set is None else _by_id(tire_set)
    tire_material_by_id = {} if tire_material is None else _by_id(tire_material)

    wing_types: dict[str, int] = {}
    suspension_types: dict[str, int] = {}
    missing_turbines: list[str] = []
    for label, spec in cars.items():
        car_id = int(spec["car_id"])
        model_code = str(spec["model_code"])
        row = cc_by_label.get(label)
        _require(row is not None and cc.u32(row, 0) == car_id, f"{label}: missing/mismatched CarCodeList")
        el_id, pcl_id = cc.u32(row, 0x10), cc.u32(row, 0x14)
        _require(el_id in el_by_id, f"{label}: CarCodeList->EngineList {el_id} missing")
        _require(pcl_id in pcl_by_id, f"{label}: CarCodeList->PartsCategoryList {pcl_id} missing")
        _require(el_id in pl_by_id, f"{label}: CarCodeList->PartsList {el_id} missing")
        erow, prow, crow = el_by_id[el_id], pl_by_id[el_id], pcl_by_id[pcl_id]
        engine_id = el.u32(erow, 0x10)
        ch_id = el.u32(erow, 0x14)
        _require(engine_id in eng_by_id, f"{label}: EngineList->ENGINE {engine_id} missing")
        _require(el.u32(erow, 0x14) == ch_id, f"{label}: EngineList chassis mismatch")
        _require(pl.u32(prow, 0x24) == ch_id, f"{label}: PartsList chassis mismatch")
        gear_id = pl.u32(prow, 0x2C)
        _require(gear is None or gear_id in gear_by_id, f"{label}: PartsList->GEAR {gear_id} missing")
        _require(epl.u32(crow, 0x48) == ch_id, f"{label}: PartsCategoryList chassis mismatch")
        _require(pl.u32(prow, 0x24) == pcl.u32(crow, 0x48), f"{label}: chassis link mismatch")
        epl_id = pcl.u32(crow, 0x4C)
        _require(epl_id in epl_by_id, f"{label}: EnginePartsList {epl_id} missing")
        epl_row = epl_by_id[epl_id]
        _require(epl.u32(epl_row, 0x10) == el_id, f"{label}: EnginePartsList->EngineList mismatch")
        _require(epl.u32(epl_row, 0x14) == engine_id, f"{label}: EnginePartsList->ENGINE mismatch")
        _require(epl.u32(epl_row, 0x18) == pl.u32(prow, 0x24), f"{label}: EnginePartsList->chassis mismatch")
        _require(pcl.u32(crow, 0x60) == gear_id, f"{label}: PartsCategoryList gear mismatch")
        if spec.get("gt4_basic_kinematics") or spec.get("gt4_fixed_short_gear"):
            _verify_gt4_motion(label, spec, chassis_by_id.get(ch_id), gear_by_id.get(gear_id))

        erow_eng = eng_by_id[engine_id]
        if eng.row_size >= 0x12:
            eng_label = eng.get_str(erow_eng, 0x10)
            if eng_label:
                _require(eng_label == label, f"{label}: ENGINE label mismatch {eng_label!r}")
        sound = (spec.get("engine_refs") or {}).get("sound_bank_id")
        if sound is not None and eng.row_size >= 0x248:
            _require(eng.u32(erow_eng, 0x244) == int(sound), f"{label}: sound bank mismatch")

        wrow = nw_by_label.get(label)
        _require(wrow is not None, f"{label}: missing NormalWHEEL")
        _require(nw.u32(wrow, 0x10) == car_id, f"{label}: NormalWHEEL car id mismatch")
        _require(nw.u32(wrow, 0x14) == int(model_code), f"{label}: NormalWHEEL model code mismatch")
        if nw.row_size >= 0x60:
            _require(nw.get_str(wrow, 0x58) == label, f"{label}: NormalWHEEL label +0x58 mismatch")
        gt4_profile = "gt4_tire_lips_mm" in spec
        if gt4_profile:
            _require(tire_set is not None and tire_material is not None and nw.row_size >= 0x70
                     and len(spec.get("stock_axles") or []) == len(spec["gt4_tire_lips_mm"]) == 2,
                     f"{label}: incomplete GT4 tire profile")
        if tire_set is not None and nw.row_size >= 0x70:
            for axle, off in enumerate((0x68, 0x6C)):
                ts_id = nw.u32(wrow, off)
                _require(ts_id in tire_set_by_id,
                         f"{label}: NormalWHEEL tire_shape +0x{off:X}={ts_id} missing from TIRE_SET")
                if tire_material is not None:
                    ts_row = tire_set_by_id[ts_id]
                    for moff in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34):
                        tm_id = tire_set.u32(ts_row, moff)
                        _require(tm_id == 0 or tm_id in tire_material_by_id,
                                 f"{label}: TIRE_SET {ts_id} -> TIRE_MATERIAL {tm_id} missing")
                        if gt4_profile:
                            _verify_gt4_tire(label, spec, axle, wrow, tire_material_by_id.get(tm_id) if tm_id else None)

        mrow = mi_by_code.get(model_code)
        _require(mrow is not None and mi.u32(mrow, 0x10) == car_id, f"{label}: MODEL_INFO mismatch")
        if custom is not None and mi.row_size >= 472:
            for off in (*range(160, 368, 4), *range(432, 472, 4)):
                ref = mi.u32(mrow, off)
                if ref not in (0, UNSET):
                    _require(ref in custom_ids, f"{label}: MODEL_INFO->CARCUSTOM_INFO {ref} missing")

        vrow = vc_by_label.get(label)
        _require(vrow is not None and vc.u32(vrow, 0) == car_id, f"{label}: VARIATION_CARLIST mismatch")
        paints = [(spec.get(k) or {}).get("texture_variants") for k in ("body", "race_body")]
        if any(paints):
            _require(var is not None and all(paints), f"{label}: incomplete factory texture tiers")
            by_color = _by_id(var)
            links = [vc.u32(vrow, off) for off in range(0x1C, min(vc.row_size, 0x21C), 4)]
            ids = [v for v in links if v not in (0, UNSET)]
            _require(links[:len(ids)] == ids and all(v in by_color for v in ids),
                     f"{label}: incomplete dealer paint links")
            chips = [var.u32(by_color[v], 0x10) for v in ids]
            _require(all(p["chips"] == chips for p in paints), f"{label}: dealer paint order mismatch")
        if var is not None:
            for off in range(0x1C, min(vc.row_size, 0x21C), 4):
                vid = vc.u32(vrow, off)
                if vid not in (0, UNSET):
                    _require(vid in var_ids, f"{label}: VARIATION_CARLIST color id {vid} missing")
        _require(any(pi.u32(r, 0x10) == car_id for r in pi_by_label.get(label, ())),
                 f"{label}: PerformanceInfo link missing")

        control = spec.get("controls") or {}
        sid = control.get("steering_id")
        if sid is not None:
            _require(steer is None or int(sid) in steer_ids, f"{label}: STEER id {sid} missing")
            if pl.row_size >= 0x24 and pcl.row_size >= 0x44:
                _require(pl.u32(prow, 0x20) == int(sid), f"{label}: PartsList steer mismatch")
                _require(pcl.u32(crow, 0x40) == int(sid), f"{label}: PartsCategoryList steer mismatch")

        if "gt4_limr" in spec or spec.get("gt4_fixed_bumpstops") is not None:
            _require(su is not None and pl.row_size >= 0x34 and pcl.row_size >= 0x78
                     and pl.u32(prow, 0x30) != UNSET, f"{label}: missing GT4 suspension")
        if su is not None and pl.row_size >= 0x34 and pcl.row_size >= 0x78:
            sus_id = pl.u32(prow, 0x30)
            if sus_id != UNSET:
                _require(sus_id in su_by_id, f"{label}: PartsList->SUSPENSION {sus_id} missing")
                sus_row = su_by_id[sus_id]
                category = su.u32(sus_row, 0x18)
                _require(9000 <= category <= 9004, f"{label}: SUSPENSION category {category} out of range")
                slot = 0x74 + 4 * (category - 9000)
                _require(pcl.u32(crow, slot) == sus_id, f"{label}: PartsCategoryList suspension slot mismatch")
                if spec.get("gt4_fixed_bumpstops") is not None:
                    actual = list(struct.unpack_from("<4d", sus_row, 0xE0))
                    _require(actual == spec["gt4_fixed_bumpstops"], f"{label}: GT4 bumpstop readback mismatch")
                if "gt4_limr" in spec:
                    actual = [su.f64(sus_row, i) for i in (0x100, 0x108)]
                    _require(actual == spec["gt4_limr"]["written"]
                             and all(0 < x < float("inf") for x in actual),
                             f"{label}: GT4 limr readback mismatch")
                if spec.get("gt4_single_front_stability"):
                    info = spec["gt4_single_front_stability"]
                    springs = [su.f64(sus_row, i) for i in (0x120, 0x128, 0x130)]
                    freqs = [su.f64(sus_row, i) for i in (0x3A8, 0x3B0, 0x3B8)]
                    _require(springs == info["written_spring_kgf_per_mm"]
                             and freqs == info["frequency_hz"],
                             f"{label}: GT4 single-front stability readback mismatch")
                for axle, off in (("front", 0x2E0), ("rear", 0x300)):
                    expected_preserved = (spec.get("gt4_arb_zero_preserved") or {}).get(axle)
                    if expected_preserved is not None:
                        actual = list(struct.unpack_from("<2d", sus_row, off))
                        _require(actual == [0.0, 0.0],
                                 f"{label}: GT4 {axle} zero anti-roll bar readback mismatch: {actual}")
                    expected = (spec.get("gt4_arb_zero_replaced") or {}).get(axle)
                    if expected is not None:
                        actual = list(struct.unpack_from("<2d", sus_row, off))
                        _require(actual == expected and all(x > 0 for x in actual),
                                 f"{label}: GT4 {axle} anti-roll bar readback mismatch")
                expected_camber_gain = spec.get("gt4_single_front_camber_gain")
                if expected_camber_gain is not None:
                    actual_cg = su.f64(sus_row, 0x60)
                    _require(math.isclose(actual_cg, float(expected_camber_gain), abs_tol=1e-9) and actual_cg > 0.0,
                             f"{label}: GT4 single-front camber gain override readback mismatch: {actual_cg}")
                sus_type = su.u32(sus_row, 0x318) if su.row_size >= 0x31C else 0
                _require(0 <= sus_type < 12, f"{label}: ActiveSuspensionType {sus_type} outside engine table")
                suspension_types[str(sus_type)] = suspension_types.get(str(sus_type), 0) + 1

        if side_brake is not None and pcl.row_size >= 0x38:
            sb_id = pcl.u32(crow, 0x34)
            if sb_id != UNSET:
                _require(sb_id in side_by_id, f"{label}: PartsCategoryList->SIDE_BRAKE {sb_id} missing")
                _require(side_brake.get_str(side_by_id[sb_id], 16) == label,
                         f"{label}: SIDE_BRAKE {sb_id} label mismatch")

        if tire is not None and pl.row_size >= 0x48:
            for off, axle in ((56, 1), (64, 2)):
                tire_id = pl.u32(prow, off)
                if tire_id != UNSET:
                    _require(tire_id in tire_ids, f"{label}: PartsList->TIRE {tire_id} missing")
                    _require(pl.u32(prow, off + 4) == axle, f"{label}: tire axle slot mismatch")
                    if compound is not None:
                        trow = tire_by_id[tire_id]
                        for coff in (0x28, 0x2C, 0x30):
                            cid = tire.u32(trow, coff)
                            if cid != UNSET:
                                _require(cid in compound_ids,
                                         f"{label}: TIRE {tire_id}->TIRECOMPOUND {cid} missing")

        if pl.row_size >= 0x6C and pcl.row_size >= 0xF4:
            aw_pl, aw_pcl = pl.u32(prow, 0x68), pcl.u32(crow, 0xF0)
            _require(aw_pl == aw_pcl, f"{label}: ACTIVEWING double link mismatch")
            if aw_pl != UNSET:
                _require(aw is not None and aw_pl in aw_ids, f"{label}: ACTIVEWING {aw_pl} missing")
                arow = next((r for r in aw.rows if aw.u32(r, 0) == aw_pl), None)
                _require(arow is not None, f"{label}: ACTIVEWING {aw_pl} missing")
                for off in range(0x1C, 0x3C, 4):
                    value = aw.u32(arow, off)
                    _require(value <= 255, f"{label}: ACTIVEWING field +0x{off:X}={value} exceeds byte field")
                aw_type = aw.u32(arow, 0x1C)
                _require(aw_type > 0, f"{label}: ACTIVEWING type must be positive")
                wing_types[str(aw_type)] = wing_types.get(str(aw_type), 0) + 1

        if el.row_size >= 0x2C and epl.row_size >= 0x74:
            turbo = el.u32(erow, 0x28)
            if turbo != UNSET:
                _require(tk is not None and turbo in tk_ids, f"{label}: EngineList->TURBINEKIT {turbo} missing")
                trow = next((r for r in tk.rows if tk.u32(r, 0) == turbo), None)
                _require(trow is not None, f"{label}: TURBINEKIT {turbo} missing")
                category = tk.u32(trow, 0x18) - 17000
                _require(0 <= category <= 4, f"{label}: TURBINEKIT category {category} out of range")
                _require(epl.u32(epl_row, 0x64 + 4 * category) == turbo,
                         f"{label}: EnginePartsList turbine link mismatch")
            elif eng.row_size >= 0x50 and eng.get_str(erow_eng, 0x48).strip().upper() == 'TURBO':
                missing_turbines.append(label)
    return {"cars": len(cars), "tables": len(required),
            "active_wing_types": wing_types, "active_suspension_types": suspension_types,
            "missing_turbines": sorted(set(missing_turbines))}


def verify_camera_tables(data: bytes) -> None:
    """Validate CAR5 camera poses and lens values, including the extended table."""
    _require(len(data) >= 0x18 and data[:4] == b'CAR5', "Invalid CAR5 header")
    main, = struct.unpack_from('<Q', data, 0x10)
    _require(0 < main <= len(data) - 0x1B8, "Invalid CAR5 main table")
    for field, stride in ((0x78, 32), (0x1A8, 40)):
        count, start = struct.unpack_from('<I4xQ', data, main + field)
        if stride == 40 and count == start == 0:
            continue
        _require(count == 34 and 0 < start <= len(data) - count * stride,
                 f"Invalid CAR5 camera table with stride {stride}")
        for i in range(count):
            row = struct.unpack_from('<7f', data, start + i * stride)
            _require(all(map(math.isfinite, row)), f"Non-finite CAR5 camera {i} (stride {stride})")


def verify_retired_wheel_ranges(data: bytes, *, race: bool) -> None:
    """Unused HQ wheel slots may still be visited by the subdivision pass."""
    _require(len(data) >= 0xF0 and data[:4] == b'4LDM', "Invalid wheel header")
    cpu, = struct.unpack_from('<I', data, 8)
    count, = struct.unpack_from('<I', data, 0x34)
    table, = struct.unpack_from('<Q', data, 0xE8)
    _require(0 < table < table + 128 * count <= cpu <= len(data), "Invalid wheel table")
    for slot in range(count):
        mesh = table + 128 * slot
        a, b = struct.unpack_from('<HH', data, mesh + 56)
        start, = struct.unpack_from('<Q', data, mesh + 120)
        stop = start + 16 * max(a + b, 1)
        _require(0 < start < stop <= cpu, f"Invalid wheel range {slot}")
        for flags, first, size, patches in struct.iter_unpack('<4I', data[start:stop]):
            if size == 0:
                # Legacy race programs retain type tags with zero patch count.
                _require(not first and not patches and (race or not flags),
                         f"Retired wheel range still active at slot {slot}")


def verify_preview(out: Path | str, *, manifest: Path | str | None = None,
                   expected_inserted: dict[str, Any] | None = None,
                   geometry: bool = True) -> dict[str, Any]:
    """Read back a plaintext PVFS preview and verify hashes, payloads, and links.

    This is intentionally independent of the six-car reference pack. It checks
    the manifest's PVFS index/volume hashes, inserted VFS slots, inserted model
    geometry, race lamp state when recorded, and the assembled table graph.
    """
    out = Path(out)
    meta_path = Path(manifest) if manifest is not None else out / "deploy_manifest.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    pvfs_meta = meta.get("pvfs") or {}
    index_rel = pvfs_meta.get("index")
    _require(bool(index_rel), "Manifest has no plaintext PVFS index")
    index_path = out / index_rel
    _require(index_path.is_file(), f"Missing PVFS index {index_path}")
    _require(_sha256(index_path) == pvfs_meta.get("index_sha256"), "PVFS index hash mismatch")
    for rel, digest in (pvfs_meta.get("volume_sha256") or {}).items():
        vol = index_path.parent / rel
        _require(vol.is_file() and _sha256(vol) == digest, f"PVFS volume hash mismatch: {rel}")
    vfs = pvfs.GT7Vfs.open(index_path)
    slots = meta.get("inserted_vfs_slots") or {}
    _require(len(set(slots.values())) == len(slots), "Duplicate inserted VFS slots")
    if expected_inserted is not None:
        _require(set(slots) == set(expected_inserted), "Inserted VFS slot set mismatch")
    for path, slot in slots.items():
        hit = vfs.lookup(path)
        _require(hit is not None, f"Missing inserted path: {path}")
        _require(vfs.index.slot(hit.path) == slot, f"Inserted slot mismatch: {path}")
        _require(hit.node.uncompressed_size > 0, f"Empty inserted resource: {path}")
        if path.startswith('car/') and path.endswith('/info'):
            try:
                verify_camera_tables(vfs.read_node(hit.node))
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    if geometry:
        from modkit.targets.gt7.audit_overlay import geometry as geometry_audit
        for path in slots:
            if path.endswith(("/body", "/wheel", "/interior")):
                data = vfs.read_node(vfs.lookup(path)[2])
                geometry_audit(data)
                if path.endswith('/wheel'):
                    try:
                        verify_retired_wheel_ranges(data, race=path.endswith('/race/wheel'))
                    except ValueError as exc:
                        raise ValueError(f"{path}: {exc}") from exc
            elif path.startswith(("tire/hq/m", "tire/race/m")):
                from modkit.targets.gt7 import gt4_vehicle
                data = vfs.read_node(vfs.lookup(path)[2])
                _require(data[:4] == b'4LDM', f"{path}: invalid tire 4LDM header")
                cpu_size, gpu_size = struct.unpack_from("<II", data, 8)
                _require(cpu_size <= 26_624, f"{path}: tire CPU size {cpu_size} exceeds pool ceiling 26624")
                gpu_limit = 220_000 if path.startswith("tire/race/") else 1_800_000
                _require(gpu_size <= gpu_limit, f"{path}: tire GPU size {gpu_size} exceeds pool ceiling {gpu_limit}")
                tire_mdl = gt7_mdl4.parse_mdl4(data, None)
                _require(tire_mdl._mesh_cnt == 0, f"{path}: custom tire 4LDM must have _mesh_cnt == 0, got {tire_mdl._mesh_cnt}")
                zfunc, flags = gt4_vehicle.read_invisible_tire_state(data)
                _require(zfunc == gt4_vehicle.INVISIBLE_TIRE_ZFUNC_NEVER
                         and (flags & (gt4_vehicle.INVISIBLE_TIRE_CLEAR_WRITE_MASK
                                       | gt4_vehicle.INVISIBLE_TIRE_DEPTH_ENABLE_MASK))
                         == gt4_vehicle.INVISIBLE_TIRE_DEPTH_ENABLE_MASK,
                         f"{path}: custom tire render state is not invisible (zfunc={zfunc:#x}, flags={flags:#010x})")
        from modkit.targets.gt7 import surface_audit
        from modkit.targets.gt7.cockpit import pose_mismatch
        from modkit.targets.gt7 import gt4_vehicle, stock_import
        for label, car in (meta.get("cars") or {}).items():
            stats = car.get("race_body") or {}
            # Older single-template previews record source routes before
            # vertex welding. They have no per-tier donor or transfer contract.
            if stats.get("light_states") is not None and not (stats.get("source_routes") and stats.get("donor_profile")):
                raw = vfs.read_node(vfs.lookup(car["vfs_dir"] + "/race/body")[2])
                surface_audit.lamps(gt7_mdl4.parse_mdl4(raw, None), stats, race=True)
            vfs_dir = car.get("vfs_dir")
            expected_bead = None
            if "gt4_tire_lips_mm" in car:
                _require(bool(vfs_dir), f"{label}: missing GT4 wheel directory")
                expected_bead = tuple(stock_import.gt4_wheel_bead_mm(r, d)
                                      for r, _, _, d in car["stock_axles"])
            if not vfs_dir:
                continue
            info_stats = car.get("info") or {}
            if info_stats.get("bench_view") or info_stats.get("view_report"):
                from modkit.targets.gt7 import bench_clearance, car5_cameras
                hit = vfs.lookup(vfs_dir + "/info")
                _require(hit is not None, f"{label}: missing CAR5 info")
                info = vfs.read_node(hit[2])
                if info_stats.get("bench_view"):
                    views = car5_cameras.verify_car5_cameras(info, is_open_top=True, bench_view=True)
                    _require(views["ok"], f"{label}: {views['issues']}")
                if info_stats.get("view_report"):
                    bench_clearance.verify_mounts(info)
                    measured = info_stats["view_report"].get("backrest", {}).get("status") == "measured"
                    tiller = info_stats["view_report"].get("tiller_bounds") and car.get("body_donor") != "legacy_787b"
                    if measured or tiller:
                        for tier in ("hq", "race"):
                            hit = vfs.lookup(f"{vfs_dir}/{tier}/body")
                            _require(hit is not None, f"{label}: missing {tier} bench body")
                            bench_model = gt7_mdl4.parse_mdl4(vfs.read_node(hit[2]))
                            if measured:
                                bench_clearance.verify_pose(info, bench_model)
                            if tiller:
                                bench_clearance.verify_tiller(info, bench_model)
            wheels = {k: car.get(k) or {} for k in ("wheel", "race_wheel")}
            if any(w.get("source_shadow_bounds") for w in wheels.values()):
                for tier, key in (("hq", "wheel"), ("race", "race_wheel")):
                    hit = vfs.lookup(f"{vfs_dir}/{tier}/wheel")
                    layout = wheels[key].get("wheel_layout")
                    _require(hit is not None and wheels[key].get("source_shadow_bounds")
                             and layout in ("single_front", "four_wheels")
                             and layout == car.get("gt4_topology", wheels["wheel"].get("wheel_layout")),
                             f"{label}: missing or inconsistent {tier} wheel shadow layout")
                    gt4_vehicle.verify_wheel_shadows(
                        gt7_mdl4.parse_mdl4(vfs.read_node(hit[2]), None),
                        single_front=layout == "single_front", race=tier == "race")
            if expected_bead is not None or car.get("hq_mode") == "gt4_import" or car.get("gt4_brand"):
                for wsuffix in ("hq/wheel", "race/wheel"):
                    whit = vfs.lookup(vfs_dir + "/" + wsuffix)
                    if whit is None:
                        _require(expected_bead is None, f"{label}: missing {wsuffix}")
                        continue
                    bead = gt4_vehicle.read_wheel_bead_offset(vfs.read_node(whit[2]))
                    _require(expected_bead is None or bead == expected_bead,
                             f"{label}: {wsuffix} beadOffset mismatch: {bead}")
                    _require(all(math.isfinite(v) and 0.0 <= v <= 500.0 for v in bead),
                             f"{label}: {wsuffix} beadOffset out of range: {bead}")
            body_donor = car.get("body_donor") or car.get("donor_profile")
            if body_donor or any((car.get(k) or {}).get(name)
                                 for k in ("body", "race_body")
                                 for name in ("caster_digest", "reverse_emitter", "signal_emitters",
                                              "donor_profile", "texture_variants", "mdl4_lights")):
                from modkit.targets.gt7.mdl4_compiler import verify_aux_passes
                tier_donors = {((car.get(k) or {}).get("donor_profile") or {}).get("name")
                               for k in ("body", "race_body")} - {None}
                if tier_donors:
                    _require(len(tier_donors) == 1 and (not body_donor or body_donor in tier_donors),
                             f"{label}: inconsistent body template profiles")
                    body_donor = next(iter(tier_donors))
                strict_bbox = body_donor != "legacy_787b"
                for suffix, stats_key in (("hq/body", "body"), ("race/body", "race_body")):
                    body_hit = vfs.lookup(vfs_dir + "/" + suffix)
                    st = car.get(stats_key) or {}
                    if body_hit is None:
                        _require(not any(st.get(key) for key in ("caster_digest", "reverse_emitter",
                                                                 "signal_emitters", "texture_variants",
                                                                 "source_routes", "mdl4_lights")),
                                 f"{label}: missing {suffix}")
                        continue
                    raw_body = vfs.read_node(body_hit[2])
                    if st.get("texture_variants"):
                        from . import texture_variants
                        texture_variants.verify(gt7_mdl4.parse_mdl4(raw_body), st["texture_variants"])
                    if st.get('mdl4_lights', {}).get('projection_sha256'):
                        from modkit.targets.gt7 import light_projection
                        light_projection.verify(raw_body, st, hq=suffix == 'hq/body')
                    if (st.get('source_routes') or st.get('signal_emitters') or st.get('reverse_emitter') or st.get('brake')
                            or st.get('buckets', {}).get('reverse') or st.get('light_states', {}).get('non_legacy')):
                        from modkit.targets.gt7 import reverse_lights, source_lights
                        model = gt7_mdl4.parse_mdl4(raw_body, None)
                        if st.get('signal_emitters'):
                            _require(bool(st.get('mdl4_lights')), f"{label}/{suffix}: missing signal projection")
                        if st.get('reverse_emitter') or st.get('buckets', {}).get('reverse'):
                            _require(bool(st.get('reverse_emitter')), f"{label}/{suffix}: missing reverse driver")
                            reverse_lights.verify(model, st, projected=True, hq=suffix == 'hq/body')
                        if st.get("source_routes") and st.get("donor_profile"):
                            surface_audit.body(model, st, race=suffix == "race/body")
                        else:
                            source_lights.verify(model, st, donor_profile=st.get('donor_profile'))
                    verify_aux_passes(
                        raw_body, hq=suffix.startswith("hq"),
                        bbox_min=st.get("bbox_min") if strict_bbox else None,
                        bbox_max=st.get("bbox_max") if strict_bbox else None,
                        label=f"{label}/{suffix}",
                        enforce_bbox=strict_bbox,
                        proxy_box=st.get("proxy_box"),
                        caster_digest=st.get("caster_digest"),
                        cabin_floor=st.get("cabin_floor"),
                    )
            cabin_hit = vfs.lookup(vfs_dir + "/interior")
            if cabin_hit is None:
                continue
            cabin = gt7_mdl4.parse_mdl4(vfs.read_node(cabin_hit[2]), None)
            for suffix in ("hq/body", "race/body"):
                body_hit = vfs.lookup(vfs_dir + "/" + suffix)
                if body_hit is None:
                    continue
                body = gt7_mdl4.parse_mdl4(vfs.read_node(body_hit[2]), None)
                bad = pose_mismatch(body, cabin)
                _require(not bad, f"{label}: {suffix} bind pose disagrees with interior: {bad}")
    from modkit.targets.gt7.compile_gt7 import GPB_VFS_PATH
    gpb = vfs.read_node(vfs.lookup(GPB_VFS_PATH)[2])
    _, entries = writer.parse_gpb4_full(gpb)
    tables = {name.split("/")[-1][:-5]: data for name, data in entries if name.endswith(".dmsb")}
    editors = {name: writer.DmsbEditor(data, name + ".dmsb") for name, data in tables.items()}

    def editor(name: str):
        return editors[name]

    report = verify_car_links(editor, meta.get("cars") or {})
    nw = editors.get("NormalWHEEL")
    ts = editors.get("TIRE_SET")
    tm = editors.get("TIRE_MATERIAL")
    if nw is not None and ts is not None and tm is not None and nw.row_size >= 0x70:
        nw_by_label = _by_str(nw, 8)
        ts_by_id = _by_id(ts)
        tm_by_id = _by_id(tm)
        for label in (meta.get("cars") or {}):
            wrow = nw_by_label.get(label)
            if wrow is None:
                continue
            for off in (0x68, 0x6C):
                ts_row = ts_by_id.get(nw.u32(wrow, off))
                if ts_row is None:
                    continue
                for moff in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34):
                    tm_id = ts.u32(ts_row, moff)
                    if tm_id in (0, UNSET):
                        continue
                    tm_row = tm_by_id.get(tm_id)
                    if tm_row is not None and tm_row[0x5E] == 0:
                        mid = tm.u32(tm_row, 0x10)
                        for prefix in ("tire/hq/m", "tire/race/m"):
                            tpath = f"{prefix}{mid:04d}"
                            _require(vfs.lookup(tpath) is not None,
                                     f"{label}: TIRE_MATERIAL {tm_id} missing VFS asset {tpath}")
    report.update(inserted=len(slots), index=str(index_path))
    return report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
