# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Merge validated imported vehicles from a solo preview into an existing preview.

This is the public, generation-neutral merge used by GT4 target integration.
It clones only the named cars (and any new brand rows they own) into the base
GPB, rebuilds the plaintext PVFS preview, and runs the shared admission
readback. No workspace paths, encrypted containers or live installs are used.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import struct

from modkit.config import get_config
from modkit.formats.gt7 import dmsb_writer as db
from modkit.formats.gt7 import vfs as pvfs
from modkit.formats.gt7 import vfs_writer
from modkit.paths import open_plaintext_vfs, sha256_file
from modkit.targets.gt7 import admission, compile_gt7 as gt, engine_audio

SINGLE_ID_TABLES = [
    ("ENGINE.dmsb", 0x00, 16),
    ("CHASSIS.dmsb", 0x00, 16),
    ("GEAR.dmsb", 0x00, 16),
    ("SUSPENSION.dmsb", 0x00, 16),
    ("LSD.dmsb", 0x00, 16),
    ("BRAKE.dmsb", 0x00, 16),
    ("DRIVETRAIN.dmsb", 0x00, 16),
    ("MUFFLER.dmsb", 0x00, 16),
    ("TURBINEKIT.dmsb", 0x00, 16),
    ("ACTIVEWING.dmsb", 0x00, 16),
    ("STEER.dmsb", 0x00, 16),
    ("SIDE_BRAKE.dmsb", 0x00, 8),
    ("MOTOR.dmsb", 0x00, 16),
    ("CarFlags.dmsb", 0x00, 8),
    ("MODEL_INFO.dmsb", 0x00, 8),
    ("BoP.dmsb", 0x00, 8),
    ("BrandCentralOwnerCarDescriptionMessages.dmsb", 0x00, 8),
    ("UsedCarOwnerCarDescriptionMessages.dmsb", 0x00, 8),
    ("CAR_NAME_ALPHABET.dmsb", 0x00, 8),
    ("CAR_NAME_JAPAN.dmsb", 0x00, 8),
    ("NormalWHEEL.dmsb", 0x00, 8),
]

TABLE_STRING_OFFSETS = {
    "ENGINE.dmsb": (8, 16, 32, 40, 48, 56, 64, 72, 80, 104, 120, 592, 608, 640),
    "CHASSIS.dmsb": (8, 16),
    "GEAR.dmsb": (8, 16),
    "SUSPENSION.dmsb": (8, 16, 32, 40),
    "LSD.dmsb": (8, 16),
    "BRAKE.dmsb": (8, 16, 32, 40),
    "DRIVETRAIN.dmsb": (8, 16, 40),
    "MUFFLER.dmsb": (8, 16),
    "TURBINEKIT.dmsb": (8, 16),
    "ACTIVEWING.dmsb": (8, 16),
    "STEER.dmsb": (8, 16),
    "SIDE_BRAKE.dmsb": (8, 16),
    "MOTOR.dmsb": (8, 16),
    "CarFlags.dmsb": (8, 32),
    "MODEL_INFO.dmsb": (8, 64, 88, 480),
    "BoP.dmsb": (8,),
    "BrandCentralOwnerCarDescriptionMessages.dmsb": (8, 56, 64),
    "UsedCarOwnerCarDescriptionMessages.dmsb": (8, 56, 64),
    "CAR_NAME_ALPHABET.dmsb": (8, 16, 24, 32),
    "CAR_NAME_JAPAN.dmsb": (8, 16, 24, 32),
    "NormalWHEEL.dmsb": (8, 88, 432, 440),
    "TIRE_SET.dmsb": (8,),
    "TIRE_MATERIAL.dmsb": (),
    "CarCodeList.dmsb": (8,),
    "CarType.dmsb": (8,),
    "VARIATION_CARLIST.dmsb": (8, 16),
    "VARIATION.dmsb": (8,),
    "EngineList.dmsb": (8,),
    "EnginePartsList.dmsb": (8,),
    "PartsList.dmsb": (8,),
    "PartsCategoryList.dmsb": (8,),
    "MODEL_AERO.dmsb": (8, 16, 32),
    "MODEL_ROLL_CAGE.dmsb": (8, 16, 32, 40),
    "PerformanceInfo.dmsb": (8, 24),
    "CARCUSTOM_INFO.dmsb": (8,),
    "TUNER.dmsb": (8, 24),
    "AsiaBrand.dmsb": (8, 16, 24, 72),
    "EuropeBrand.dmsb": (8, 16, 24, 72),
    "AmericaBrand.dmsb": (8, 16, 24, 72),
}


def _row_has_car(ed, row, label, car_id, mc_str):
    for off in (8, 16, 24):
        if off + 8 <= ed.row_size:
            try:
                s = ed.get_str(row, off)
                if label in s or s == mc_str:
                    return True
            except Exception:
                pass
    if ed.name == "MODEL_INFO.dmsb" and ed.row_size >= 20 and ed.u32(row, 16) == car_id:
        return True
    return False


def _replace_u32_if_mapped(ed, row, offset, remap):
    if offset + 4 <= len(row):
        old = ed.u32(row, offset)
        if old in remap:
            ed.set_u32(row, offset, remap[old])


def _remap_all_u32_slots(row, start, end, remap):
    for off in range(start, end, 4):
        val = struct.unpack_from("<I", row, off)[0]
        if val in remap:
            struct.pack_into("<I", row, off, remap[val])


def _clone_row(src_ed, dst_ed, row):
    out = bytearray(row)
    str_offs = TABLE_STRING_OFFSETS.get(src_ed.name) or tuple(src_ed.true_string_offsets())
    for off in str_offs:
        if off + 8 <= len(out):
            dst_ed.set_str(out, off, src_ed.get_str(row, off))
    return out


def merge_one_car_into_editors(dst_editors, src_map, label, car_id, mc_str,
                                expected_sus_cats, modified_tables):
    """Clone one car's rows from a solo preview and remap all part links."""
    part_remap = {}

    def add_row(tbl_name, src_ed, dst_ed, src_row):
        old_id = src_ed.u32(src_row, 0)
        new_row = _clone_row(src_ed, dst_ed, src_row)
        existing_ids = {dst_ed.u32(r, 0) for r in dst_ed.rows}
        new_id = dst_ed.max_u32(0) + 1 if old_id in existing_ids else old_id
        dst_ed.set_u32(new_row, 0, new_id)
        dst_ed.rows.append(new_row)
        modified_tables.add(tbl_name)
        part_remap.setdefault(tbl_name, {})[old_id] = new_id
        return old_id, new_id

    for tbl_name, _id_off, _str_off in SINGLE_ID_TABLES:
        src_ed = db.DmsbEditor(src_map[tbl_name], tbl_name)
        dst_ed = dst_editors[tbl_name]
        for r in src_ed.rows:
            if _row_has_car(src_ed, r, label, car_id, mc_str):
                old_id, new_id = add_row(tbl_name, src_ed, dst_ed, r)
                if old_id != new_id and tbl_name in (
                    "BrandCentralOwnerCarDescriptionMessages.dmsb",
                    "UsedCarOwnerCarDescriptionMessages.dmsb",
                ):
                    row_obj = dst_ed.rows[-1]
                    old_suf, new_suf = f"_{old_id}", f"_{new_id}"
                    for soff in dst_ed.true_string_offsets():
                        if soff + 8 <= len(row_obj):
                            val = dst_ed.get_str(row_obj, soff)
                            if val.endswith(old_suf):
                                dst_ed.set_str(row_obj, soff, val[:-len(old_suf)] + new_suf)

    mi_dst = dst_editors["MODEL_INFO.dmsb"]
    (mi_row,) = [r for r in mi_dst.rows if mi_dst.u32(r, 16) == car_id]
    cc_src = db.DmsbEditor(src_map["CARCUSTOM_INFO.dmsb"], "CARCUSTOM_INFO.dmsb")
    cc_dst = dst_editors["CARCUSTOM_INFO.dmsb"]
    cc_dst_ids = {cc_dst.u32(r, 0) for r in cc_dst.rows}
    cc_src_by_id = {cc_src.u32(r, 0): r for r in cc_src.rows}
    cc_offs = (*range(160, 368, 4), *range(432, 472, 4))
    ref_cc_ids = {struct.unpack_from("<I", mi_row, off)[0] for off in cc_offs}
    ref_cc_ids.discard(0)
    for rid in sorted(ref_cc_ids):
        if rid in cc_dst_ids:
            continue
        if rid not in cc_src_by_id:
            raise ValueError(f"{label}: MODEL_INFO references CARCUSTOM_INFO {rid}, missing in source GPB4")
        old_id, new_id = add_row("CARCUSTOM_INFO.dmsb", cc_src, cc_dst, cc_src_by_id[rid])
        cc_dst_ids.add(new_id)
        if old_id != new_id:
            for off in cc_offs:
                if struct.unpack_from("<I", mi_row, off)[0] == old_id:
                    struct.pack_into("<I", mi_row, off, new_id)
    if not ref_cc_ids <= {cc_dst.u32(r, 0) for r in cc_dst.rows}:
        raise ValueError(f"{label}: missing CARCUSTOM_INFO rows after merge")

    car_code_new_row = None
    for tbl_name in ("CarCodeList.dmsb", "CarType.dmsb"):
        src_ed = db.DmsbEditor(src_map[tbl_name], tbl_name)
        dst_ed = dst_editors[tbl_name]
        for r in src_ed.rows:
            if _row_has_car(src_ed, r, label, car_id, mc_str):
                nr = _clone_row(src_ed, dst_ed, r)
                dst_ed.rows.append(nr)
                modified_tables.add(tbl_name)
                if tbl_name == "CarCodeList.dmsb":
                    car_code_new_row = nr

    src_vc = db.DmsbEditor(src_map["VARIATION_CARLIST.dmsb"], "VARIATION_CARLIST.dmsb")
    dst_vc = dst_editors["VARIATION_CARLIST.dmsb"]
    src_var = db.DmsbEditor(src_map["VARIATION.dmsb"], "VARIATION.dmsb")
    dst_var = dst_editors["VARIATION.dmsb"]
    src_var_by_id = {src_var.u32(r, 0): r for r in src_var.rows}
    for r in src_vc.rows:
        if _row_has_car(src_vc, r, label, car_id, mc_str):
            nr = _clone_row(src_vc, dst_vc, r)
            for vi in range(128):
                voff = 28 + 4 * vi
                if voff + 4 > len(nr):
                    break
                vid = struct.unpack_from("<I", nr, voff)[0]
                if vid == 0xFFFFFFFF:
                    continue
                existing = next((x for x in dst_var.rows if dst_var.u32(x, 0) == vid), None)
                if existing is None:
                    old_id, new_id = add_row("VARIATION.dmsb", src_var, dst_var, src_var_by_id[vid])
                    if old_id != new_id:
                        struct.pack_into("<I", nr, voff, new_id)
                else:
                    src_row = src_var_by_id[vid]
                    same = (src_var.get_str(src_row, 8) == dst_var.get_str(existing, 8)
                            and bytes(src_row[16:]) == bytes(existing[16:]))
                    if not same:
                        old_id, new_id = add_row("VARIATION.dmsb", src_var, dst_var, src_row)
                        struct.pack_into("<I", nr, voff, new_id)
            dst_vc.rows.append(nr)
            modified_tables.add("VARIATION_CARLIST.dmsb")

    el_src, el_dst = db.DmsbEditor(src_map["EngineList.dmsb"], "EngineList.dmsb"), dst_editors["EngineList.dmsb"]
    for r in el_src.rows:
        if _row_has_car(el_src, r, label, car_id, mc_str):
            nr = bytearray(r)
            _replace_u32_if_mapped(el_dst, nr, 0x10, part_remap.get("ENGINE.dmsb", {}))
            _replace_u32_if_mapped(el_dst, nr, 0x14, part_remap.get("MOTOR.dmsb", {}))
            _replace_u32_if_mapped(el_dst, nr, 0x28, part_remap.get("TURBINEKIT.dmsb", {}))
            _replace_u32_if_mapped(el_dst, nr, 0x2C, part_remap.get("MUFFLER.dmsb", {}))
            add_row("EngineList.dmsb", el_src, el_dst, bytes(nr))

    epl_src, epl_dst = (db.DmsbEditor(src_map["EnginePartsList.dmsb"], "EnginePartsList.dmsb"),
                        dst_editors["EnginePartsList.dmsb"])
    for r in epl_src.rows:
        if _row_has_car(epl_src, r, label, car_id, mc_str):
            nr = bytearray(r)
            _replace_u32_if_mapped(epl_dst, nr, 0x10, part_remap.get("EngineList.dmsb", {}))
            _replace_u32_if_mapped(epl_dst, nr, 0x14, part_remap.get("ENGINE.dmsb", {}))
            _replace_u32_if_mapped(epl_dst, nr, 0x18, part_remap.get("MOTOR.dmsb", {}))
            _remap_all_u32_slots(nr, 0x64, 0x74, part_remap.get("TURBINEKIT.dmsb", {}))
            _remap_all_u32_slots(nr, 0x7C, 0x90, part_remap.get("MUFFLER.dmsb", {}))
            add_row("EnginePartsList.dmsb", epl_src, epl_dst, bytes(nr))

    pl_fk_map = {
        0x10: "BRAKE.dmsb", 0x20: "STEER.dmsb", 0x24: "CHASSIS.dmsb",
        0x28: "DRIVETRAIN.dmsb", 0x2C: "GEAR.dmsb", 0x30: "SUSPENSION.dmsb",
        0x34: "LSD.dmsb", 0x68: "ACTIVEWING.dmsb",
    }
    pl_src, pl_dst = db.DmsbEditor(src_map["PartsList.dmsb"], "PartsList.dmsb"), dst_editors["PartsList.dmsb"]
    for r in pl_src.rows:
        if _row_has_car(pl_src, r, label, car_id, mc_str):
            nr = bytearray(r)
            for off, tname in pl_fk_map.items():
                _replace_u32_if_mapped(pl_dst, nr, off, part_remap.get(tname, {}))
            tire_src = db.DmsbEditor(src_map["TIRE.dmsb"], "TIRE.dmsb")
            tire_dst = dst_editors["TIRE.dmsb"]
            tire_src_by_id = {tire_src.u32(x, 0): x for x in tire_src.rows}
            tire_dst_ids = {tire_dst.u32(x, 0) for x in tire_dst.rows}
            idx_src = (db.DmsbEditor(src_map["MEASURED_TIRE_INDEX.dmsb"], "MEASURED_TIRE_INDEX.dmsb")
                       if "MEASURED_TIRE_INDEX.dmsb" in src_map else None)
            idx_dst = dst_editors.get("MEASURED_TIRE_INDEX.dmsb")
            for off in (56, 64):
                tire_id = struct.unpack_from("<I", nr, off)[0]
                if tire_id == 0xFFFFFFFF:
                    continue
                if tire_id not in tire_dst_ids:
                    if tire_id not in tire_src_by_id:
                        raise ValueError(f"{label}: PartsList tire {tire_id} missing from source TIRE")
                    old_id, new_id = add_row("TIRE.dmsb", tire_src, tire_dst, tire_src_by_id[tire_id])
                    tire_dst_ids.add(new_id)
                    if idx_src is not None and idx_dst is not None:
                        idx_ids = {idx_dst.u32(x, 0) for x in idx_dst.rows}
                        next_idx = max(idx_ids, default=0) + 1
                        for idx_row in idx_src.rows:
                            if idx_src.u32(idx_row, 4) != old_id:
                                continue
                            copied = bytearray(idx_row)
                            struct.pack_into("<I", copied, 4, new_id)
                            if idx_dst.u32(copied, 0) in idx_ids:
                                struct.pack_into("<I", copied, 0, next_idx)
                                next_idx += 1
                            idx_dst.rows.append(copied)
                            idx_ids.add(idx_dst.u32(copied, 0))
                        modified_tables.add("MEASURED_TIRE_INDEX.dmsb")
                    if old_id != new_id:
                        struct.pack_into("<I", nr, off, new_id)
            add_row("PartsList.dmsb", pl_src, pl_dst, bytes(nr))

    pcl_src, pcl_dst = (db.DmsbEditor(src_map["PartsCategoryList.dmsb"], "PartsCategoryList.dmsb"),
                        dst_editors["PartsCategoryList.dmsb"])
    for r in pcl_src.rows:
        if _row_has_car(pcl_src, r, label, car_id, mc_str):
            nr = bytearray(r)
            _remap_all_u32_slots(nr, 0x10, 0x1C, part_remap.get("BRAKE.dmsb", {}))
            _replace_u32_if_mapped(pcl_dst, nr, 0x34, part_remap.get("SIDE_BRAKE.dmsb", {}))
            _replace_u32_if_mapped(pcl_dst, nr, 0x40, part_remap.get("STEER.dmsb", {}))
            _replace_u32_if_mapped(pcl_dst, nr, 0x48, part_remap.get("CHASSIS.dmsb", {}))
            _replace_u32_if_mapped(pcl_dst, nr, 0x4C, part_remap.get("EnginePartsList.dmsb", {}))
            _remap_all_u32_slots(nr, 0x54, 0x60, part_remap.get("DRIVETRAIN.dmsb", {}))
            _remap_all_u32_slots(nr, 0x60, 0x70, part_remap.get("GEAR.dmsb", {}))
            _remap_all_u32_slots(nr, 0x70, 0x88, part_remap.get("SUSPENSION.dmsb", {}))
            _remap_all_u32_slots(nr, 0x88, 0x9C, part_remap.get("LSD.dmsb", {}))
            _replace_u32_if_mapped(pcl_dst, nr, 0xF0, part_remap.get("ACTIVEWING.dmsb", {}))
            add_row("PartsCategoryList.dmsb", pcl_src, pcl_dst, bytes(nr))

    for tbl_name in ("MODEL_AERO.dmsb", "MODEL_ROLL_CAGE.dmsb", "PerformanceInfo.dmsb"):
        src_ed, dst_ed = db.DmsbEditor(src_map[tbl_name], tbl_name), dst_editors[tbl_name]
        for r in src_ed.rows:
            if _row_has_car(src_ed, r, label, car_id, mc_str):
                add_row(tbl_name, src_ed, dst_ed, r)

    if car_code_new_row is None:
        raise ValueError(f"{label}: missing CarCodeList row")
    cc_dst = dst_editors["CarCodeList.dmsb"]
    for off, tname in ((0x10, "PartsList.dmsb"), (0x14, "PartsCategoryList.dmsb"),
                       (0x18, "CarFlags.dmsb"), (0x34, "BoP.dmsb")):
        _replace_u32_if_mapped(cc_dst, car_code_new_row, off, part_remap.get(tname, {}))
        fk = struct.unpack_from("<I", car_code_new_row, off)[0]
        ted = dst_editors[tname]
        match = [r for r in ted.rows if ted.u32(r, 0) == fk]
        if not match or not any(label in ted.get_str(match[0], so)
                                for so in ted.true_string_offsets() if so + 8 <= ted.row_size):
            raise ValueError(f"{label}: CarCodeList[0x{off:02X}]={fk} ownership check failed in {tname}")

    pl_row = next(r for r in pl_dst.rows
                  if pl_dst.u32(r, 0) == struct.unpack_from("<I", car_code_new_row, 0x10)[0])
    wh_id = struct.unpack_from("<I", pl_row, 72)[0]
    wh_ed = dst_editors["NormalWHEEL.dmsb"]
    wh_row = next(r for r in wh_ed.rows if wh_ed.u32(r, 0) == wh_id)
    if wh_ed.get_str(wh_row, 8) != label or wh_ed.get_str(wh_row, 88) != label:
        raise ValueError(f"{label}: NormalWHEEL string mismatch")
    part_remap["_final_fks"] = {"steering_id": struct.unpack_from("<I", pl_row, 0x20)[0]}

    for tname in (
        "ENGINE.dmsb", "CHASSIS.dmsb", "GEAR.dmsb", "SUSPENSION.dmsb", "LSD.dmsb",
        "BRAKE.dmsb", "DRIVETRAIN.dmsb", "MUFFLER.dmsb", "TURBINEKIT.dmsb",
        "ACTIVEWING.dmsb", "STEER.dmsb", "MOTOR.dmsb", "NormalWHEEL.dmsb",
    ):
        src_ed = db.DmsbEditor(src_map[tname], tname)
        dst_ed = dst_editors[tname]
        lbl_off = 8 if tname == "NormalWHEEL.dmsb" else 16
        srows = [r for r in src_ed.rows if src_ed.get_str(r, lbl_off) == label]
        drows = [r for r in dst_ed.rows if dst_ed.get_str(r, lbl_off) == label]
        if len(srows) != 1 or len(drows) != 1:
            continue
        sr, dr = srows[0], drows[0]
        str_set = set(TABLE_STRING_OFFSETS[tname])
        diffs = [
            (hex(off), struct.unpack_from("<I", sr, off)[0], struct.unpack_from("<I", dr, off)[0])
            for off in range(24, len(sr) - 3, 4)
            if off not in str_set and (off - 4) not in str_set
            and struct.unpack_from("<I", sr, off)[0] != struct.unpack_from("<I", dr, off)[0]
        ]
        if diffs:
            raise ValueError(f"{label}: unexpected numeric diff(s) in {tname}: {diffs}")

    sus_id = struct.unpack_from("<I", pl_row, 48)[0]
    sus_ed = dst_editors["SUSPENSION.dmsb"]
    sus_row = next(r for r in sus_ed.rows if sus_ed.u32(r, 0) == sus_id)
    sus_cat = struct.unpack_from("<I", sus_row, 24)[0]
    if sus_cat not in expected_sus_cats:
        raise ValueError(f"{label}: unexpected SUSPENSION[{sus_id}] +0x18={sus_cat}, expected {expected_sus_cats}")
    return part_remap


def merge_localization(out_loc, src_loc, label, part_remap):
    suffix_map = {}
    for tname in ("BrandCentralOwnerCarDescriptionMessages.dmsb", "UsedCarOwnerCarDescriptionMessages.dmsb"):
        for old_id, new_id in part_remap.get(tname, {}).items():
            if old_id != new_id:
                suffix_map[f"_{old_id}"] = f"_{new_id}"
    for lang, tables in src_loc.get("languages", {}).items():
        dst_lang = out_loc.setdefault("languages", {}).setdefault(lang, {})
        for tbl, ops in tables.items():
            dst_ops = dst_lang.setdefault(tbl, [])
            existing_keys = {(o["category"], o["key"]) for o in dst_ops}
            for o in ops:
                if label not in o.get("key", ""):
                    continue
                new_op = dict(o)
                key = new_op["key"]
                for old_suf, new_suf in suffix_map.items():
                    if key.endswith(old_suf):
                        key = key[:-len(old_suf)] + new_suf
                        break
                new_op["key"] = key
                if (new_op["category"], new_op["key"]) not in existing_keys:
                    dst_ops.append(new_op)
                    existing_keys.add((new_op["category"], new_op["key"]))


def merge_shop(out_shop, src_shop, label):
    src_cars = (src_shop.get("used_car_dealer") or {}).get("online_car_shop", {}).get("cars", [])
    dst_cars = out_shop.setdefault("used_car_dealer", {}).setdefault(
        "online_car_shop", {}).setdefault("cars", [])
    used_ids = {int(c["id"]) for c in dst_cars if "id" in c}
    for item in src_cars:
        if label in json.dumps(item) and label not in json.dumps(dst_cars):
            new_item = copy.deepcopy(item)
            if int(new_item.get("id", -1)) in used_ids:
                new_item["id"] = max(used_ids, default=2000) + 1
            used_ids.add(int(new_item["id"]))
            dst_cars.insert(0, new_item)
    all_ids = [int(c["id"]) for c in dst_cars if "id" in c]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate car id in merged shop catalog")


def _brand_infos(manifest):
    infos = manifest.get("imported_manufacturers")
    if infos:
        return copy.deepcopy(infos)
    one = manifest.get("lotus_manufacturer")
    return [copy.deepcopy(one)] if one else []


def merge_brand_rows(dst_editors, src_map, solo_man, modified):
    """Copy new brand rows and return (merged_infos, tuner_id_map, new_logo_paths)."""
    merged_infos, tuner_map, logo_paths = [], {}, []
    dst_tuner = dst_editors.get("TUNER.dmsb")
    if dst_tuner is None:
        raise ValueError("Base preview has no TUNER table")
    for info in _brand_infos(solo_man):
        slug = str(info.get("slug") or info.get("code") or "")
        if not slug:
            continue
        if info.get("reused"):
            row = next((r for r in dst_tuner.rows if dst_tuner.get_str(r, 8) in (slug, info.get("code"))), None)
            if row is None:
                raise ValueError(f"Reused brand {slug!r} is missing from the base preview")
            tuner_id = dst_tuner.u32(row, 0)
            merged = copy.deepcopy(info)
            merged.update(slug=dst_tuner.get_str(row, 8), tuner_id=tuner_id,
                          nation=dst_tuner.u32(row, 0x10), logo_paths=[])
            if info.get("tuner_id") is not None:
                tuner_map[int(info["tuner_id"])] = tuner_id
            merged_infos.append(merged)
            continue
        new_ids = {}
        for tname in ("TUNER.dmsb", "AsiaBrand.dmsb", "EuropeBrand.dmsb", "AmericaBrand.dmsb"):
            if tname not in src_map or tname not in dst_editors:
                continue
            src_ed = db.DmsbEditor(src_map[tname], tname)
            dst_ed = dst_editors[tname]
            src_row = next((r for r in src_ed.rows if src_ed.get_str(r, 8) == slug), None)
            if src_row is None:
                continue
            if any(dst_ed.get_str(r, 8) == slug for r in dst_ed.rows):
                raise ValueError(f"Brand slug already exists in base {tname}: {slug}")
            old_id = src_ed.u32(src_row, 0)
            row = _clone_row(src_ed, dst_ed, src_row)
            used = {dst_ed.u32(r, 0) for r in dst_ed.rows}
            new_id = old_id if old_id not in used else dst_ed.max_u32(0) + 1
            while new_id in used:
                new_id += 1
            dst_ed.set_u32(row, 0, new_id)
            dst_ed.rows.append(row)
            modified.add(tname)
            new_ids[tname] = new_id
        if "TUNER.dmsb" not in new_ids:
            raise ValueError(f"New brand {slug!r} has no TUNER row in solo preview")
        merged = copy.deepcopy(info)
        merged["tuner_id"] = new_ids["TUNER.dmsb"]
        if "AsiaBrand.dmsb" in new_ids:
            merged["asiabrand_id"] = new_ids["AsiaBrand.dmsb"]
        if "EuropeBrand.dmsb" in new_ids:
            merged["europe_brand_id"] = new_ids["EuropeBrand.dmsb"]
        if "AmericaBrand.dmsb" in new_ids:
            merged["americabrand_id"] = new_ids["AmericaBrand.dmsb"]
        if info.get("tuner_id") is not None:
            tuner_map[int(info["tuner_id"])] = merged["tuner_id"]
        logo_paths.extend(info.get("logo_paths") or [])
        merged_infos.append(merged)
    return merged_infos, tuner_map, logo_paths


def repair_side_brake_links(dst_editors, base_man, modified):
    """Ensure every manifest car's side-brake slot names its own row."""
    pcl = dst_editors.get("PartsCategoryList.dmsb")
    side = dst_editors.get("SIDE_BRAKE.dmsb")
    repairs = []
    if pcl is None or side is None:
        return repairs
    payloads = Counter(bytes(r[24:]) for r in side.rows)
    if not payloads:
        raise ValueError("Base SIDE_BRAKE table has no payload template")
    payload = payloads.most_common(1)[0][0]
    for label, car in (base_man.get("cars") or {}).items():
        car_id, mc = int(car["car_id"]), str(car["model_code"])
        rows = [r for r in pcl.rows if _row_has_car(pcl, r, label, car_id, mc)]
        if not rows:
            continue
        for prow in rows:
            slot_id = pcl.u32(prow, 0x34)
            if slot_id == 0xFFFFFFFF:
                continue
            current = next((r for r in side.rows if side.u32(r, 0) == slot_id), None)
            if current is not None and side.get_str(current, 16) == label:
                continue
            match = next((r for r in side.rows if side.get_str(r, 16) == label), None)
            if match is not None:
                new_id = side.u32(match, 0)
            else:
                used = {side.u32(r, 0) for r in side.rows}
                new_id = side.max_u32(0) + 1
                while new_id in used:
                    new_id += 1
                row = bytearray(side.row_size)
                side.set_u32(row, 0, new_id)
                side.set_str(row, 8, f"sb_{label}_b")
                side.set_str(row, 16, label)
                row[24:] = payload
                side.rows.append(row)
                modified.add("SIDE_BRAKE.dmsb")
            pcl.set_u32(prow, 0x34, new_id)
            modified.add("PartsCategoryList.dmsb")
            repairs.append({"label": label, "old": slot_id, "new": new_id})
    return repairs


def merge_tire_rows(dst_editors, src_map, labels, modified):
    """Clone referenced custom TIRE_SET/TIRE_MATERIAL rows and return tire VFS paths."""
    if ("TIRE_SET.dmsb" not in src_map or "TIRE_MATERIAL.dmsb" not in src_map
            or "TIRE_SET.dmsb" not in dst_editors or "TIRE_MATERIAL.dmsb" not in dst_editors):
        return []
    nw = dst_editors["NormalWHEEL.dmsb"]
    ts_src = db.DmsbEditor(src_map["TIRE_SET.dmsb"], "TIRE_SET.dmsb")
    ts_dst = dst_editors["TIRE_SET.dmsb"]
    tm_src = db.DmsbEditor(src_map["TIRE_MATERIAL.dmsb"], "TIRE_MATERIAL.dmsb")
    tm_dst = dst_editors["TIRE_MATERIAL.dmsb"]
    ts_src_by_id = {ts_src.u32(r, 0): r for r in ts_src.rows}
    ts_dst_ids = {ts_dst.u32(r, 0) for r in ts_dst.rows}
    tm_src_by_id = {tm_src.u32(r, 0): r for r in tm_src.rows}
    tm_dst_ids = {tm_dst.u32(r, 0) for r in tm_dst.rows}
    nw_by_label = {nw.get_str(r, 8): r for r in nw.rows}
    extra_paths = set()
    for label in labels:
        wrow = nw_by_label.get(label)
        if wrow is None:
            continue
        for off in (0x68, 0x6C):
            ts_id = nw.u32(wrow, off)
            if ts_id in ts_dst_ids:
                continue
            if ts_id not in ts_src_by_id:
                raise ValueError(f"{label}: NormalWHEEL tire_shape {ts_id} missing from TIRE_SET")
            src_ts = ts_src_by_id[ts_id]
            new_ts = _clone_row(ts_src, ts_dst, src_ts)
            ts_dst.rows.append(new_ts)
            ts_dst_ids.add(ts_id)
            modified.add("TIRE_SET.dmsb")
            for moff in (0x20, 0x24, 0x28, 0x2C, 0x30, 0x34):
                tm_id = ts_src.u32(src_ts, moff)
                if tm_id in (0, 0xFFFFFFFF):
                    continue
                if tm_id not in tm_dst_ids:
                    if tm_id not in tm_src_by_id:
                        raise ValueError(f"{label}: TIRE_SET {ts_id} -> TIRE_MATERIAL {tm_id} missing")
                    src_tm = tm_src_by_id[tm_id]
                    new_tm = bytearray(src_tm)
                    tm_dst.rows.append(new_tm)
                    tm_dst_ids.add(tm_id)
                    modified.add("TIRE_MATERIAL.dmsb")
                    mid = tm_src.u32(src_tm, 0x10)
                    extra_paths.add(f"tire/hq/m{mid:04d}")
                    extra_paths.add(f"tire/race/m{mid:04d}")
    if "TIRE_SET.dmsb" in modified:
        ts_dst.rows.sort(key=lambda r: ts_dst.u32(r, 0))
    if "TIRE_MATERIAL.dmsb" in modified:
        tm_dst.rows.sort(key=lambda r: tm_dst.u32(r, 0))
    return sorted(extra_paths)


def merge_previews(base_dir, solo_dir, labels, out_dir, *, cfg=None, verify=True,
                   expected_sus_cats=(9000, 9004)):
    """Merge named cars from ``solo_dir`` into ``base_dir`` and write ``out_dir``."""
    cfg = cfg or get_config()
    base_dir, solo_dir, out_dir = Path(base_dir), Path(solo_dir), Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    labels = list(dict.fromkeys(labels))
    if not labels:
        raise ValueError("At least one vehicle label is required")
    base_man = json.loads((base_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
    solo_man = json.loads((solo_dir / "deploy_manifest.json").read_text(encoding="utf-8"))
    for label in labels:
        if label not in solo_man.get("cars", {}):
            raise ValueError(f"{label}: not present in solo preview")
        if label in base_man.get("cars", {}):
            raise ValueError(f"{label}: already present in base preview")
    base_vfs = pvfs.GT7Vfs.open(base_dir / "preview/gt.pvfs")
    solo_vfs = pvfs.GT7Vfs.open(solo_dir / "preview/gt.pvfs")
    base_plain = open_plaintext_vfs(cfg)

    base_gpb = base_vfs.read_node(base_vfs.lookup(gt.GPB_VFS_PATH)[2])
    _, base_list = db.parse_gpb4_full(base_gpb)
    dst_editors = {name.split("/")[-1]: db.DmsbEditor(data, name.split("/")[-1])
                   for name, data in base_list}
    solo_gpb = solo_vfs.read_node(solo_vfs.lookup(gt.GPB_VFS_PATH)[2])
    _, solo_list = db.parse_gpb4_full(solo_gpb)
    src_map = {name.split("/")[-1]: data for name, data in solo_list}
    modified = set()

    repairs = repair_side_brake_links(dst_editors, base_man, modified)
    brand_infos, tuner_map, logo_paths = merge_brand_rows(dst_editors, src_map, solo_man, modified)

    merged_loc = json.loads((base_dir / "localization_patch.json").read_text(encoding="utf-8"))
    solo_loc = json.loads((solo_dir / "localization_patch.json").read_text(encoding="utf-8"))
    merged_shop = json.loads((base_dir / "shop_catalog_1710.json").read_text(encoding="utf-8"))
    solo_shop = json.loads((solo_dir / "shop_catalog_1710.json").read_text(encoding="utf-8"))
    merged_man = copy.deepcopy(base_man)
    merged_man.setdefault("imported_manufacturers", [])
    part_remaps = {}
    for label in labels:
        solo_car = solo_man["cars"][label]
        remap = merge_one_car_into_editors(
            dst_editors, src_map, label, int(solo_car["car_id"]),
            str(solo_car["model_code"]), expected_sus_cats, modified)
        part_remaps[label] = remap
        # Point CarCodeList maker_id at the merged/new brand tuner row.
        cc = dst_editors["CarCodeList.dmsb"]
        cc_row = next(r for r in cc.rows if cc.get_str(r, 8) == label)
        old_maker = cc.u32(cc_row, 0x24)
        if old_maker in tuner_map:
            cc.set_u32(cc_row, 0x24, tuner_map[old_maker])
            modified.add("CarCodeList.dmsb")
        merge_localization(merged_loc, solo_loc, label, remap)
        merge_shop(merged_shop, solo_shop, label)
        merged_car = copy.deepcopy(solo_car)
        final_steer = remap.get("_final_fks", {}).get("steering_id")
        if final_steer is not None:
            merged_car.setdefault("controls", {})["steering_id"] = final_steer
        merged_car["gt4_brand"] = next(
            (b for b in brand_infos if b.get("tuner_id") == cc.u32(cc_row, 0x24)),
            merged_car.get("gt4_brand"))
        merged_man["cars"][label] = merged_car
        sw = copy.deepcopy(solo_man["source_swatches"][label])
        vmap = remap.get("VARIATION.dmsb", {})
        if sw.get("variation_id") in vmap:
            sw["variation_id"] = vmap[sw["variation_id"]]
        if "ids" in sw:
            sw["ids"] = [vmap.get(i, i) for i in sw["ids"]]
        merged_man.setdefault("source_swatches", {})[label] = sw
        perf = ((solo_man.get("performance_estimate") or {}).get("cars") or {}).get(label)
        if perf is not None:
            merged_man.setdefault("performance_estimate", {}).setdefault("cars", {})[label] = perf

    extra_tire_paths = set(merge_tire_rows(dst_editors, src_map, labels, modified))

    # Copy brand localization keys for new brands.
    for info in brand_infos:
        if info.get("reused"):
            continue
        for lang, tables in solo_loc.get("languages", {}).items():
            dst_lang = merged_loc.setdefault("languages", {}).setdefault(lang, {})
            for tbl, ops in tables.items():
                dst_ops = dst_lang.setdefault(tbl, [])
                existing = {(o["category"], o["key"]) for o in dst_ops}
                for op in ops:
                    key = op.get("key", "")
                    if info["slug"] not in key and info["slug"].upper() not in key:
                        continue
                    if (op["category"], key) not in existing:
                        dst_ops.append(copy.deepcopy(op))
                        existing.add((op["category"], key))

    new_brands = [b for b in brand_infos if not b.get("reused")]
    merged_man["imported_manufacturers"] = list(merged_man.get("imported_manufacturers") or []) + brand_infos
    if new_brands:
        merged_man["gt4_manufacturer"] = new_brands[0]

    for tname in sorted(modified):
        ed = dst_editors[tname]
        ids = [ed.u32(r, 0) for r in ed.rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate col0 ID in {tname} after merge")
    out_tables = [(fn, dst_editors[fn.split("/")[-1]].serialize()
                   if fn.split("/")[-1] in modified else raw) for fn, raw in base_list]
    merged_gpb = db.build_gpb4(out_tables, base_gpb[:16])

    payloads = {}
    for p in sorted(base_man["inserted_vfs_slots"]):
        hit = base_vfs.lookup(p)
        if not hit:
            raise FileNotFoundError(f"Missing base payload {p}")
        payloads[p] = base_vfs.read_node(hit[2])
    new_paths = []
    label_dirs = {solo_man["cars"][label]["vfs_dir"] + "/" for label in labels}
    bank_ids = set()
    for label in labels:
        bank = ((solo_man["cars"][label].get("engine_refs") or {}).get("sound_bank_id"))
        if bank is not None:
            bank_ids.add(int(bank))
    bank_paths = {p for bank in sorted(bank_ids) for p in engine_audio.bank_paths(bank)}
    logo_set = set(logo_paths)
    for p in sorted(solo_man["inserted_vfs_slots"]):
        if not (any(p.startswith(prefix) for prefix in label_dirs)
                or p in bank_paths or p in logo_set or p in extra_tire_paths):
            continue
        if p in payloads:
            raise ValueError(f"Payload path collision: {p}")
        hit = solo_vfs.lookup(p)
        if not hit:
            raise FileNotFoundError(f"Missing solo payload {p}")
        payloads[p] = solo_vfs.read_node(hit[2])
        new_paths.append(p)

    inserts_payloads = [(gt.GPB_VFS_PATH, merged_gpb)] + sorted(payloads.items())
    updates, inserts = {}, {}
    for p, data in inserts_payloads:
        if base_plain.lookup(p) is not None:
            updates[p] = data
        else:
            inserts[p] = data
    regular = {p: d for p, d in {**updates, **inserts}.items() if not p.startswith("carsound/gtes2/")}
    race = {p: d for p, d in {**updates, **inserts}.items() if p.startswith("carsound/gtes2/")}
    nodes, volume_payloads = {}, []
    volume_index = len(base_plain.volumes)
    if regular:
        image, vols = vfs_writer.build_delta_vol(regular, volume_index=volume_index)
        nodes.update(vols)
        volume_payloads.append(("gt98.raw", image))
        volume_index += 1
    if race:
        image, vols = vfs_writer.build_delta_vol(race, volume_index=volume_index)
        nodes.update(vols)
        volume_payloads.append(("gt97.raw", image))
    preview_dir = out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    extra_volumes = tuple(pvfs.VolumeEntry(preview_dir / name, len(image))
                          for name, image in volume_payloads)
    result = vfs_writer.patch_index(
        base_plain,
        updates={p.lower(): nodes[p.lower()] for p in updates},
        inserts={p.lower(): nodes[p.lower()] for p in inserts},
        extra_volumes=extra_volumes,
    )
    vol_paths = []
    for name, image in volume_payloads:
        target = preview_dir / name
        target.write_bytes(image)
        vol_paths.append(target)
    index_path = preview_dir / "gt.pvfs"
    index_path.write_bytes(result.to_bytes())
    check = pvfs.GT7Vfs.open(index_path)
    if check.node_count != base_plain.node_count + len(inserts):
        raise ValueError("Unexpected merged preview node count")
    slot_map = {p: vfs_writer.mph_slot_index(base_plain, p)[0] for p in inserts}
    if len(set(slot_map.values())) != len(slot_map):
        raise ValueError("Duplicate inserted slot after merge")

    loc_path = out_dir / "localization_patch.json"
    loc_path.write_text(json.dumps(merged_loc, indent=2, ensure_ascii=False), encoding="utf-8")
    shop_path = out_dir / "shop_catalog_1710.json"
    shop_path.write_text(json.dumps(merged_shop, indent=2, ensure_ascii=False), encoding="utf-8")
    merged_man["inserted_vfs_slots"] = {p: slot_map[p] for p in sorted(slot_map) if p != gt.GPB_VFS_PATH}
    merged_man["pvfs"] = {
        "format": "PVFS", "index": f"preview/{index_path.name}",
        "index_sha256": sha256_file(index_path),
        "volume_sha256": {vp.name: sha256_file(vp) for vp in vol_paths},
    }
    merged_man["localization_patch"] = {
        "file": "localization_patch.json", "format": "gtcm-localization-patch-v1",
        "sha256": sha256_file(loc_path)}
    merged_man["shop_catalog"] = {"file": "shop_catalog_1710.json", "sha256": sha256_file(shop_path)}
    if repairs:
        merged_man["side_brake_repairs"] = repairs
    (out_dir / "deploy_manifest.json").write_text(
        json.dumps(merged_man, indent=2, ensure_ascii=False), encoding="utf-8")
    report = admission.verify_preview(out_dir) if verify else None
    return merged_man, {"merged_labels": labels, "new_paths": new_paths,
                        "side_brake_repairs": repairs, "admission": report,
                        "imported_manufacturers": brand_infos}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="base preview directory")
    parser.add_argument("--solo", type=Path, required=True, help="solo preview containing imported cars")
    parser.add_argument("--labels", nargs="+", required=True, help="target car labels to merge")
    parser.add_argument("--out", type=Path, required=True, help="new merged preview directory")
    args = parser.parse_args(argv)
    manifest, report = merge_previews(args.base, args.solo, args.labels, args.out)
    print(f"Merged {len(report['merged_labels'])} cars -> {args.out}")
    if report["admission"]:
        print(f"ADMISSION OK: {report['admission']['cars']} cars, {report['admission']['inserted']} inserted paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
