#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""GT5 SpecDB parser (GTID, GTST, and GTDB v5 Huffman-compressed tables)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from modkit.frontends.gt5.vol_reader import Gt5ArchiveReader

SPECDB_REL_PREFIX = 'specdb/GT5_JP3010'

REQUIRED_TABLES = [
    'GENERIC_CAR',
    'MODEL_INFO',
    'MAKER',
    'TUNER',
    'ENGINE',
    'CHASSIS',
    'DRIVETRAIN',
    'GEAR',
    'SUSPENSION',
    'BRAKE',
    'LSD',
    'FRONTTIRE',
    'REARTIRE',
    'TIRECOMPOUND',
    'VARIATION',
    'PAINT_COLOR_INFO',
    'DEFAULT_PARAM',
    'DEFAULT_PARTS',
    'CAR_CUSTOM_INFO',
]

EXTRA_FILES = [
    'CAR_NAME_american.dbt',
    'CAR_NAME_big5.dbt',
    'CAR_NAME_japanese.dbt',
    'CAR_NAME_ALPHABET.dbt',
    'UnistrDB.sdb',
    'american_StrDB.sdb',
    'big5_StrDB.sdb',
    'japanese_StrDB.sdb',
]


def parse_gtid(path: Path) -> Dict[int, str]:
    """Parse a Big-Endian GTID (.idi) mapping of row_id -> ASCII label."""
    b = path.read_bytes()
    magic, count = struct.unpack_from('>4sI', b, 0)
    if magic != b'GTID':
        raise ValueError(f'{path.name}: expected GTID magic, got {magic!r}')
    str_base = 0x10 + count * 8
    out: Dict[int, str] = {}
    for i in range(count):
        soff, rid = struct.unpack_from('>II', b, 0x10 + i * 8)
        p = str_base + soff
        slen = struct.unpack_from('>H', b, p)[0]
        out[rid] = b[p + 2 : p + 2 + slen].rstrip(b'\x00').decode('ascii', 'replace')
    return out


def parse_gtst(path: Path) -> List[str]:
    """Parse a Big-Endian GTST (.sdb) UTF-8 string pool."""
    b = path.read_bytes()
    magic, count = struct.unpack_from('>4sI', b, 0)
    if magic != b'GTST':
        raise ValueError(f'{path.name}: expected GTST magic, got {magic!r}')
    offs = struct.unpack_from(f'>{count}I', b, 0x10)
    str_base = 0x10 + count * 4
    out: List[str] = []
    for o in offs:
        p = str_base + o
        slen = struct.unpack_from('>H', b, p)[0]
        out.append(b[p + 2 : p + 2 + slen].rstrip(b'\x00').decode('utf-8', 'replace'))
    return out


def decode_gtdb(path: Path) -> Tuple[List[Tuple[int, bytes]], int]:
    """Decode a GT5 GTDB v5 (0x00050008) Huffman-compressed .dbt table."""
    b = path.read_bytes()
    magic, ver, count, row_sz = struct.unpack_from('>4sIII', b, 0)
    if magic != b'GTDB':
        raise ValueError(f'{path.name}: expected GTDB magic, got {magic!r}')
    if ver not in (0x00050008, 0x00070008):
        raise ValueError(f'{path.name}: unexpected GTDB version 0x{ver:08X}')

    h1_off = 0x10 + count * 8
    h1_sz, h1_cnt = struct.unpack_from('>II', b, h1_off)
    h2_off = h1_off + h1_sz
    h2_sz, h2_cnt = struct.unpack_from('>II', b, h2_off)
    data = b[h2_off + h2_sz :]

    templates = [b[h2_off + 8 + i * row_sz : h2_off + 8 + (i + 1) * row_sz] for i in range(h2_cnt)]
    lut = [struct.unpack_from('>BB', b, h1_off + 8 + i * 2) for i in range(256)]

    long_codes: Dict[Tuple[int, int], int] = {}
    t1 = h1_off + 8 + 512
    max_blen = 8
    for i in range(h1_cnt):
        blen, sym, _, _, code = struct.unpack_from('>BBBBI', b, t1 + i * 8)
        if blen > 8:
            long_codes[(blen, code)] = sym
            if blen > max_blen:
                max_blen = blen

    mask_len = (row_sz + 7) // 8
    offs = [struct.unpack_from('>II', b, 0x10 + i * 8) for i in range(count)]
    rows: List[Tuple[int, bytes]] = []

    for i, (rid, roff) in enumerate(offs):
        out_len = data[roff]
        stream = data[roff + 1 :]
        dec = bytearray()
        bitpos = 0
        while len(dec) < out_len:
            bi = bitpos >> 3
            bs = bitpos & 7
            chunk = int.from_bytes(stream[bi : bi + 4], 'little') >> bs
            sym, blen = lut[chunk & 0xFF]
            if blen > 0:
                dec.append(sym)
                bitpos += blen
            else:
                found = False
                for bl in range(9, max_blen + 1):
                    c = chunk & ((1 << bl) - 1)
                    if (bl, c) in long_codes:
                        dec.append(long_codes[(bl, c)])
                        bitpos += bl
                        found = True
                        break
                if not found:
                    raise ValueError(f'{path.name} row[{i}] id={rid}: Huffman decode failed at {len(dec)}/{out_len}')

        hdr = dec[0]
        if hdr == 0xFF:
            if len(dec) != 1 + row_sz:
                raise ValueError(f'{path.name} row[{i}] raw length mismatch: {len(dec)} != {1 + row_sz}')
            row = bytes(dec[1 : 1 + row_sz])
        elif hdr & 0x80:
            tpl_idx = hdr & 0x7F
            row_arr = bytearray(templates[tpl_idx])
            mask = dec[1 : 1 + mask_len]
            p_i = 1 + mask_len
            for bp in range(row_sz):
                if (mask[bp >> 3] >> (bp & 7)) & 1:
                    row_arr[bp] = dec[p_i]
                    p_i += 1
            if p_i != len(dec):
                raise ValueError(f'{path.name} row[{i}] patch length mismatch: {p_i} != {len(dec)}')
            row = bytes(row_arr)
        else:
            if len(dec) != 1:
                raise ValueError(f'{path.name} row[{i}] template length mismatch: {len(dec)} != 1')
            row = templates[hdr]
        rows.append((rid, row))

    return rows, row_sz


@dataclass
class Gt5SpecDb:
    """Loaded GT5 SpecDB tables with fast joins by car_id or car_label."""

    spec_dir: Path
    unistr: List[str] = field(default_factory=list)
    str_en: List[str] = field(default_factory=list)
    str_zh: List[str] = field(default_factory=list)
    str_ja: List[str] = field(default_factory=list)
    makers: Dict[int, str] = field(default_factory=dict)
    tuners: Dict[int, str] = field(default_factory=dict)
    car_labels: Dict[int, str] = field(default_factory=dict)
    label_to_car_id: Dict[str, int] = field(default_factory=dict)
    generic_car: Dict[int, bytes] = field(default_factory=dict)
    model_info_idi: Dict[int, str] = field(default_factory=dict)
    model_info: Dict[int, bytes] = field(default_factory=dict)
    label_to_model: Dict[str, Tuple[int, str]] = field(default_factory=dict)
    car_name_en: Dict[int, bytes] = field(default_factory=dict)
    car_name_zh: Dict[int, bytes] = field(default_factory=dict)
    car_name_ja: Dict[int, bytes] = field(default_factory=dict)
    default_parts: Dict[int, bytes] = field(default_factory=dict)
    default_param: Dict[int, bytes] = field(default_factory=dict)
    car_custom_info: Dict[int, bytes] = field(default_factory=dict)
    engine: Dict[int, bytes] = field(default_factory=dict)
    chassis: Dict[int, bytes] = field(default_factory=dict)
    drivetrain: Dict[int, bytes] = field(default_factory=dict)
    gear: Dict[int, bytes] = field(default_factory=dict)
    suspension: Dict[int, bytes] = field(default_factory=dict)
    brake: Dict[int, bytes] = field(default_factory=dict)
    lsd: Dict[int, bytes] = field(default_factory=dict)
    paint_color_info: Dict[int, bytes] = field(default_factory=dict)
    variations_by_car: Dict[int, List[bytes]] = field(default_factory=dict)

    @classmethod
    def load(cls, reader: Optional[Gt5ArchiveReader] = None, cache_raw_dir: Optional[Path] = None) -> 'Gt5SpecDb':
        reader = reader or Gt5ArchiveReader()
        raw_root = cache_raw_dir or (reader.cache_dir / 'raw')
        wanted: List[str] = []
        for t in REQUIRED_TABLES:
            for ext in ('dbt', 'idi'):
                p = f'{SPECDB_REL_PREFIX}/{t}.{ext}'
                if reader.resolve_source(p):
                    wanted.append(p)
        for fn in EXTRA_FILES:
            p = f'{SPECDB_REL_PREFIX}/{fn}'
            if reader.resolve_source(p):
                wanted.append(p)
        reader.extract_files(wanted, raw_root)

        sdir = raw_root / SPECDB_REL_PREFIX
        db = cls(spec_dir=sdir)
        db.unistr = parse_gtst(sdir / 'UnistrDB.sdb')
        db.str_en = parse_gtst(sdir / 'american_StrDB.sdb')
        db.str_zh = parse_gtst(sdir / 'big5_StrDB.sdb')
        db.str_ja = parse_gtst(sdir / 'japanese_StrDB.sdb')

        db.makers = {
            rid: db._unistr_at(struct.unpack('>I', r)[0]) for rid, r in decode_gtdb(sdir / 'MAKER.dbt')[0]
        }
        db.tuners = {
            rid: db._unistr_at(struct.unpack('>I', r)[0]) for rid, r in decode_gtdb(sdir / 'TUNER.dbt')[0]
        }
        db.car_labels = parse_gtid(sdir / 'GENERIC_CAR.idi')
        db.label_to_car_id = {v: k for k, v in db.car_labels.items()}
        db.generic_car = dict(decode_gtdb(sdir / 'GENERIC_CAR.dbt')[0])
        db.model_info_idi = parse_gtid(sdir / 'MODEL_INFO.idi')
        db.model_info = dict(decode_gtdb(sdir / 'MODEL_INFO.dbt')[0])

        for mi_id, mi_row in db.model_info.items():
            u = struct.unpack_from('>I', mi_row, 0)[0]
            lbl = db._unistr_at(u)
            mc = db.model_info_idi.get(mi_id, '')
            if lbl and mc:
                db.label_to_model[lbl] = (mi_id, mc)

        db.car_name_en = dict(decode_gtdb(sdir / 'CAR_NAME_american.dbt')[0])
        db.car_name_zh = dict(decode_gtdb(sdir / 'CAR_NAME_big5.dbt')[0])
        db.car_name_ja = dict(decode_gtdb(sdir / 'CAR_NAME_japanese.dbt')[0])
        db.default_parts = dict(decode_gtdb(sdir / 'DEFAULT_PARTS.dbt')[0])
        db.default_param = dict(decode_gtdb(sdir / 'DEFAULT_PARAM.dbt')[0])
        db.car_custom_info = dict(decode_gtdb(sdir / 'CAR_CUSTOM_INFO.dbt')[0])
        db.engine = dict(decode_gtdb(sdir / 'ENGINE.dbt')[0])
        db.chassis = dict(decode_gtdb(sdir / 'CHASSIS.dbt')[0])
        db.drivetrain = dict(decode_gtdb(sdir / 'DRIVETRAIN.dbt')[0])
        db.gear = dict(decode_gtdb(sdir / 'GEAR.dbt')[0])
        db.suspension = dict(decode_gtdb(sdir / 'SUSPENSION.dbt')[0])
        db.brake = dict(decode_gtdb(sdir / 'BRAKE.dbt')[0])
        db.lsd = dict(decode_gtdb(sdir / 'LSD.dbt')[0])
        db.paint_color_info = dict(decode_gtdb(sdir / 'PAINT_COLOR_INFO.dbt')[0])

        for cid, row in decode_gtdb(sdir / 'VARIATION.dbt')[0]:
            db.variations_by_car.setdefault(cid, []).append(row)

        return db

    def _unistr_at(self, idx: int) -> str:
        return self.unistr[idx] if 0 <= idx < len(self.unistr) else ''

    @staticmethod
    def _str_at(pool: List[str], idx: int) -> str:
        return pool[idx] if 0 <= idx < len(pool) else ''

    def get_car_names(self, car_id: int) -> dict:
        def read_pair(tbl: Dict[int, bytes], pool: List[str]) -> Tuple[str, str]:
            r = tbl.get(car_id)
            if not r:
                return ('', '')
            i0, _, i2 = struct.unpack_from('>3I', r, 0)
            return (self._str_at(pool, i0), self._str_at(pool, i2))

        en_full, en_short = read_pair(self.car_name_en, self.str_en)
        zh_full, zh_short = read_pair(self.car_name_zh, self.str_zh)
        ja_full, ja_short = read_pair(self.car_name_ja, self.str_ja)
        return {
            'en': {'name': en_full, 'short_name': en_short},
            'zh_tw': {'name': zh_full, 'short_name': zh_short},
            'ja': {'name': ja_full, 'short_name': ja_short},
        }

    def get_default_part_ids(self, default_parts_id: int) -> Dict[int, int]:
        """Parse (category_id, part_row_id) pairs from DEFAULT_PARTS (322B)."""
        r = self.default_parts.get(default_parts_id)
        if not r:
            return {}
        out: Dict[int, int] = {}
        n_pairs = len(r) // 8
        for i in range(n_pairs):
            cat, pid = struct.unpack_from('>II', r, i * 8)
            if cat != 0xFFFFFFFF and pid != 0xFFFFFFFF:
                out[cat] = pid
        return out

    def get_car_record(self, car_id_or_label: int | str) -> dict:
        if isinstance(car_id_or_label, str):
            cid = self.label_to_car_id[car_id_or_label]
        else:
            cid = int(car_id_or_label)
        lbl = self.car_labels[cid]
        gc = self.generic_car[cid]
        mi_id, model_code = self.label_to_model.get(lbl, (0, ''))

        df_parts_id = struct.unpack_from('>I', gc, 4)[0]
        price = struct.unpack_from('>I', gc, 8)[0]
        year = struct.unpack_from('>H', gc, 32)[0]
        maker_id = gc[39]
        tuner_id = gc[40]
        maker_code = self.makers.get(maker_id, '')
        tuner_code = self.tuners.get(tuner_id, '')

        parts_map = self.get_default_part_ids(df_parts_id)
        eng_id = parts_map.get(13)
        chs_id = parts_map.get(7)
        drv_id = parts_map.get(11)
        gear_id = parts_map.get(12)
        susp_id = parts_map.get(4)
        brake_id = parts_map.get(2)
        lsd_id = parts_map.get(23)

        engine_info = self._decode_engine(eng_id)
        chassis_info = self._decode_chassis(chs_id)
        gear_info = self._decode_gear(gear_id)
        drv_info = self._decode_drivetrain(drv_id)

        variations = []
        for vr in self.variations_by_car.get(cid, []):
            vals = struct.unpack_from('>11I', vr, 0)
            bgr = vals[5]
            rgb_hex = f'#{bgr & 0xFF:02X}{(bgr >> 8) & 0xFF:02X}{(bgr >> 16) & 0xFF:02X}'
            pci_id = vals[10]
            variations.append(
                {
                    'var_index': vals[1],
                    'name_ja': self._unistr_at(vals[2]).strip(),
                    'name_en': self._unistr_at(vals[3]).strip(),
                    'rgb_hex': rgb_hex,
                    'bgr_int': bgr,
                    'paint_color_info_id': pci_id,
                    'paint_color_info_hex': self.paint_color_info[pci_id].hex() if pci_id in self.paint_color_info else '',
                    'raw_hex': vr.hex(),
                }
            )

        return {
            'car_id': cid,
            'orig_label': lbl,
            'model_info_id': mi_id,
            'model_code': model_code,
            'default_parts_id': df_parts_id,
            'price': price,
            'year': year,
            'maker_id': maker_id,
            'maker_code': maker_code,
            'tuner_id': tuner_id,
            'tuner_code': tuner_code,
            'names': self.get_car_names(cid),
            'default_part_ids': parts_map,
            'engine': engine_info,
            'chassis': chassis_info,
            'suspension': self._decode_suspension(susp_id),
            'lsd': self._decode_lsd(lsd_id),
            'brake': self._decode_brake(brake_id),
            'gear': gear_info,
            'drivetrain': drv_info,
            'variations': variations,
            'raw_tables_hex': {
                'generic_car': gc.hex(),
                'model_info': self.model_info[mi_id].hex() if mi_id in self.model_info else '',
                'default_parts': self.default_parts[df_parts_id].hex() if df_parts_id in self.default_parts else '',
                'default_param': self.default_param[cid].hex() if cid in self.default_param else '',
                'car_custom_info': self.car_custom_info[cid].hex() if cid in self.car_custom_info else '',
                'suspension': self.suspension[susp_id].hex() if susp_id in self.suspension else '',
                'lsd': self.lsd[lsd_id].hex() if lsd_id in self.lsd else '',
                'brake': self.brake[brake_id].hex() if brake_id in self.brake else '',
            },
        }

    def _decode_engine(self, eng_id: Optional[int]) -> dict:
        if eng_id is None or eng_id not in self.engine:
            return {}
        eb = self.engine[eng_id]
        u0, u_disp, u_layout, u_valve, u_asp = struct.unpack_from('>5I', eb, 0)
        peak_disp_ps = struct.unpack_from('>H', eb, 28)[0]
        redline_rpm = eb[84] * 100
        limiter_rpm = eb[85] * 100
        # The RPM reference after the 24 sample slots matches GT7 ENGINE
        # +0x238 for both source templates (787B 90, Countach 80).
        # Byte 86 is 250 on almost every GT5 car, including both imports.
        shift_rpm = eb[112] * 100
        npts = min(24, eb[87])
        torques_raw = struct.unpack_from(f'>{npts}H', eb, 34) if npts else ()
        curve = []
        for i in range(npts):
            rpm = eb[88 + i] * 100
            kgfm = torques_raw[i] / 100.0
            nm = kgfm * 9.80665
            ps = (kgfm * rpm) / 716.2 if rpm > 0 else 0.0
            curve.append(
                {
                    'rpm': rpm,
                    'torque_kgfm': round(kgfm, 3),
                    'torque_nm': round(nm, 3),
                    'power_ps': round(ps, 2),
                }
            )
        return {
            'engine_id': eng_id,
            'sound_id': u0,
            'displacement': self._unistr_at(u_disp),
            'layout': self._unistr_at(u_layout),
            'valvetrain': self._unistr_at(u_valve),
            'aspiration': self._unistr_at(u_asp),
            'peak_display_ps': peak_disp_ps,
            'redline_rpm': redline_rpm,
            'limiter_rpm': limiter_rpm,
            'shift_rpm': shift_rpm,
            'torque_curve': curve,
            'raw_hex': eb.hex(),
        }

    def _decode_chassis(self, chs_id: Optional[int]) -> dict:
        if chs_id is None or chs_id not in self.chassis:
            return {}
        cb = self.chassis[chs_id]
        length_mm, height_mm, wheelbase_mm, mass_kg = struct.unpack_from('>4H', cb, 0)
        tread_f_mm, tread_r_mm = struct.unpack_from('>2H', cb, 18)
        width_mm = struct.unpack_from('>H', cb, 22)[0]
        return {
            'chassis_id': chs_id,
            'length_mm': length_mm,
            'width_mm': width_mm,
            'height_mm': height_mm,
            'wheelbase_mm': wheelbase_mm,
            'mass_kg': mass_kg,
            'tread_front_mm': tread_f_mm,
            'tread_rear_mm': tread_r_mm,
            'front_weight_pct': cb[34],
            'ride_height_mm': list(struct.unpack_from('>2H', cb, 26)),
            # Coefficients in hundredths. All triples use min, max, default.
            'drag_coefficient': cb[44] / 100,
            'front_downforce': [v / 100 for v in cb[45:48]],
            'rear_downforce': [v / 100 for v in cb[48:51]],
            'secondary_downforce': [v / 100 for v in cb[65:67]],
            'axle_settings': list(cb[53:55]),
            'raw_hex': cb.hex(),
        }

    def _decode_suspension(self, susp_id: Optional[int]) -> dict:
        if susp_id is None or susp_id not in self.suspension:
            return {}
        raw = self.suspension[susp_id]

        def adjuster(offset: int, bands: int) -> dict:
            # Each band contains two raw endpoints and a one-based selector.
            # These are not GT7 percentages or physical damping coefficients.
            levels = raw[offset]
            ranges = []
            for i in range(bands):
                lo, hi, setting = struct.unpack_from('>3B', raw, offset + 1 + 3 * i)
                if not (0 < lo <= hi and 1 <= setting <= levels):
                    raise ValueError(f'Invalid GT5 suspension {susp_id} adjuster at {offset}')
                ranges.append({'min_raw': lo, 'max_raw': hi, 'setting': setting})
            return {'levels': levels, 'bands': ranges}

        # Min, max, installed. Toe is signed (negative for toe-out).
        return {
            'suspension_id': susp_id,
            'front_height_mm': list(struct.unpack_from('>3H', raw, 0)),
            'rear_height_mm': list(struct.unpack_from('>3H', raw, 6)),
            'front_camber_deg': [v / 10 for v in raw[27:30]],
            'rear_camber_deg': [v / 10 for v in raw[30:33]],
            'front_toe_deg': [v / 100 for v in struct.unpack_from('>3b', raw, 51)],
            'rear_toe_deg': [v / 100 for v in struct.unpack_from('>3b', raw, 54)],
            'front_spring_kgf_per_mm': [v / 10 for v in raw[64:67]],
            'rear_spring_kgf_per_mm': [v / 10 for v in raw[67:70]],
            'front_motion_ratio': raw[70] / 100,
            'rear_motion_ratio': raw[71] / 100,
            'damper_adjusters': [adjuster(i, 2) for i in (84, 91, 98, 105)],
            'front_anti_roll_bar': adjuster(114, 1),
            'rear_anti_roll_bar': adjuster(118, 1),
        }

    def _decode_lsd(self, lsd_id: Optional[int]) -> dict:
        if lsd_id is None or lsd_id not in self.lsd:
            return {}
        raw = self.lsd[lsd_id]
        if len(raw) != 27:
            raise ValueError(f'Unexpected GT5 LSD layout for {lsd_id}')

        def axle(offset: int) -> dict:
            r = raw[offset:offset + 12]
            # Acceleration and braking repeat the installed value before the triple.
            if r[4] != r[7] or r[8] != r[11]:
                raise ValueError(f'Inconsistent GT5 LSD settings for {lsd_id}')
            return {
                'type_code': r[0],
                'initial_torque': list(r[1:4]),
                'acceleration': list(r[5:8]),
                'braking': list(r[9:12]),
            }

        return {'lsd_id': lsd_id, 'category': raw[2], 'front': axle(3), 'rear': axle(15)}

    def _decode_gear(self, gear_id: Optional[int]) -> dict:
        if gear_id is None or gear_id not in self.gear:
            return {}
        gb = self.gear[gear_id]
        vals = struct.unpack_from('>15H', gb)
        # Adjustable transmissions can have a full gear count but no fixed
        # ratios. The three final-drive words are min, max and default.
        count = gb[36]
        slots = vals[:min(count, 11)]
        return {
            'gear_id': gear_id,
            'gear_count': count,
            'ratios': [v / 1000 for v in slots] if any(slots) else [],
            'reverse_ratio': vals[11] / 1000,
            'final_drive_min': vals[12] / 1000,
            'final_drive_max': vals[13] / 1000,
            'final_drive': vals[14] / 1000,
            'auto_set': bool(gb[37]),
            'speed_range_kmh': [v * 10 for v in gb[38:41]],
            'raw_hex': gb.hex(),
        }

    def _decode_brake(self, brake_id: Optional[int]) -> dict:
        if brake_id is None or brake_id not in self.brake:
            return {}
        raw = self.brake[brake_id]
        return {'brake_id': brake_id, 'front_raw': raw[3], 'rear_raw': raw[4]}

    def _decode_drivetrain(self, drv_id: Optional[int]) -> dict:
        if drv_id is None or drv_id not in self.drivetrain:
            return {}
        db = self.drivetrain[drv_id]
        return {
            'drivetrain_id': drv_id,
            'layout': db[16],
            'inertia': struct.unpack_from('>H', db)[0] / 1000,
            'parameters_raw': list(struct.unpack_from('>6H', db)),
            'raw_hex': db.hex(),
        }




def main() -> None:
    db = Gt5SpecDb.load()
    print(f'Loaded GT5 SpecDB: {len(db.car_labels)} cars, {len(db.label_to_model)} model mappings')


if __name__ == '__main__':
    main()
