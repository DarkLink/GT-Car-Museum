# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Compile source-derived GT4 pilot models (body, wheel, CAR5 info).

The GT4 frontend supplies source geometry and metadata; this module adapts
those artifacts to the GT7 runtime layouts without borrowing GT7 geometry or
vehicle data. Experimental until the complete public GT4 pipeline lands.
"""

from __future__ import annotations

from io import BytesIO
import json
import math
import struct
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.frontends.gt4.assembly import Assembly, local_rims
from modkit.targets.gt7 import car5_cameras, mdl4_builder, mdl4_compiler as compiler, mdl4_lights, single_vehicle, stock_import, wheel_surfaces
from modkit.targets.gt7.source_surfaces import InteriorAtlas
from modkit.targets.gt7.static_models import StaticAtlas, compile_snapshot, high_open_layout, readback
from modkit.targets.gt7 import bench_clearance

WHEEL_SLOTS = {
    # Omit untextured mat-10 mirror-chrome slots (HQ 0/6/12/17, Race 9/17/25/33)
    # that share identical coordinates with the textured rim+tire draws and Z-fight.
    False: ((1, 27), (7, 28), (13, 29), (18, 30)),
    True: ((8, 3), (16, 11), (24, 20), (32, 28)),
}


def _read_glb(path: Path):
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF" or struct.unpack_from("<I", raw, 8)[0] != len(raw):
        raise ValueError(f"Invalid GLB container: {path}")
    length, kind = struct.unpack_from("<I4s", raw, 12)
    if kind != b"JSON":
        raise ValueError(f"Missing GLB JSON chunk: {path}")
    doc = json.loads(raw[20:20 + length])
    pos = 20 + length
    blen, bkind = struct.unpack_from("<I4s", raw, pos)
    if bkind != b"BIN\x00":
        raise ValueError(f"Missing GLB binary chunk: {path}")
    return doc, raw[pos + 8:pos + 8 + blen]


def glb_bounds(paths):
    """Compute finite world-space bounds over all source GLB primitives."""
    lows, highs = [], []
    for path in paths:
        doc, blob = _read_glb(path)
        for mesh in doc.get("meshes", []):
            for prim in mesh["primitives"]:
                attrs = prim["attributes"]
                acc = doc["accessors"][attrs["POSITION"]]
                arr = np.asarray(compiler._read_accessor(doc, blob, attrs["POSITION"]), dtype="<f8")
                if not np.isfinite(arr).all():
                    raise ValueError(f"Non-finite source position in {path}")
                lows.append(arr.min(0))
                highs.append(arr.max(0))
    if not lows:
        raise ValueError("Empty GT4 source geometry")
    return np.min(lows, axis=0).tolist(), np.max(highs, axis=0).tolist()


def _glb_primitives(path: Path):
    doc, blob = _read_glb(path)
    for node in doc.get("nodes", []):
        mesh = doc["meshes"][node["mesh"]]
        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            pos = np.asarray(compiler._read_accessor(doc, blob, attrs["POSITION"]), dtype="<f4")
            idx = np.asarray(compiler._read_accessor(doc, blob, prim["indices"]), dtype="<u4").reshape(-1)
            if len(idx) < 3:
                continue
            if "NORMAL" in attrs:
                nrm = np.asarray(compiler._read_accessor(doc, blob, attrs["NORMAL"]), dtype="<f4")
            else:
                nrm = compiler._compute_smooth_normals(pos, idx)
            if "TEXCOORD_0" in attrs:
                uv = np.asarray(compiler._read_accessor(doc, blob, attrs["TEXCOORD_0"]), dtype="<f4")
            else:
                uv = np.zeros((len(pos), 2), dtype="<f4")
            mat = doc["materials"][prim["material"]]
            tex = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            source = doc["textures"][tex]["source"]
            image = doc["images"][source]["bufferView"]
            view = doc["bufferViews"][image]
            start = view.get("byteOffset", 0)
            with Image.open(BytesIO(blob[start:start + view["byteLength"]])) as im:
                if im.format != "PNG":
                    raise ValueError("GT4 wheel texture is not a PNG")
                rgba = im.convert("RGBA")
            yield dict(node=node.get("name", ""), pos=pos, nrm=nrm, uv=uv, idx=idx,
                       source=source, image=rgba, extras=prim.get("extras", {}))


class WheelAtlas:
    """Atlas the source rim and tire maps and localize each corner."""

    def __init__(self, rim_path: Path, tire_path: Path, mounts) -> None:
        self.charts = InteriorAtlas(side=1024)
        self.images = {}
        self.mounts = {m["corner"]: m for m in mounts}
        if len(self.mounts) != len(mounts):
            raise ValueError("Duplicate GT4 wheel corner mounts")
        self.pieces = {corner: [] for corner in self.mounts}
        for kind, path in (("rim", rim_path), ("tire", tire_path)):
            for prim in _glb_primitives(path):
                key = f"{kind}:{prim['source']}"
                geometry = (prim["pos"], prim["nrm"], prim["uv"], prim["idx"])
                if key not in self.images:
                    self.images[key] = prim["image"]
                    self.charts.add(key, prim["image"], geometry)
                if kind == "rim":
                    callback = prim["extras"].get("wheel_callback")
                    if callback is None:
                        raise ValueError("GT4 rim primitive lacks wheel callback")
                    for corner, local in local_rims(mounts, callback, geometry):
                        self.pieces[corner].append((key, local))
                else:
                    name = prim["node"]
                    if not name.startswith("tire") or not name[4:].isdigit():
                        raise ValueError(f"Unexpected GT4 tire node {name!r}")
                    corner = int(name[4:])
                    if corner not in self.mounts:
                        raise ValueError(f"GT4 tire node {name!r} has no matching mount")
                    mount = self.mounts[corner]
                    sign = -1 if corner % 2 else 1
                    pos = prim["pos"].astype(float)
                    nrm = prim["nrm"].astype(float)
                    rel = pos - np.asarray(mount["position"], dtype=float)
                    rel[:, 0] = rel[:, 0] * sign + mount["tire_width"] / 2
                    nrm[:, 0] *= sign
                    # Undo the mirrored assembly transform on both normals and
                    # triangle winding, as for rims in local_rims().
                    idx = prim["idx"]
                    if sign < 0:
                        idx = idx.reshape(-1, 3)[:, [0, 2, 1]].ravel()
                    self.pieces[corner].append(
                        (key, (rel.astype("<f4"), nrm.astype("<f4"), prim["uv"], idx)))
        if not all(self.pieces[c] for c in self.pieces):
            raise ValueError("Incomplete GT4 wheel corners")
        self.image = self.charts.finish()
        self.rects = self.charts.rects
        single_front = len(self.mounts) == 3 and 0 in self.mounts and 1 not in self.mounts
        front_shift_x = stock_import.SINGLE_FRONT_PHYSICS_TREAD_MM / 2000.0 if single_front else 0.0
        self.corners = {}
        for corner, pieces in self.pieces.items():
            mapped = [self.charts.map(key, geom) for key, geom in pieces]
            offsets = np.cumsum([0] + [len(g[0]) for g in mapped[:-1]])
            pos = np.concatenate([g[0] for g in mapped]).astype("<f4")
            if corner == 0 and front_shift_x:
                # Compensate the non-zero front physics track so the single
                # front wheel still renders dead-center at world X = 0.
                pos[:, 0] += np.float32(front_shift_x)
            self.corners[corner] = (
                pos,
                np.concatenate([g[1] for g in mapped]).astype("<f4"),
                np.concatenate([g[2] for g in mapped]).astype("<f4"),
                np.concatenate([g[3] + np.uint32(off) for g, off in zip(mapped, offsets)]).astype("<u4"),
            )


def wheel_slot_map(corners, race: bool) -> dict[int, int]:
    """Map present physical corners to native wheel draw slots.

    Four-wheel cars populate all four corner groups. A GT4 single-front car
    supplies corners 0 (front centre), 2 and 3 (rear left/right); corner 1 is
    left empty and its three front-right draws are collapsed.
    """
    corners = set(corners)
    if corners not in ({0, 1, 2, 3}, {0, 2, 3}):
        raise ValueError(f"Unsupported GT4 wheel corner set: {sorted(corners)}")
    slots = WHEEL_SLOTS[bool(race)]
    return {slot: corner for corner, group in enumerate(slots)
            for slot in group if corner in corners}


def _disable_outer_wheel_plane_cull(out: bytearray, model, race: bool) -> int:
    """Clear the u16 skip on (+1, 0, 0) 0x4e plane guards in wheel models 0..3.

    Once untextured chrome slots are retired, skipping the textured outer draw
    when viewed from behind hides the entire wheel on open-chassis cars.
    """
    patched = 0
    for mid in range(4):
        start, end = model.model_vm_ranges[mid]
        pos = start
        while pos < end:
            op = out[pos]
            pos += 1
            if op == 0x55:
                cnt = struct.unpack_from("<H", out, pos)[0]
                pos += 2
                for _ in range(cnt):
                    flags = out[pos]
                    pos += 18 + (flags & 2)
            elif op == 0x4E:
                floats = struct.unpack_from("<7f", out, pos + 4)
                if floats[3] > 0.5:
                    struct.pack_into("<H", out, pos + 32, 0)
                    patched += 1
                pos += 34
            elif op == 0x3B:
                pos += 4
            elif op == 0x56:
                cnt = out[pos + 2]
                pos += 3 + cnt * 2
            elif op in (0x03, 0x5D):
                pos += 1
            elif op == 0x00:
                break
            else:
                raise ValueError(f"Unsupported wheel VM opcode {op:#x} at {pos - 1:#x}")
    if patched != 4:
        raise ValueError(f"Expected 4 (+1,0,0) wheel 0x4e plane guards (race={race}), patched {patched}")
    return patched


def _find_wheel_bead_offset_ptr(raw: bytes | bytearray) -> int:
    cnt = struct.unpack_from("<I", raw, 0x50)[0]
    table = struct.unpack_from("<Q", raw, 0x118)[0]
    if cnt <= 0 or not (0 < table <= len(raw) - cnt * 8):
        raise ValueError("Invalid wheel parameter table header")
    for i in range(cnt):
        ptr = struct.unpack_from("<Q", raw, table + i * 8)[0]
        if not (0 < ptr <= len(raw) - 0x18):
            raise ValueError(f"Wheel parameter entry {i} out of bounds")
        s_ptr = struct.unpack_from("<Q", raw, ptr)[0]
        if not (0 < s_ptr < len(raw)):
            raise ValueError(f"Wheel parameter name pointer {i} out of bounds")
        end = raw.find(b"\x00", s_ptr)
        if end < 0:
            raise ValueError(f"Unterminated wheel parameter name at {i}")
        if bytes(raw[s_ptr:end]) == b"beadOffset":
            return ptr
    raise ValueError("Missing beadOffset parameter in wheel template")


def read_wheel_bead_offset(raw: bytes | bytearray) -> tuple[float, float]:
    """Read ``beadOffset`` ``(front_mm, rear_mm)`` from a wheel 4LDM."""
    ptr = _find_wheel_bead_offset_ptr(raw)
    front_mm, rear_mm = struct.unpack_from("<2f", raw, ptr + 0x10)
    return (float(front_mm), float(rear_mm))


def _patch_wheel_bead_offset(out: bytearray, front_mm: float, rear_mm: float) -> tuple[float, float]:
    """Write ``beadOffset`` ``(front_mm, rear_mm)`` into the wheel 4LDM CPU block."""
    ptr = _find_wheel_bead_offset_ptr(out)
    front_val = float(front_mm)
    rear_val = float(rear_mm)
    if not (math.isfinite(front_val) and math.isfinite(rear_val)):
        raise ValueError(f"Non-finite wheel beadOffset: {(front_val, rear_val)}")
    struct.pack_into("<2f", out, ptr + 0x10, front_val, rear_val)
    return (front_val, rear_val)


INVISIBLE_TIRE_ZFUNC_NEVER = 0x00
INVISIBLE_TIRE_CLEAR_WRITE_MASK = 0x0380
INVISIBLE_TIRE_DEPTH_ENABLE_MASK = 0x0010


def read_invisible_tire_state(raw: bytes | bytearray) -> tuple[int, int]:
    """Read ``(zfunc, flags)`` from the primary render state of a tire 4LDM."""
    if raw[:4] != b"4LDM" or len(raw) < 0x600:
        raise ValueError("Invalid tire 4LDM container")
    mat_off = struct.unpack_from("<I", raw, 0x100)[0]
    if not (0 < mat_off <= len(raw) - 0x5C):
        raise ValueError(f"Tire material table offset out of bounds: {mat_off:#x}")
    rs_off = struct.unpack_from("<I", raw, mat_off + 0x58)[0]
    if not (mat_off < rs_off <= len(raw) - 0x28):
        raise ValueError(f"Tire render state offset out of bounds: {rs_off:#x}")
    zfunc = int(raw[rs_off + 0x16])
    flags = struct.unpack_from("<I", raw, rs_off + 0x18)[0]
    return zfunc, flags


def compile_invisible_tire_model(raw: bytes) -> bytes:
    """Patch a native zero-mesh tire 4LDM so it loads normally without drawing.

    Sets the material depth compare to NEVER and clears depth/RGB/alpha write
    masks while keeping depth testing enabled so early-Z discards every pixel.
    """
    if raw[:4] != b"4LDM" or len(raw) < 0x600:
        raise ValueError("Invalid tire 4LDM template")
    cpu_size, gpu_size = struct.unpack_from("<II", raw, 8)
    if cpu_size > 26_624:
        raise ValueError(f"Tire template CPU size {cpu_size} exceeds pool ceiling 26624")
    if gpu_size > 220_000:
        raise ValueError(f"Tire template GPU size {gpu_size} exceeds pool ceiling 220000")
    model = gt7_mdl4.parse_mdl4(raw, None)
    if model._mesh_cnt != 0:
        raise ValueError(f"Tire template must have _mesh_cnt == 0, got {model._mesh_cnt}")
    mat_off = struct.unpack_from("<I", raw, 0x100)[0]
    rs_off = struct.unpack_from("<I", raw, mat_off + 0x58)[0]
    zfunc, flags = read_invisible_tire_state(raw)
    required = INVISIBLE_TIRE_CLEAR_WRITE_MASK | INVISIBLE_TIRE_DEPTH_ENABLE_MASK
    if zfunc != 0x03 or (flags & required) != required:
        raise ValueError(
            f"Unexpected native tire render state: zfunc={zfunc:#x}, flags={flags:#010x}"
        )
    out = bytearray(raw)
    out[rs_off + 0x16] = INVISIBLE_TIRE_ZFUNC_NEVER
    new_flags = flags & ~INVISIBLE_TIRE_CLEAR_WRITE_MASK
    struct.pack_into("<I", out, rs_off + 0x18, new_flags)
    if read_invisible_tire_state(out) != (INVISIBLE_TIRE_ZFUNC_NEVER, new_flags):
        raise ValueError("Invisible tire render state readback mismatch")
    return bytes(out)


def _wheel_shadow_slots(model):
    slots = {}
    for corner, side in enumerate(('front_left', 'front_right', 'rear_left', 'rear_right')):
        group = f'FIX{corner+1}_wheel_shadow_{side}|FIX'
        draws = model.walk_model_vm(group, lod_map={0: 0})
        if len(draws) != 1:
            raise ValueError(f'Expected one shadow draw for {group}')
        slot = draws[0].mesh_idx
        fmt, = struct.unpack_from('<I', model.data, model._mesh_tbl + slot*128 + 8)
        fvf = model.fvfs[fmt]
        if (slot in slots or fvf.stride1 != 12 or
                [(a.name, a.dtype, a.count, a.stream, a.offset) for a in fvf.attrs]
                != [('position', 6, 3, 0, 0)]):
            raise ValueError(f'Incompatible wheel shadow slot for {group}')
        slots[slot] = (corner, group)
    return slots


def verify_wheel_shadows(model, *, single_front, race):
    from modkit.targets.gt7 import cockpit
    for slot, (corner, group) in _wheel_shadow_slots(model).items():
        mesh = model.decode_mesh(slot)
        outer = model.decode_mesh(WHEEL_SLOTS[race][corner][0])
        if single_front and corner == 1:
            if mesh is not None or outer is not None:
                raise ValueError('Unexpected right front wheel or shadow')
            continue
        if (mesh is None or outer is None or not np.array_equal(mesh.indices, outer.indices)
                or not np.allclose(mesh.positions, outer.positions, atol=5e-4, rtol=0)):
            raise ValueError(f'Wheel shadow does not match {group}')
        row = cockpit._model_row(model, group)
        radius, *center = struct.unpack_from('<4f', model.data, row+4)
        ptr, = struct.unpack_from('<Q', model.data, row+72)
        corners = np.frombuffer(model.data, '<f4', 24, ptr).reshape(-1, 3)
        points = mesh.positions
        if (not np.isfinite([radius, *center]).all() or not np.isfinite(corners).all()
                or np.linalg.norm(points-center, axis=1).max() > radius + 1e-4
                or (points.min(0) < corners.min(0) - 1e-4).any()
                or (points.max(0) > corners.max(0) + 1e-4).any()):
            raise ValueError(f'Wheel shadow clipped by {group} bounds')


def compile_wheel_model(template: bytes, rim_path: Path, tire_path: Path, mounts,
                        suffix: str, resource: str, *,
                        open_wheels: bool = False,
                        bead_offset_mm: tuple[float, float] = (0.0, 0.0)) -> tuple[bytes, dict]:
    """Compile a full source rim+tire wheel into the native 12-slot wheel rig."""
    if suffix not in ("hq/wheel", "race/wheel"):
        raise ValueError("Expected a wheel layout")
    race = suffix == "race/wheel"
    atlas = WheelAtlas(rim_path, tire_path, mounts)
    model = gt7_mdl4.parse_mdl4(template, None)
    live = wheel_slot_map(atlas.corners, race)
    out = bytearray(template)
    if open_wheels:
        from modkit.targets.gt7 import cockpit
        for slot, (corner, group) in _wheel_shadow_slots(model).items():
            if corner in atlas.corners:
                if (race and slot in live) or (not race and live.get(slot) != corner):
                    raise ValueError(f'Conflicting wheel shadow slot {slot}')
                live[slot] = corner
                cockpit._write_model_bounds(out, model, group, atlas.corners[corner][0])
    for slot in range(model._mesh_cnt):
        if slot in live:
            compiler._patch_mesh_entry_with_buffers(
                out, model._mesh_tbl, slot, model.fvfs, *atlas.corners[live[slot]])
        else:
            compiler._collapse_mesh_ranges(out, model._mesh_tbl, slot, clear_patches=True)
    plane_cull_disabled = _disable_outer_wheel_plane_cull(out, model, race)
    patched_bead = _patch_wheel_bead_offset(out, bead_offset_mm[0], bead_offset_mm[1])
    out.extend(bytes(-len(out) % 256))
    struct.pack_into("<I", out, 12, len(out) - struct.unpack_from("<I", out, 8)[0])
    start = mdl4_builder.extract_shader_runtime(template)["old_gpu_code_start"]
    raw, cleanup = compiler._retire_wheel_buffers(template, bytes(out), start)
    if sorted(cleanup["live"]) != sorted(live):
        raise ValueError("Unexpected GT4 live wheel slots")
    stats = dict(geometry_cleanup=cleanup,
                 plane_cull_disabled=plane_cull_disabled,
                 bead_offset_mm=list(patched_bead),
                 triangles=sum(len(g[3]) // 3 for g in atlas.corners.values()),
                 corners={str(c): len(g[3]) // 3 for c, g in atlas.corners.items()},
                 wheel_layout="single_front" if len(atlas.corners) == 3 else "four_wheels")
    data = wheel_surfaces.install_maps(bytearray(raw), model, atlas.image, race, stats)
    readback_bead = read_wheel_bead_offset(data)
    if not (math.isclose(readback_bead[0], patched_bead[0], abs_tol=1e-4)
            and math.isclose(readback_bead[1], patched_bead[1], abs_tol=1e-4)):
        raise ValueError(f"GT4 wheel beadOffset readback mismatch: {readback_bead} != {patched_bead}")
    checked = single_vehicle.check_loose_model(data, stats, suffix, native=False)
    if open_wheels:
        verify_wheel_shadows(checked, single_front=len(atlas.corners) == 3, race=race)
        stats["source_shadow_bounds"] = True
    color = 6 if race else 4
    for tid, digest in stats["wheel_maps"].items():
        from modkit.targets.gt7.surface_audit import _texture
        _texture(checked, int(tid), digest, int(tid) == color)
    for slot, corner in live.items():
        mesh = checked.decode_mesh(slot)
        pos, _, uv, idx = atlas.corners[corner]
        if mesh is None or not np.array_equal(mesh.indices.ravel(), idx):
            raise ValueError(f"GT4 wheel draw mismatch at {slot}")
        if not np.allclose(mesh.positions, pos, atol=5e-4, rtol=0):
            raise ValueError(f"GT4 wheel positions changed at {slot}")
    stats["output_size"] = len(data)
    return data, stats


GT4_DRIVER_POSE_ADJUSTMENTS: dict[str, dict] = {
    "benz0001": {
        "steer_delta": (0.0, -0.095, 0.030),
        "feet_delta": (0.0, -0.105, -0.030),
        "hip_delta": (0.0, -0.220, -0.040),
        "pitch_override": 0.10,
        "hand_rest_delta": (0.0, -0.217, -0.040),
        "head_y_delta": -0.220,
    },
    "dmlr0001": {
        "steer_delta": (0.0, 0.0, 0.0),
        "feet_delta": (0.0, -0.210, 0.0),
        "hip_delta": (0.0, -0.080, 0.0),
        "pitch_override": 0.18,
        "hand_rest_delta": (0.0, -0.080, 0.0),
        "head_y_delta": -0.080,
    },
}


def _car4_lamp_groups(lamps: dict | None) -> tuple[list[dict], list[dict]]:
    front, rear, _rev = mdl4_lights._car4_lamp_groups(lamps)
    return front, rear


def patch_mdl4_lights(data: bytes, lamps: dict | None, *,
                      hq: bool, is_carriage: bool = False,
                      boxes: dict | None = None) -> tuple[bytes, dict]:
    """Delegate MDL4 +0x178 dynamic light/flare retargeting to ``mdl4_lights``."""
    return mdl4_lights.patch_mdl4_lights(data, lamps, hq=hq, is_carriage=is_carriage, boxes=boxes)


def _extract_daimler_rear_tail_geometry(root: Path, physics: dict, tier: str):
    """Extract Daimler's rear red lantern pane (shape 7 pkt 3) for race basicTail."""
    from modkit.frontends.gt4.car4 import read_car4, read_mdls
    from modkit.frontends.gt4.vif import decode_shape
    raw = (root / "source/car" / tier / physics["model_code"]).read_bytes()
    car = read_car4(raw)
    sec = car["sections"]["body"]
    mdls = raw[sec["offset"]:sec["offset"] + sec["mdls_bytes"]]
    meta = read_mdls(mdls)
    if len(meta["shapes"]) <= 7:
        raise ValueError("Missing Daimler lantern shape 7")
    pkts = decode_shape(mdls, meta["shapes"][7])
    if len(pkts) < 4:
        raise ValueError(f"Expected 4 packets in Daimler shape 7, got {len(pkts)}")
    _mat, _tex, banks, idx = pkts[3]
    pos = np.asarray(banks[0]["POSITION"], dtype="<f4")
    nrm = np.asarray(banks[0].get("NORMAL") if "NORMAL" in banks[0]
                     else compiler._compute_smooth_normals(pos, idx), dtype="<f4")
    uv = np.asarray(banks[0]["TEXCOORD_0"], dtype="<f4")
    idx_u = np.asarray(idx, dtype="<u4").reshape(-1)
    if len(idx_u) != 12:
        raise ValueError(f"Unexpected Daimler rear red lantern triangle indices: {len(idx_u)}")
    return (pos, nrm, uv, idx_u)


def compile_body_model(template: bytes, glb: Path, suffix: str, resource: str, axles, *,
                       lamps: dict | None = None, light_shapes=None, tail_geometry=None,
                       donor_profile: dict | None = None, variants=None) -> tuple[bytes, dict]:
    from modkit.frontends.gt4.paint import image_key
    data, stats = compile_snapshot(template, glb, suffix, resource, axles,
                                   light_shapes=light_shapes, tail_geometry=tail_geometry,
                                   donor_profile=donor_profile, patch_lights=False,
                                   variants=variants, image_key=image_key)
    is_carriage = high_open_layout(axles)
    data, light_stats = patch_mdl4_lights(data, lamps, hq=(suffix == "hq/body"), is_carriage=is_carriage)
    stats["mdl4_lights"] = light_stats
    single_vehicle.check_loose_model(data, stats, suffix, native=True)
    return data, stats


def _camera_row(mount, index):
    pose = (*mount["position"], *mount["rotation"])
    bits = mount["parameter_bits"]
    # GT4 unused optional views encode a null transform and +infinity.
    # GT7 has zeroed inactive camera rows in both copies of the table.
    if index >= 18 and not any(pose) and bits == 0x7F800000:
        return (0.0,) * 7
    zoom = struct.unpack("<f", struct.pack("<I", bits))[0]
    if len(pose) != 6 or not all(math.isfinite(v) for v in (*pose, zoom)):
        raise ValueError(f"GT4 camera {index} is not finite")
    return (*pose, zoom)


def _control_pose(car, model_code):
    pose = list(car["detail"]["pose"])
    adj = GT4_DRIVER_POSE_ADJUSTMENTS.get(model_code or "")
    if adj:
        pose[:3] = [v + shift for v, shift in zip(pose[:3], adj["steer_delta"])]
    return pose


def build_car5_info(template: bytes, car: dict, bounds, axles, *, model_code: str | None = None,
                    body_triangles=None, report=None) -> bytes:
    """Create CAR5 info from GT4 camera mounts, cockpit detail and axle data."""
    if car.get("detail") is None or len(car["controls"]["cameras"]["mounts"]) != 25:
        raise ValueError("GT4 CAR5 translation requires 25 camera mounts and cockpit detail")
    buf = bytearray(template)
    if buf[:4] != b"CAR5":
        raise ValueError("Expected GT7 CAR5 template")
    main = struct.unpack_from("<Q", buf, 0x10)[0]
    bbox_n = struct.unpack_from("<Q", buf, 0x28)[0]
    struct.pack_into("<6f", buf, bbox_n, *bounds)
    count, axle_off = struct.unpack_from("<I4xQ", buf, main + 0x58)
    for i in range(count):
        az = struct.unpack_from("<f", buf, axle_off + i * 16 + 8)[0]
        z = axles[0]["z"] if az < 0 else axles[1]["z"]
        struct.pack_into("<f", buf, axle_off + i * 16 + 8, float(z))
    struct.pack_into("<2f", buf, main + 0xA8, 2 * axles[0]["radius"], 2 * axles[1]["radius"])
    rows = {i: _camera_row(mount, i)
            for i, mount in enumerate(car["controls"]["cameras"]["mounts"])
            if i not in (2, 12, 13)}
    # GT4 unused mounts 2/12/13: GT7 uses index 2 as an extra chase slot.
    rows[2] = rows[1]
    rows[12] = (0.0,) * 7
    rows[13] = (0.0,) * 7
    rows[26] = rows[0]
    rows[27] = (rows[0][0], rows[0][1], rows[0][2], rows[0][3], rows[0][4] + 180.0, rows[0][5], rows[0][6])
    rows[28] = rows[3]
    rows[29] = rows[4]
    rows[33] = rows[0]
    for i in range(25, 34):
        rows.setdefault(i, (0.0,) * 7)
    for i in range(25, 34):
        if i not in (26, 27, 28, 29, 33):
            rows[i] = (0.0,) * 7
    restored = bench_clearance.write_mounts(buf, rows)
    if report is not None:
        report["restored_mounts"] = restored
    dst = struct.unpack_from("<Q", buf, main + 0x98)[0]
    if not (0 < dst <= len(buf) - 312):
        raise ValueError("Missing GT7 driver block")
    detail = car["detail"]
    pose = _control_pose(car, model_code)
    controls = list(detail["controls"])
    second = list(detail["second_seat"])
    if len(pose) != 26 or len(controls) != 23 or len(second) != 3:
        raise ValueError("Incomplete GT4 cockpit detail")
    adj = GT4_DRIVER_POSE_ADJUSTMENTS.get(model_code or "")
    if adj:
        fx, fy, fz = adj["feet_delta"]
        pose[7] += fx; pose[8] += fy; pose[9] += fz
        pose[10] += fx; pose[11] += fy; pose[12] += fz
        hx, hy, hz = adj["hip_delta"]
        pose[13] += hx; pose[14] += hy; pose[15] += hz
        second[0] += hx; second[1] += hy; second[2] += hz
        pose[16] = float(adj["pitch_override"])
        rx, ry, rz = adj["hand_rest_delta"]
        pose[19] += rx; pose[20] += ry; pose[21] += rz
        hyd = float(adj["head_y_delta"])
        controls[9] += hyd
        controls[12] += hyd
        controls[15] += hyd
    if high_open_layout(axles) and body_triangles is not None:
        fit = bench_clearance.fit(body_triangles, pose)
        # The seat and hand-rest anchors move with the pelvis. The tiller
        # and footboard are attached to the chassis.
        pose[15] -= fit["shift"]
        pose[21] -= fit["shift"]
        second[2] -= fit["shift"]
        if report is not None:
            report["backrest"] = fit
    old_hip = np.array(struct.unpack_from("<3f", buf, dst + 0x34))
    new_hip = np.array(pose[13:16])
    delta = new_hip - old_hip
    struct.pack_into("<26f", buf, dst, *pose)
    struct.pack_into("<23f", buf, dst + 104, *controls)
    struct.pack_into("<3f", buf, dst + 196, *second)
    def translate(off):
        xyz = np.array(struct.unpack_from("<3f", buf, off))
        struct.pack_into("<3f", buf, off, *(xyz + delta))
    for off in (dst + 0x120, dst + 0x12C):
        translate(off)
    is_carriage = high_open_layout(axles)
    lo = [float(x) for x in bounds[:3]]
    hi = [float(x) for x in bounds[3:]]
    cx = (lo[0] + hi[0]) * 0.5
    h = max(0.2, hi[1] - lo[1])
    if is_carriage:
        # Center the bench-seat box strictly inside BODY_BB instead of copying
        # the donor jeep's off-center SEAT_BB (which protruded 53 cm on Daimler).
        half_w = min(0.42, (hi[0] - lo[0]) * 0.35)
        seat_lo = [cx - half_w, max(lo[1] + 0.10, float(new_hip[1]) - 0.16), max(lo[2] + 0.25, float(new_hip[2]) - 0.24)]
        seat_hi = [cx + half_w, min(hi[1] - 0.02, float(new_hip[1]) + 0.34), min(hi[2] - 0.25, float(new_hip[2]) + 0.30)]
        if not car5_cameras.write_car5_box(buf, b"SEAT_BB", seat_lo, seat_hi):
            raise ValueError("Missing GT7 SEAT_BB box")
    else:
        def record(name):
            at = buf.index(name + b"\0")
            return buf.index(struct.pack("<Q", at))
        seat = record(b"SEAT_BB")
        if struct.unpack_from("<I", buf, seat + 8)[0] != 8:
            raise ValueError("Unexpected GT7 seat box")
        for i in range(8):
            translate(seat + 12 + 12 * i)
    frame = None
    if is_carriage and pose[4] >= .9:
        frame = bench_clearance.tiller_frame(pose, lo, hi)
        if report is not None:
            report["tiller_bounds"] = [x.tolist() for x in frame]
    target = np.mean(frame, axis=0) if frame is not None else pose[:3]
    car5_cameras.retarget_car5_boxes_and_cameras(
        buf,
        bbox_min=bounds[:3],
        bbox_max=bounds[3:],
        donor_hip=old_hip,
        source_hip=new_hip,
        is_open_top=is_carriage,
        bench_view=(target, controls[9]) if is_carriage else None,
    )
    def write_box(name, low, high):
        if not car5_cameras.write_car5_box(buf, name, low, high):
            raise ValueError(f"Missing GT7 box {name!r}")
    center = np.array(pose[:3], dtype=float)
    axis = np.array(pose[3:6], dtype=float)
    length = np.linalg.norm(axis)
    if not 0.5 < length < 1.5 or not 0.02 < pose[6] < 0.5:
        raise ValueError("Unsupported GT4 steering pose")
    axis = axis / length
    extent = pose[6] * np.sqrt(np.maximum(0.0, 1.0 - axis ** 2))
    if is_carriage:
        # A horizontal tiller projects to an almost flat disc. Include a
        # finite axial span for the control handle in the framing volume.
        extent = np.maximum(extent, np.abs(axis) * pose[6] * 0.10)
        extent = np.minimum(extent, np.minimum(center - lo, hi - center))
    write_box(b"STEERING_BB", *(frame if frame is not None else (center - extent, center + extent)))

    front_lamps, rear_lamps = _car4_lamp_groups(car.get("lamps"))
    def _lamp_box(items, pad: float, *, fallback):
        if not items:
            return fallback
        pts = np.asarray([l.get("point", l["position"]) for l in items], dtype=float)
        return tuple((pts.min(axis=0) - pad).tolist()), tuple((pts.max(axis=0) + pad).tolist())
    front_fb = ((cx - 0.18, lo[1] + 0.40 * h, lo[2] - 0.02),
                (cx + 0.18, lo[1] + 0.60 * h, lo[2] + 0.14))
    rear_fb = ((cx - 0.28, lo[1] + 0.42 * h, hi[2] - 0.22),
               (cx + 0.28, lo[1] + 0.68 * h, hi[2] + 0.02))
    f_left = [l for l in front_lamps if float(l["position"][0]) < 0]
    f_right = [l for l in front_lamps if float(l["position"][0]) > 0]
    r_left = [l for l in rear_lamps if float(l["position"][0]) < 0]
    r_right = [l for l in rear_lamps if float(l["position"][0]) > 0]
    write_box(b"HEAD_BB", *_lamp_box(front_lamps, 0.06, fallback=front_fb))
    write_box(b"L_HEADLIGHT", *_lamp_box(f_left or front_lamps, 0.06, fallback=front_fb))
    write_box(b"R_HEADLIGHT", *_lamp_box(f_right or front_lamps, 0.06, fallback=front_fb))
    write_box(b"TAIL_BB", *_lamp_box(rear_lamps, 0.05, fallback=rear_fb))
    write_box(b"L_TAILLIGHT", *_lamp_box(r_left or rear_lamps, 0.05, fallback=rear_fb))
    write_box(b"R_TAILLIGHT", *_lamp_box(r_right or rear_lamps, 0.05, fallback=rear_fb))
    if is_carriage:
        if body_triangles is not None:
            for name, groups in (('replay', ('interior_replay', 'music_replay')),
                                 ('driver', ('interior_driver',))):
                sweep = bench_clearance.clear_sweep(buf, body_triangles, hi[1], groups)
                if report is not None and (name == 'replay' or sweep['blocked']):
                    report[name] = sweep
        check = car5_cameras.verify_car5_cameras(buf, is_open_top=True, bench_view=True)
        if not check['ok']:
            raise ValueError(f"Invalid carriage views: {check['issues']}")
    return bytes(buf)


def compile_tier(root: Path, physics: dict, tier: str, runtime: dict, output: Path, *,
                 info_runtime: dict | None = None, allow_unaudited_body: bool = False,
                 model_tool: Path | None = None) -> dict:
    """Assemble and compile one GT4 tier into loose GT7 resources.

    ``runtime`` supplies an audited body and the wheel template. The independent
    ``info_runtime`` provides the CAR5 layout. For multi-colour Pat0 archives,
    ``model_tool`` must match the decoder recorded at inspection time.
    """
    from modkit.frontends.gt4.assembly import verified_input
    from modkit.frontends.gt4.car4 import read_car4
    manifest, _, _ = verified_input(root)
    if tier not in ("menu", "lod"):
        raise ValueError("Only menu/lod GT4 tiers are compiled")
    output.mkdir(parents=True, exist_ok=True)
    body_glb, rim_glb, tire_glb = output / "body.glb", output / "rims.glb", output / "tires.glb"
    assembly = Assembly(root, physics, tier).build(body_glb, rim_path=rim_glb, lift_body=False)
    source = (root / "source/car" / tier / physics["model_code"]).read_bytes()
    car = read_car4(source)
    body_suffix = "hq/body" if tier == "menu" else "race/body"
    wheel_suffix = "hq/wheel" if tier == "menu" else "race/wheel"
    light_shapes = None
    tail_geometry = None
    donor_profile = runtime.get("donor_profile")
    if donor_profile is not None and donor_profile.get("name") != "legacy_787b" and not allow_unaudited_body:
        from modkit.targets.gt7 import donor_profiles
        if donor_profile.get("name") not in donor_profiles.BODY_REBUILD_AUDITED:
            raise ValueError(
                f"GT4 body donor {donor_profile.get('name')!r} has unaudited material/FVF roles; "
                "compile the body on legacy_787b and pass info_runtime for donor-matched CAR5 info"
            )
    if physics["model_code"] == "dmlr0001":
        light_shapes = {5}
        if tier == "lod":
            tail_geometry = _extract_daimler_rear_tail_geometry(root, physics, tier)
    from modkit.frontends.gt4.paint import load_variants
    variants = load_variants(root, manifest, physics["model_code"], model_tool)
    body, bstats = compile_body_model(
        runtime[body_suffix], body_glb, body_suffix,
        f"{root.name}/{tier}/{body_suffix}", assembly["axles"],
        lamps=car.get("lamps"), light_shapes=light_shapes, tail_geometry=tail_geometry,
        donor_profile=donor_profile, variants=variants,
    )
    if high_open_layout(assembly["axles"]):
        pose = _control_pose(car, physics["model_code"])
        if pose[4] >= .9 and donor_profile and donor_profile["name"] != "legacy_787b":
            body = bench_clearance.bind_tiller(body, pose)
            bstats["tiller_binding"] = True
    axles = stock_import.gt4_wheel_specs_from_physics(physics)
    bead_offset_mm = tuple(float(stock_import.gt4_wheel_bead_mm(r, d)) for r, _, _, d in axles)
    wheel, wstats = compile_wheel_model(runtime[wheel_suffix], rim_glb, tire_glb,
                                        assembly["mounts"], wheel_suffix,
                                        f"{root.name}/{tier}/{wheel_suffix}",
                                        open_wheels=high_open_layout(assembly["axles"]),
                                        bead_offset_mm=bead_offset_mm)
    (output / "body.mdl4").write_bytes(body)
    (output / "wheel.mdl4").write_bytes(wheel)
    result = dict(tier=tier, layout=assembly["layout"], assembly=assembly,
                  body=dict(stats=bstats, sha256=__import__("hashlib").sha256(body).hexdigest()),
                  wheel=dict(stats=wstats, sha256=__import__("hashlib").sha256(wheel).hexdigest()))
    if tier == "menu":
        low, high = glb_bounds((body_glb, rim_glb, tire_glb))
        body_low, body_high = glb_bounds((body_glb,))
        bounds = [low[0], body_low[1], low[2], high[0], body_high[1], high[2]]
        info_template = (info_runtime or runtime)["info"]
        triangles = None
        if high_open_layout(assembly["axles"]):
            doc, blob = _read_glb(body_glb)
            triangles = np.concatenate([
                compiler._read_accessor(doc, blob, pr["attributes"]["POSITION"])[
                    compiler._read_accessor(doc, blob, pr["indices"]).reshape(-1, 3)]
                for mesh in doc["meshes"] for pr in mesh["primitives"]])
        result["view_report"] = {}
        info = build_car5_info(info_template, car, bounds, assembly["axles"],
                               model_code=physics["model_code"], body_triangles=triangles,
                               report=result["view_report"])
        if result["view_report"].get("backrest", {}).get("status") == "measured":
            bench_clearance.verify_pose(info, gt7_mdl4.parse_mdl4(body))
        if bstats.get("tiller_binding"):
            bench_clearance.verify_tiller(info, gt7_mdl4.parse_mdl4(body))
        (output / "info").write_bytes(info)
        if high_open_layout(assembly["axles"]):
            result["bench_view"] = True
        result.update(bounds=bounds, info_sha256=__import__("hashlib").sha256(info).hexdigest())
    return result
