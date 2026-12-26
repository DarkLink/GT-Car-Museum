# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Extensible GT7 donor archetype registry and semantic MDL4/CAR5 auto-discovery.

New archetypes can be added to ``DONOR_ARCHETYPES`` (or passed explicitly to
``runtime_pack.prepare_multi``) without hardcoding per-donor mesh or texture
slot tables in the compiler.
"""

from __future__ import annotations

import struct

from modkit.formats.gt7 import mdl4 as gt7_mdl4
from modkit.formats.gt7 import txs3


DONOR_ARCHETYPES: dict[str, dict] = {
    "legacy_787b": {
        "vfs_dir": "car/0001/0102",
        "kind": "compat_race",
        "open_top": False,
        "has_reverse": False,
    },
    "street_universal": {
        "vfs_dir": "car/0007/0033",
        "kind": "street",
        "open_top": False,
        "has_reverse": True,
    },
    "race_general": {
        "vfs_dir": "car/0228/0019",
        "kind": "race",
        "open_top": False,
        "has_reverse": True,
    },
    "open_roadster": {
        "vfs_dir": "car/0001/0118",
        "kind": "open_street",
        "open_top": True,
        "has_reverse": True,
    },
    "open_vintage": {
        "vfs_dir": "car/0095/0001",
        "kind": "open_vintage",
        "open_top": True,
        "has_reverse": False,
    },
    "open_kart": {
        "vfs_dir": "car/0188/0031",
        "kind": "kart",
        "open_top": True,
        "has_reverse": False,
    },
    "open_formula": {
        "vfs_dir": "car/0188/0040",
        "kind": "formula",
        "open_top": True,
        "has_reverse": False,
    },
}


def _read_cstr(raw: bytes, off: int) -> str:
    if not (0 < off < len(raw)):
        return ""
    end = raw.find(b"\x00", off)
    if end < 0:
        end = len(raw)
    return bytes(raw[off:end]).decode("ascii", errors="replace")


def _inline_bc7_candidates(mdl, sep_imgs: set[int], *, srgb: bool) -> list[int]:
    """Return TXS3 descriptor indices backed by inline BC7 ``ct_`` image entries."""
    out = []
    for tid, desc in enumerate(mdl.txs3.descs):
        if desc.dfmt != txs3.DFMT_BC7 or bool(desc.is_srgb) != bool(srgb):
            continue
        if not desc.name.startswith("ct_"):
            continue
        img_idx = desc.img_idx
        if img_idx in sep_imgs or img_idx >= len(mdl.txs3.img_entries):
            continue
        if mdl.txs3.img_entries[img_idx][0] == 0:
            continue
        out.append(tid)
    return out


def _pick_shadow_plane(raw: bytes, mdl, sep_imgs: set[int]) -> dict:
    if "GTBE_SHADOW_PLANE" not in mdl.models:
        raise ValueError("Donor MDL4 missing GTBE_SHADOW_PLANE program")
    calls = mdl.walk_model_vm("GTBE_SHADOW_PLANE")
    if not calls:
        raise ValueError("Donor MDL4 GTBE_SHADOW_PLANE has no draw calls")
    mi = calls[0].mesh_idx
    rm, _ = mdl.resolve_mesh_material(mi)
    mats_hdr = struct.unpack_from("<Q", raw, 0x100)[0]
    p_mats = struct.unpack_from("<Q", raw, mats_hdr + 72)[0]
    table = struct.unpack_from("<Q", raw, p_mats + rm * 48 + 16)[0]
    orig_tid = int(struct.unpack_from("<I", raw, table)[0])
    p3 = struct.unpack_from("<Q", raw, mdl._mesh_tbl + mi * 128 + 112)[0]
    nv, _, ni, _, size, _ = struct.unpack_from("<6I", raw, p3)
    if (nv, ni, size) != (4, 6, 80):
        raise ValueError(f"Unexpected donor shadow plane layout at slot {mi}: {(nv, ni, size)}")
    lin_slots = _inline_bc7_candidates(mdl, sep_imgs, srgb=False)
    if not lin_slots:
        raise ValueError("Donor MDL4 has no inline linear BC7 texture slot for ground shadow")
    ground_slot = 8 if 8 in lin_slots else lin_slots[0]
    return {
        "shadow_plane_slot": int(mi),
        "shadow_orig_tid": orig_tid,
        "ground_tex_slot": int(ground_slot),
    }


def _combined0_uniform(raw: bytes, mdl, p_mats: int, rm: int) -> tuple[float, float, float] | None:
    """Read the first three material-uniform floats for a combined0 candidate."""
    dws = struct.unpack_from("<12I", raw, p_mats + rm * 48)
    tc = (dws[3] >> 16) & 0xFF
    uptr = dws[6]
    if not uptr:
        return None
    uoff = uptr + tc * 32
    if uoff + 12 > len(raw):
        return None
    try:
        return tuple(float(v) for v in struct.unpack_from("<3f", raw, uoff))  # type: ignore[return-value]
    except struct.error:
        return None


def _pick_combined0(raw: bytes, mdl, sep_imgs: set[int], *, hq: bool) -> dict:
    mats_hdr = struct.unpack_from("<Q", raw, 0x100)[0]
    p_mats = struct.unpack_from("<Q", raw, mats_hdr + 72)[0]
    preferred_layout = 0x65 if hq else 0x35
    preferred_mesh = 135 if hq else 79
    preferred_diff = 60 if hq else 37
    try:
        body_slots = {int(c.mesh_idx) for c in mdl.walk_model_vm("GTBE_BODY")} if "GTBE_BODY" in mdl.models else set()
    except Exception:
        body_slots = set()

    def paint_like(uf):
        return bool(
            uf is not None
            and abs(uf[0] - 1.0) <= 0.05
            and 0.25 <= uf[1] <= 0.55
            and abs(uf[2]) <= 0.05
        )

    def exact_paint_like(uf):
        return bool(
            uf is not None
            and abs(uf[0] - 1.0) <= 0.05
            and abs(uf[1] - 0.357) <= 0.03
            and abs(uf[2]) <= 0.05
        )

    def _tid_is_srgb(tid: int) -> bool:
        return 0 <= tid < len(mdl.txs3.descs) and bool(mdl.txs3.descs[tid].is_srgb)

    multi_cands = []
    single_cands = []
    fallback_cands = []
    for mi in range(mdl._mesh_cnt):
        rm, _ = mdl.resolve_mesh_material(mi)
        fvf_idx = struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 8)[0]
        fvf = mdl.fvfs[fvf_idx]
        attrs = {a.name for a in fvf.attrs}
        if "map1map2" not in attrs and "map1" not in attrs:
            continue
        p3 = struct.unpack_from("<Q", raw, mdl._mesh_tbl + mi * 128 + 112)[0]
        if p3 == 0 or struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 32)[0]:
            continue
        src_off = p_mats + rm * 48
        layout, flags2 = struct.unpack_from("<II", raw, src_off + 8)
        table = struct.unpack_from("<Q", raw, src_off + 16)[0]
        tc = (flags2 >> 16) & 0xFF
        if tc == 0 or tc > 4 or table == 0 or table + tc * 4 > len(raw):
            continue
        tids = struct.unpack_from(f"<{tc}i", raw, table)
        uf = _combined0_uniform(raw, mdl, p_mats, rm)
        if "map1map2" in attrs and tc == 3 and flags2 == 0x01030000 and tids[0] == -1 and tids[1] == -1 and tids[2] >= 0:
            multi_cands.append({
                "mesh": mi, "tex_off": 8, "tid": int(tids[2]), "layout": int(layout),
                "flags2": int(flags2), "uniform": uf, "paint_like": paint_like(uf),
                "exact_paint_like": exact_paint_like(uf), "is_srgb": _tid_is_srgb(int(tids[2])),
                "in_body": mi in body_slots, "map_attr": "map1map2", "tc": 3,
            })
            continue
        if "map1" in attrs and "map1map2" not in attrs:
            # Single-texture map1 paint shaders (e.g. race_general HQ rm121 / race rm41).
            # Only accept when the uniform is paint-like, the texture is sRGB albedo,
            # and there is exactly one texture binding.
            positives = [i for i, t in enumerate(tids) if t >= 0]
            if len(positives) == 1 and tids[positives[0]] >= 0 and paint_like(uf) and _tid_is_srgb(int(tids[positives[0]])):
                ti = positives[0]
                single_cands.append({
                    "mesh": mi, "tex_off": ti * 4, "tid": int(tids[ti]), "layout": int(layout),
                    "flags2": int(flags2), "uniform": uf, "paint_like": True,
                    "exact_paint_like": exact_paint_like(uf), "is_srgb": True,
                    "in_body": mi in body_slots, "map_attr": "map1", "tc": int(tc),
                })
                continue
        for ti, tid in enumerate(tids):
            if tid >= 0:
                fallback_cands.append({
                    "mesh": mi, "tex_off": ti * 4, "tid": int(tid), "layout": int(layout),
                    "flags2": int(flags2), "uniform": uf, "paint_like": False,
                    "exact_paint_like": False, "is_srgb": _tid_is_srgb(int(tid)),
                    "in_body": mi in body_slots, "map_attr": "map1map2" if "map1map2" in attrs else "map1",
                    "tc": int(tc),
                })
                break

    chosen = None
    for cand in multi_cands:
        if cand["mesh"] == preferred_mesh and cand["layout"] == preferred_layout:
            chosen = cand
            break
    if chosen is None:
        # Prefer exact metallic/roughness (1.0, ~0.357, 0.0) sRGB paint shaders
        # live in GTBE_BODY; this keeps 787B/m4_14 on multi-UV combined0 while
        # routing race_general HQ to single-texture rm=121 (lay=0x69, map1)
        # instead of non-standard rm=122 (0.467 roughness, livery (-1,-1)).
        pools = [
            [c for c in multi_cands if c["exact_paint_like"] and c["in_body"] and c["is_srgb"]],
            [c for c in single_cands if c["exact_paint_like"] and c["in_body"]],
            [c for c in multi_cands if c["exact_paint_like"] and c["in_body"]],
            [c for c in multi_cands if c["paint_like"] and c["in_body"] and c["is_srgb"]],
            [c for c in single_cands if c["in_body"]],
            [c for c in multi_cands if c["paint_like"] and c["in_body"]],
            [c for c in multi_cands if c["exact_paint_like"]],
            single_cands,
            [c for c in multi_cands if c["paint_like"]],
            multi_cands,
        ]
        for pool in pools:
            if pool:
                chosen = pool[0]
                break
    if chosen is None and fallback_cands:
        chosen = fallback_cands[0]
    if chosen is None:
        raise ValueError("Donor MDL4 has no compatible exterior paint material")

    srgb_slots = _inline_bc7_candidates(mdl, sep_imgs, srgb=True)
    if srgb_slots:
        diff_slot = preferred_diff if preferred_diff in srgb_slots else srgb_slots[0]
        diff_is_srgb = True
    else:
        # Some donors (e.g. m4_14) carry only linear ct_ inline BC7 slots; pick
        # the largest inline non-shadow linear slot and toggle its sRGB flag on bind.
        lin_slots = _inline_bc7_candidates(mdl, sep_imgs, srgb=False)
        if not lin_slots:
            raise ValueError("Donor MDL4 has no inline BC7 slot for diffuse atlas")
        # Prefer a slot with largest existing payload (avoiding tiny 1 KB stubs).
        lin_slots.sort(key=lambda t: mdl.txs3.img_entries[mdl.txs3.descs[t].img_idx][1], reverse=True)
        diff_slot = lin_slots[0]
        diff_is_srgb = False

    return {
        "combined0": {
            "source_mesh": int(chosen["mesh"]),
            "sampler_tex_offset": int(chosen["tex_off"]),
            "old_tid": int(chosen["tid"]),
            "layout": int(chosen["layout"]),
            "flags2": int(chosen["flags2"]),
            "uniform": list(chosen["uniform"]) if chosen["uniform"] is not None else None,
            "paint_like": bool(chosen["paint_like"]),
            "in_body": bool(chosen["in_body"]),
            "map_attr": chosen["map_attr"],
            "tc": int(chosen["tc"]),
        },
        "diffuse_tex_slot": int(diff_slot),
        "diffuse_slot_is_srgb": bool(diff_is_srgb),
    }


def normal_case_map(raw: bytes) -> dict[int, int]:
    """Map each named CAR/MDL4 switch variable to its NORMAL / default choice index."""
    if raw[:4] != b"4LDM" or len(raw) < 0x1C0:
        return {}
    pool = struct.unpack_from("<Q", raw, 0xC8)[0]
    n_sw = struct.unpack_from("<I", raw, 0x88)[0]
    p_sw = struct.unpack_from("<Q", raw, 0x1B8)[0]
    cpu_sz = struct.unpack_from("<I", raw, 8)[0]
    if not (pool and p_sw and p_sw < cpu_sz and n_sw < 64):
        return {}
    cmap: dict[int, int] = {}
    for i in range(n_sw):
        _, _, var, cnt, chp = struct.unpack_from("<IIIIQ", raw, p_sw + 24 * i)
        if not (0 < chp <= len(raw) - cnt * 4):
            continue
        choices = [_read_cstr(raw, pool + struct.unpack_from("<I", raw, chp + 4 * k)[0]) for k in range(cnt)]
        if "NORMAL" in choices:
            cmap[int(var)] = choices.index("NORMAL")
        elif "normal" in choices:
            cmap[int(var)] = choices.index("normal")
        elif "GT_BRAKE_OFF" in choices:
            cmap[int(var)] = choices.index("GT_BRAKE_OFF")
        else:
            cmap[int(var)] = 0
    return cmap


def _is_ordinary_inline(raw: bytes, mdl, mi: int) -> bool:
    if mi < 0 or mi >= mdl._mesh_cnt or mi in mdl.mesh_sep:
        return False
    base = mdl._mesh_tbl + mi * 128
    p3 = struct.unpack_from("<Q", raw, base + 112)[0]
    if p3 == 0:
        return False
    if struct.unpack_from("<I", raw, base + 32)[0] or struct.unpack_from("<I", raw, p3 + 12)[0]:
        return False
    return True


def _body_vm_cmd_map(raw: bytes, mdl) -> dict[int, int]:
    """Map each mesh_idx referenced by a 0x3b draw in GTBE_BODY to its first cmd_id."""
    if "GTBE_BODY" not in mdl.models:
        return {}
    v0, v1 = mdl.model_vm_ranges[mdl.models["GTBE_BODY"]]
    vm = raw[v0:v1]
    out: dict[int, int] = {}
    # Walk under normal case map for lod=0 and lod=1, then fill any remaining direct 0x3b.
    cmap = normal_case_map(raw)
    lod_cnt = struct.unpack_from("<H", vm, 2)[0] if len(vm) >= 4 and vm[1] == 0x55 else 0
    for lod_val in (0, 1):
        try:
            calls = mdl.walk_model_vm("GTBE_BODY", cmap, lod_map=dict.fromkeys(range(lod_cnt), lod_val), require_end=True)
            for c in calls:
                out.setdefault(int(c.mesh_idx), int(c.mat_idx))
        except ValueError:
            pass
    return out


def _unconditional_body_slots(raw: bytes, mdl, shadow_slot: int) -> list[int]:
    """Return ordinary inline slots drawn unconditionally in GTBE_BODY at lod=0 and lod=1."""
    if "GTBE_BODY" not in mdl.models:
        return []
    v0, v1 = mdl.model_vm_ranges[mdl.models["GTBE_BODY"]]
    lod_cnt = struct.unpack_from("<H", raw, v0 + 2)[0] if v1 - v0 >= 4 and raw[v0 + 1] == 0x55 else 0
    cmap = normal_case_map(raw)
    try:
        c0 = mdl.walk_model_vm("GTBE_BODY", cmap, lod_map=dict.fromkeys(range(lod_cnt), 0), require_end=True)
        c1 = mdl.walk_model_vm("GTBE_BODY", cmap, lod_map=dict.fromkeys(range(lod_cnt), 1), require_end=True)
        cz = mdl.walk_model_vm("GTBE_BODY", {}, lod_map=dict.fromkeys(range(lod_cnt), 0), require_end=True)
    except ValueError:
        c0 = mdl.walk_model_vm("GTBE_BODY", cmap)
        c1 = c0
        cz = c0
    s1 = {c.mesh_idx for c in c1}
    sz = {c.mesh_idx for c in cz}
    seen: set[int] = set()
    out: list[int] = []
    for c in c0:
        mi = int(c.mesh_idx)
        if mi in seen or mi == shadow_slot or mi not in s1 or mi not in sz:
            continue
        if not _is_ordinary_inline(raw, mdl, mi):
            continue
        rm, _ = mdl.resolve_mesh_material(mi)
        if getattr(mdl.materials[rm], "light_channel", None):
            continue
        seen.add(mi)
        out.append(mi)
    if not out:
        for c in c0:
            mi = int(c.mesh_idx)
            if mi in seen or mi == shadow_slot or not _is_ordinary_inline(raw, mdl, mi):
                continue
            rm, _ = mdl.resolve_mesh_material(mi)
            if getattr(mdl.materials[rm], "light_channel", None):
                continue
            seen.add(mi)
            out.append(mi)
    return out


def _pick_paint_slot(raw: bytes, mdl, shadow_slot: int, *, hq: bool, unconditional: list[int] | None = None) -> int:
    preferred = 136 if hq else 105
    uncond = list(unconditional or _unconditional_body_slots(raw, mdl, shadow_slot))

    def _valid_triangle_slot(mi: int) -> bool:
        if mi == shadow_slot or not _is_ordinary_inline(raw, mdl, mi):
            return False
        rm, _ = mdl.resolve_mesh_material(mi)
        if getattr(mdl.materials[rm], "light_channel", None):
            return False
        return True

    if preferred in uncond and _valid_triangle_slot(preferred):
        return int(preferred)
    for mi in uncond:
        if _valid_triangle_slot(mi):
            return int(mi)
    for mi in range(mdl._mesh_cnt):
        if _valid_triangle_slot(mi):
            return int(mi)
    raise ValueError("Donor MDL4 has no ordinary triangle slot for body paint")


def _discover_light_channels(raw: bytes, mdl, body_vm_cmds: dict[int, int] | None = None) -> dict:
    from modkit.targets.gt7 import source_lights

    ms = struct.unpack_from("<Q", raw, 0x100)[0]
    p_mats = struct.unpack_from("<Q", raw, ms + 0x48)[0]
    layouts = struct.unpack_from("<Q", raw, ms + 0x50)[0]

    p150 = struct.unpack_from("<Q", raw, 0x150)[0]
    p150_channels = []
    rm_to_p150: dict[int, set[str]] = {}
    if p150 and p150 + 16 <= len(raw):
        cnt = struct.unpack_from("<H", raw, p150)[0]
        arr = struct.unpack_from("<Q", raw, p150 + 8)[0]
        for i in range(cnt):
            name_ptr, _, sz, _, tp = struct.unpack_from("<QHHIQ", raw, arr + 32 * i)
            nm = _read_cstr(raw, name_ptr)
            if nm and not nm.startswith(("paint", "decal", "flake", "glint", "pattern", "use", "dlayer", "sph_", "key")):
                p150_channels.append(nm)
            if nm in ("basicLight", "basicLight2", "basicTail"):
                for j in range(sz):
                    rm_j = int(struct.unpack_from("<H", raw, tp + 16 * j)[0])
                    rm_to_p150.setdefault(rm_j, set()).add(nm)

    pool = struct.unpack_from("<Q", raw, 0xC8)[0]
    n_out = struct.unpack_from("<I", raw, 0x4C)[0]
    p_out = struct.unpack_from("<Q", raw, 0x130)[0]
    vm_outputs = []
    if pool and p_out and p_out + 8 * n_out <= len(raw):
        for i in range(n_out):
            off = struct.unpack_from("<I", raw, p_out + 8 * i)[0]
            nm = _read_cstr(raw, pool + off)
            if nm and not nm.startswith("wiper"):
                vm_outputs.append(nm)

    n_sw = struct.unpack_from("<I", raw, 0x88)[0]
    p_sw = struct.unpack_from("<Q", raw, 0x1B8)[0]
    cpu_sz = struct.unpack_from("<I", raw, 8)[0]
    named_switches = {}
    if p_sw and p_sw < cpu_sz and n_sw < 64:
        for i in range(n_sw):
            no, _, var, cnt, _ = struct.unpack_from("<IIIIQ", raw, p_sw + 24 * i)
            nm = _read_cstr(raw, pool + no)
            if nm:
                named_switches[nm] = [int(var), int(cnt)]

    light_meshes: dict[str, list[dict]] = {}
    for mi in range(mdl._mesh_cnt):
        rm, _ = mdl.resolve_mesh_material(mi)
        ch = getattr(mdl.materials[rm], "light_channel", None)
        if ch:
            light_meshes.setdefault(ch, []).append({
                "mesh": int(mi),
                "material": int(rm),
                "tex_ids": [int(t) for t in mdl.materials[rm].tex_ids],
            })

    try:
        light_var = int(source_lights.light_register(raw))
    except Exception:
        light_var = None

    def _pick_bulb_channel(ch_name: str) -> dict | None:
        in_body = set(body_vm_cmds or ())
        # Prefer an ordinary inline untextured mesh directly driven by ch_name in GTBE_BODY.
        cands = []
        for mi in range(mdl._mesh_cnt):
            if not _is_ordinary_inline(raw, mdl, mi):
                continue
            rm, _ = mdl.resolve_mesh_material(mi)
            if _is_subdiv_template(raw, mdl, p_mats, layouts, rm, mi):
                continue
            if ch_name in rm_to_p150.get(rm, ()) and not mdl.materials[rm].tex_ids:
                fvf = mdl.fvfs[struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 8)[0]]
                an = [a.name for a in fvf.attrs]
                cands.append((0 if mi in in_body else 1, mi, rm, "lightIdxs" in an, "R1" in an))
        if cands:
            cands.sort()
            _, mi, rm, has_li, has_r1 = cands[0]
            return {
                "mesh": int(mi),
                "material": int(rm),
                "has_light_idxs": has_li,
                "has_r1": has_r1,
                "needs_borrow": False,
            }
        # Otherwise find any untextured material driven by ch_name so a free slot can borrow it.
        for rm, chs in sorted(rm_to_p150.items()):
            if ch_name in chs and rm < len(mdl.materials) and not mdl.materials[rm].tex_ids:
                # Find any non-subdiv mesh referencing rm to grab its FVF layout.
                ref_mi = next(
                    (mi for mi in range(mdl._mesh_cnt)
                     if mdl.resolve_mesh_material(mi)[0] == rm
                     and not _is_subdiv_template(raw, mdl, p_mats, layouts, rm, mi)),
                    None,
                )
                if ref_mi is not None:
                    fvf = mdl.fvfs[struct.unpack_from("<I", raw, mdl._mesh_tbl + ref_mi * 128 + 8)[0]]
                    an = [a.name for a in fvf.attrs]
                    return {
                        "mesh": int(ref_mi),
                        "material": int(rm),
                        "has_light_idxs": "lightIdxs" in an,
                        "has_r1": "R1" in an,
                        "needs_borrow": True,
                    }
        return None

    basic_light = _pick_bulb_channel("basicLight")
    basic_light2 = _pick_bulb_channel("basicLight2")
    brake_info = named_switches.get("BRAKE")
    brake_var = int(brake_info[0]) if brake_info else None

    p178 = struct.unpack_from("<Q", raw, 0x178)[0]
    has_p178 = bool(p178 and p178 + 0x90 <= len(raw))
    return {
        "p150_channels": sorted(p150_channels),
        "vm_outputs": sorted(vm_outputs),
        "named_switches": named_switches,
        "light_meshes": light_meshes,
        "has_p178": has_p178,
        "has_reverse": ("reverseLight" in vm_outputs or "reverseSpotlight" in vm_outputs),
        "has_blinker": ("blinker" in light_meshes or "leftBlinker" in p150_channels or "rightBlinker" in p150_channels),
        "light_var": light_var,
        "brake_var": brake_var,
        "basic_light": basic_light,
        "basic_light2": basic_light2,
    }


def _pick_basic_tail_pair(raw: bytes, mdl, *, hq: bool) -> list[int]:
    if hq:
        return []
    cands = []
    for mi in range(mdl._mesh_cnt):
        if not _is_ordinary_inline(raw, mdl, mi):
            continue
        rm, _ = mdl.resolve_mesh_material(mi)
        mat = mdl.materials[rm]
        if getattr(mat, "light_channel", None) != "taillight" or len(mat.tex_ids) != 1:
            continue
        fvf_idx = struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 8)[0]
        fvf = mdl.fvfs[fvf_idx]
        if any(a.name == "R1" and a.dtype == 7 and a.count == 1 for a in fvf.attrs):
            p3 = struct.unpack_from("<Q", raw, mdl._mesh_tbl + mi * 128 + 112)[0]
            if p3 and struct.unpack_from("<I", raw, p3)[0] > 0:
                cands.append((mi, fvf.stride1))
    if not cands:
        return []
    # Prefer stride-28 (no tangent1) for far/primary, or first two available.
    cands.sort(key=lambda x: (x[1] != 28, x[0]))
    if len(cands) >= 2:
        return [int(cands[1][0]), int(cands[0][0])]
    return [int(cands[0][0])]


def _pick_basic_tail_slot(raw: bytes, mdl, *, hq: bool) -> int | None:
    pair = _pick_basic_tail_pair(raw, mdl, hq=hq)
    return pair[-1] if pair else None


def _pick_surface_slots(raw: bytes, mdl, sep_imgs: set[int], diff_slot: int, ground_slot: int,
                        shadow_slot: int, comb_rm: int, *, hq: bool) -> dict:
    ms = struct.unpack_from("<Q", raw, 0x100)[0]
    p_mats = struct.unpack_from("<Q", raw, ms + 72)[0]
    p_lay = struct.unpack_from("<Q", raw, ms + 80)[0]

    # lens_ref: ordinary transparent mesh with >=2 samplers all 0xffffffff
    lens_ref = None
    for mi in range(mdl._mesh_cnt):
        if not _is_ordinary_inline(raw, mdl, mi):
            continue
        rm, _ = mdl.resolve_mesh_material(mi)
        tids = mdl.materials[rm].tex_ids
        if len(tids) >= 2 and all(t == 0xFFFFFFFF for t in tids):
            fvf = mdl.fvfs[struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 8)[0]]
            if any(a.name == "normal" for a in fvf.attrs):
                lens_ref = int(mi)
                break

    # cabin_ref: HQ 1-tex R1+OSH_NEXT+SSH_Y; Race 1-tex R1 non-light
    cabin_ref = None
    for mi in range(mdl._mesh_cnt):
        if not _is_ordinary_inline(raw, mdl, mi):
            continue
        rm, _ = mdl.resolve_mesh_material(mi)
        mat = mdl.materials[rm]
        if len(mat.tex_ids) != 1 or mat.tex_ids[0] == 0xFFFFFFFF or getattr(mat, "light_channel", None):
            continue
        fvf = mdl.fvfs[struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 8)[0]]
        an = {a.name for a in fvf.attrs}
        if hq and {"R1", "OSH_NEXT", "SSH_Y"} <= an:
            cabin_ref = int(mi)
            break
        if (not hq) and ("R1" in an) and ("map1" in an):
            cabin_ref = int(mi)
            break

    # weave_ref: distinct combined0 (-1,-1,tid) material (rm != comb_rm)
    weave_ref = None
    for mi in range(mdl._mesh_cnt):
        if not _is_ordinary_inline(raw, mdl, mi):
            continue
        fvf = mdl.fvfs[struct.unpack_from("<I", raw, mdl._mesh_tbl + mi * 128 + 8)[0]]
        if not any(a.name == "map1map2" for a in fvf.attrs):
            continue
        rm, _ = mdl.resolve_mesh_material(mi)
        if rm == comb_rm:
            continue
        _, fl2 = struct.unpack_from("<II", raw, p_mats + rm * 48 + 8)
        tbl = struct.unpack_from("<Q", raw, p_mats + rm * 48 + 16)[0]
        t3 = struct.unpack_from("<3i", raw, tbl)
        if fl2 == 0x01030000 and t3[0] == -1 and t3[1] == -1 and t3[2] >= 0:
            weave_ref = {
                "source_mesh": int(mi),
                "sampler_tex_offset": 8,
                "old_tid": int(t3[2]),
            }
            break

    # Reserve distinct inline sRGB BC7 ct_ slots for weave and tail (never colliding with diff/ground).
    srgb_pool = [t for t in _inline_bc7_candidates(mdl, sep_imgs, srgb=True) if t not in (diff_slot, ground_slot)]
    weave_tex_slot = int(srgb_pool[0]) if srgb_pool else None
    tail_tex_slot = int(srgb_pool[1]) if len(srgb_pool) >= 2 else (int(srgb_pool[0]) if srgb_pool else None)

    # factory_paint: discover solid-paint column from t4_tables[1] (preferring row 0 non-black RGB)
    factory_paint = None
    if len(mdl.t4_tables) > 1 and mdl.t4_tables[1].n_rows >= 2:
        t4 = mdl.t4_tables[1]
        for col in range(len(t4.rows[0])):
            rms = [t4.rows[r][col] for r in range(t4.n_rows)]
            if len(set(rms)) < 2:
                continue
            rm0, rm1 = rms[0], rms[1]
            lay = struct.unpack_from("<H", raw, p_mats + 48 * rm0 + 8)[0]
            cap = struct.unpack_from("<H", raw, p_lay + 40 * lay + 8)[0]
            u0 = struct.unpack_from("<Q", raw, p_mats + 48 * rm0 + 24)[0]
            u1 = struct.unpack_from("<Q", raw, p_mats + 48 * rm1 + 24)[0]
            if not (u0 and u1 and cap >= 88):
                continue
            # Prefer a 3-float solid RGB triple >= 128 where row 0 is white/bright and row 1 is black.
            rgb_off = None
            for off in range(128, cap - 8, 4):
                v0 = struct.unpack_from("<3f", raw, u0 + off)
                v1 = struct.unpack_from("<3f", raw, u1 + off)
                if (all(0.3 < x <= 1.05 for x in v0) and v1 == (0.0, 0.0, 0.0)):
                    rgb_off = int(off)
                    break
            if rgb_off is None:
                continue
            factory_paint = {
                "t4_col": int(col),
                "t4_n_rows": int(t4.n_rows),
                "ref_material": int(rm0),
                "ref_layout": int(lay),
                "uniform_size": int(cap),
                "rgb_offset": int(rgb_off),
                "panel_slot": None,
            }
            break

    return {
        "lens_ref": lens_ref,
        "cabin_ref": cabin_ref,
        "weave_ref": weave_ref,
        "weave_tex_slot": weave_tex_slot,
        "tail_tex_slot": tail_tex_slot,
        "factory_paint": factory_paint,
    }


_AUX_PROXY_PROGRAMS = (
    ("shadow_box", "GTBE_SHADOW_BOX", 12),
    ("ss_shadow_box", "GTBE_SS_SHADOW_BOX", 20),
    ("occlusion", "GTBE_OCCLUSION", 12),
    ("occlusion_main", "GTBE_OCCLUSION_MAIN", 12),
)


def _aux_proxy_candidates(raw: bytes, mdl, program: str, stride: int) -> list[dict]:
    """Return drawable bone-free/static candidates for one auxiliary VM program."""
    if program not in mdl.models:
        return []
    out: list[dict] = []
    seen: set[int] = set()
    for call in mdl.walk_model_vm(program):
        mi = int(call.mesh_idx)
        if mi in seen or not (0 <= mi < mdl._mesh_cnt) or mi in getattr(mdl, "mesh_sep", ()):
            continue
        seen.add(mi)
        base = mdl._mesh_tbl + mi * 128
        fvf_idx = struct.unpack_from("<I", raw, base + 8)[0]
        if mdl.fvfs[fvf_idx].stride1 != stride:
            continue
        p3, p4 = struct.unpack_from("<QQ", raw, base + 112)
        if not p3 or not p4 or p4 + 16 > len(raw) or p3 + 40 > len(raw):
            continue
        vs, size, vb, ib = struct.unpack_from("<IIQQ", raw, p3 + 16)
        nv, _, ni = struct.unpack_from("<3I", raw, p3)
        rng = struct.unpack_from("<4I", raw, p4)
        if not (vs and size and vb and ib and nv and ni):
            continue
        if vb + vs > len(raw) or ib + size > len(raw):
            continue
        # Subdivision/patch draws carry a nonzero first range word (e.g. 0x20000
        # on race_general 75/76/77) and cannot be overwritten with a plain list.
        if rng[0] != 0 or rng[1] != 0 or rng[2] != ni or ni * 2 != size:
            continue
        out.append({
            "slot": mi,
            "bone": int(call.bone_slot),
            "stride": int(stride),
            "fvf": int(fvf_idx),
            "vertex_count": int(nv),
            "vertex_bytes": int(vs),
            "index_bytes": int(size),
            "index_count": int(ni),
            "program": program,
        })
    return out


def _discover_aux_proxies(raw: bytes, mdl) -> dict[str, dict | None]:
    """Pick one semantic proxy slot per auxiliary pass, independent of donor IDs.

    The renderer/engine only needs a single static (bone=-1) hull per pass:
    SHADOW_BOX, SS_SHADOW_BOX, OCCLUSION and OCCLUSION_MAIN. Other bone-driven,
    subdivision or small part slots in these programs are retired later.
    """
    roles: dict[str, dict | None] = {}
    for role, program, stride in _AUX_PROXY_PROGRAMS:
        cands = _aux_proxy_candidates(raw, mdl, program, stride)
        free = [c for c in cands if c["bone"] == -1]
        if not free:
            roles[role] = None
            continue
        # Largest capacity wins; deterministic slot id breaks ties.
        chosen = max(free, key=lambda c: (c["vertex_bytes"], c["index_bytes"], -c["slot"]))
        roles[role] = dict(chosen)
    return roles


def _layout_capacity(raw: bytes, layouts: int, layout_id: int) -> int:
    off = layouts + 40 * layout_id + 8
    if off + 2 > len(raw):
        return 0
    return int(struct.unpack_from("<H", raw, off)[0])


def _is_subdiv_template(raw: bytes, mdl, p_mats: int, layouts: int, rm: int, mi: int | None) -> bool:
    """Return True if a material layout or mesh uses tessellation / subdivision patches."""
    if rm is None or rm < 0 or rm >= len(mdl.materials):
        return True
    lay = struct.unpack_from("<H", raw, p_mats + rm * 48 + 8)[0]
    tess_off = layouts + 40 * lay + 4
    if tess_off + 4 > len(raw):
        return True
    if struct.unpack_from("<I", raw, tess_off)[0] != 0xFFFFFFFF:
        return True
    if mi is not None:
        if not (0 <= mi < mdl._mesh_cnt):
            return True
        base = mdl._mesh_tbl + mi * 128
        p4 = struct.unpack_from("<Q", raw, base + 120)[0]
        if not p4 or p4 + 4 > len(raw) or struct.unpack_from("<I", raw, p4)[0] != 0:
            return True
        fvf_idx = struct.unpack_from("<I", raw, base + 8)[0]
        if fvf_idx >= len(mdl.fvfs):
            return True
        fvf = mdl.fvfs[fvf_idx]
        if any("patch" in a.name.lower() for a in fvf.attrs):
            return True
    return False


def _find_mesh_for_rm(raw: bytes, mdl, rm: int, body_slots: set[int], *,
                      require_non_subdiv: bool = False,
                      require_transparent: bool = False,
                      p_mats: int | None = None,
                      layouts: int | None = None) -> int | None:
    if require_non_subdiv and (p_mats is None or layouts is None):
        ms = struct.unpack_from("<Q", raw, 0x100)[0]
        p_mats = struct.unpack_from("<Q", raw, ms + 0x48)[0] if p_mats is None else p_mats
        layouts = struct.unpack_from("<Q", raw, ms + 0x50)[0] if layouts is None else layouts
    ordered = [i for i in sorted(body_slots) if 0 <= i < mdl._mesh_cnt]
    ordered += [i for i in range(mdl._mesh_cnt) if i not in body_slots]

    def _ok(mi: int, *, strict_inline: bool) -> bool:
        try:
            r, _ = mdl.resolve_mesh_material(mi)
        except Exception:
            return False
        if r != rm:
            return False
        if strict_inline and not _is_ordinary_inline(raw, mdl, mi):
            return False
        base = mdl._mesh_tbl + mi * 128
        if require_transparent and not (struct.unpack_from("<I", raw, base)[0] & 0x08):
            return False
        if require_non_subdiv:
            if _is_subdiv_template(raw, mdl, p_mats, layouts, rm, mi):
                return False
            fvf_idx = struct.unpack_from("<I", raw, base + 8)[0]
            if fvf_idx >= len(mdl.fvfs) or any(a.stream != 0 for a in mdl.fvfs[fvf_idx].attrs):
                return False
        return True

    for mi in ordered:
        if _ok(mi, strict_inline=True):
            return int(mi)
    if require_non_subdiv:
        return None
    for mi in range(mdl._mesh_cnt):
        if _ok(mi, strict_inline=False):
            return int(mi)
    return None


def _read_payload(raw: bytes, uptr: int, tc: int, cap: int, count: int = 8):
    uoff = uptr + tc * 32
    n = min(count, max(0, (cap - tc * 32) // 4))
    if uptr <= 0 or n < 3 or uoff + n * 4 > len(raw):
        return None
    try:
        return [float(v) for v in struct.unpack_from(f"<{n}f", raw, uoff)]
    except struct.error:
        return None


def _discover_solid_pbr(raw: bytes, mdl, p_mats: int, layouts: int, body_slots: set[int]) -> dict | None:
    """Find a clean untextured solid-colour PBR template material.

    Three stock layouts occur across donors:
      pbr6: cap 88, tc=2, tids (-1,-1), payload (rgb, metallic, 0.60, roughness)
      pbr5: cap 20, tc=0, no tids,      payload (rgb, metallic, roughness)
      pbr4: cap 80, tc=2, tids (-1,-1), payload (rgb, roughness)  [or similar]
    """
    candidates = []
    for rm in range(len(mdl.materials)):
        dws = struct.unpack_from("<12I", raw, p_mats + rm * 48)
        tc = (dws[3] >> 16) & 0xFF
        uptr = dws[6]
        layout = dws[2] & 0xFFFF
        if not uptr:
            continue
        cap = _layout_capacity(raw, layouts, layout)
        tids = struct.unpack_from(f"<{tc}I", raw, dws[4]) if dws[4] and tc else ()
        if any(t != 0xFFFFFFFF for t in tids):
            continue
        uf = _read_payload(raw, uptr, tc, cap, 8)
        if uf is None or len(uf) < 4:
            continue
        if not all(-0.05 <= x <= 1.5 for x in uf[:3]) or not any(abs(x) > 1e-4 for x in uf[:3]):
            continue
        w3 = struct.unpack_from("<I", raw, layouts + 40 * layout + 12)[0] if layouts + 40 * layout + 16 <= len(raw) else 0
        mode = None
        # Match the exact stock layout shapes; glass/lens and paint-LUT
        # shaders also use two/three texture slots with (-1,-1) bindings.
        if tc == 2 and cap == 88 and w3 == 0x00020004 and len(uf) >= 6:
            mode = "pbr6"
        elif tc == 0 and cap == 20 and w3 == 0x3 and len(uf) >= 5 and 0.5 <= uf[3] <= 1.2:
            mode = "pbr5"
        elif tc == 2 and cap == 80 and w3 == 0x00020002 and len(uf) >= 4:
            mode = "pbr4"
        if mode is None:
            continue
        if _is_subdiv_template(raw, mdl, p_mats, layouts, rm, None):
            continue
        mesh = _find_mesh_for_rm(raw, mdl, rm, body_slots, require_non_subdiv=True, p_mats=p_mats, layouts=layouts)
        if mesh is None:
            continue
        w0 = int(struct.unpack_from("<I", raw, mdl._mesh_tbl + mesh * 128)[0])
        candidates.append({
            "mode": mode, "template_material": rm, "template_mesh": mesh,
            "layout": int(layout), "tc": int(tc), "capacity": int(cap),
            "payload_offset": int(tc * 32), "uniform": uf,
            "tptr": int(dws[4]), "tids": [int(t) for t in tids],
            "in_body": mesh in body_slots,
            "w3": int(w3),
            "w0": w0,
        })
    if not candidates:
        return None
    rank = {"pbr6": 0, "pbr5": 1, "pbr4": 2}
    candidates.sort(key=lambda c: (rank[c["mode"]], 0 if c["in_body"] else 1, c["template_material"]))
    return candidates[0]


def _discover_glass(raw: bytes, mdl, p_mats: int, layouts: int, body_slots: set[int]) -> dict | None:
    candidates = []
    for rm in range(len(mdl.materials)):
        dws = struct.unpack_from("<12I", raw, p_mats + rm * 48)
        tc = (dws[3] >> 16) & 0xFF
        uptr = dws[6]
        layout = dws[2] & 0xFFFF
        if not uptr or tc != 2:
            continue
        tids = struct.unpack_from("<2I", raw, dws[4]) if dws[4] else ()
        if tids != (0xFFFFFFFF, 0xFFFFFFFF):
            continue
        if _is_subdiv_template(raw, mdl, p_mats, layouts, rm, None):
            continue
        cap = _layout_capacity(raw, layouts, layout)
        uf = _read_payload(raw, uptr, tc, cap, 8)
        if uf is None or len(uf) < 5:
            continue
        if not (abs(uf[0] - 0.02) <= 0.02 and 0.15 <= uf[1] <= 1.0 and 0.15 <= uf[2] <= 1.0):
            continue
        mesh = _find_mesh_for_rm(
            raw, mdl, rm, body_slots,
            require_non_subdiv=True, require_transparent=True,
            p_mats=p_mats, layouts=layouts,
        )
        if mesh is None:
            continue
        w0 = int(struct.unpack_from("<I", raw, mdl._mesh_tbl + mesh * 128)[0])
        candidates.append({
            "template_material": rm, "template_mesh": mesh, "layout": int(layout),
            "tc": int(tc), "capacity": int(cap), "payload_offset": int(tc * 32),
            "uniform": uf, "tptr": int(dws[4]), "tids": [0xFFFFFFFF, 0xFFFFFFFF],
            "in_body": mesh in body_slots,
            "w0": w0,
        })
    if not candidates:
        return None
    # Prefer exact 0x108c non-subdiv transparent glass with legacy-like defaults.
    candidates.sort(key=lambda c: (
        0 if c["w0"] == 0x108C else 1,
        0 if abs(c["uniform"][1] - 0.631) < 0.02 and abs(c["uniform"][2] - 0.631) < 0.02 else 1,
        0 if c["in_body"] else 1, c["template_material"]))
    return candidates[0]


def _discover_lens(raw: bytes, mdl, p_mats: int, layouts: int, body_slots: set[int]) -> dict | None:
    candidates = []
    for rm in range(len(mdl.materials)):
        dws = struct.unpack_from("<12I", raw, p_mats + rm * 48)
        tc = (dws[3] >> 16) & 0xFF
        uptr = dws[6]
        layout = dws[2] & 0xFFFF
        if not uptr or tc not in (0, 2, 3, 4):
            continue
        tids = struct.unpack_from(f"<{tc}I", raw, dws[4]) if (dws[4] and tc) else ()
        if any(t != 0xFFFFFFFF for t in tids):
            continue
        if _is_subdiv_template(raw, mdl, p_mats, layouts, rm, None):
            continue
        cap = _layout_capacity(raw, layouts, layout)
        uf = _read_payload(raw, uptr, tc, cap, 8)
        if uf is None or len(uf) < 5:
            continue
        if not (abs(uf[0]) <= 0.08 and 0.5 <= uf[1] <= 1.05 and 0.5 <= uf[2] <= 1.05):
            continue
        mesh = _find_mesh_for_rm(
            raw, mdl, rm, body_slots,
            require_non_subdiv=True, require_transparent=True,
            p_mats=p_mats, layouts=layouts,
        )
        if mesh is None:
            continue
        w0 = int(struct.unpack_from("<I", raw, mdl._mesh_tbl + mesh * 128)[0])
        candidates.append({
            "template_material": rm, "template_mesh": mesh, "layout": int(layout),
            "tc": int(tc), "capacity": int(cap), "payload_offset": int(tc * 32),
            "uniform": uf, "tptr": int(dws[4]), "tids": [0xFFFFFFFF] * tc,
            "in_body": mesh in body_slots,
            "w0": w0,
        })
    if not candidates:
        return None
    candidates.sort(key=lambda c: (
        0 if c["w0"] == 0x108C else 1,
        0 if c["tc"] in (3, 4) else (1 if c["tc"] == 0 else 2),
        0 if c["in_body"] else 1,
        c["template_material"],
    ))
    return candidates[0]


def _discover_cabin_slots(raw: bytes, mdl, body_slots: set[int]) -> list[int]:
    out = []
    if "GTBE_MENU_INTERIOR" not in mdl.models:
        return out
    for call in mdl.walk_model_vm("GTBE_MENU_INTERIOR"):
        mi = int(call.mesh_idx)
        if call.bone_slot >= 0 or mi in body_slots or mi in out:
            continue
        if _is_ordinary_inline(raw, mdl, mi):
            out.append(mi)
    return out


def _discover_cabin(raw: bytes, mdl, p_mats: int, layouts: int, cabin_slots: list[int]):
    """Pick a native GTBE_MENU_INTERIOR sRGB diffuse shader/FVF template.

    Legacy V12 cabin rendering used the target interior shader with a single
    sRGB albedo atlas sampler. Linear normal/roughness-only shaders with
    ``tangent1`` / ``const_baseColorMap0`` treat the sRGB color atlas as a
    normal/roughness map and wash upholstery flat white/dark from grazing angles.
    """
    _banned_params = (
        "const_baseColorMap0",
        "emission0Scale",
        "depthOffset",
        "const_alphaMap",
        "decalRoughness",
    )
    str_pool = struct.unpack_from("<Q", raw, struct.unpack_from("<Q", raw, 0x100)[0] + 0x40)[0] if len(raw) >= 0x108 else 0
    best = None
    best_key = None
    for mi in cabin_slots:
        if mi in getattr(mdl, "mesh_sep", {}) or not (0 <= mi < mdl._mesh_cnt):
            continue
        base = mdl._mesh_tbl + mi * 128
        fvf_idx = struct.unpack_from("<I", raw, base + 8)[0]
        if fvf_idx >= len(mdl.fvfs):
            continue
        fvf = mdl.fvfs[fvf_idx]
        if any(a.stream != 0 for a in fvf.attrs):
            continue
        names = {a.name for a in fvf.attrs}
        if not {"position", "normal", "map1", "OSH_NEXT", "R1", "SSH_Y"} <= names:
            continue
        if not names <= {"position", "normal", "map1", "OSH_NEXT", "R1", "SSH_Y", "dirtUVDensity"}:
            continue
        pos = next(a for a in fvf.attrs if a.name == "position")
        nrm = next(a for a in fvf.attrs if a.name == "normal")
        r1 = next(a for a in fvf.attrs if a.name == "R1")
        if (pos.dtype, pos.count, pos.offset) != (6, 3, 0):
            continue
        if (nrm.dtype, nrm.count, nrm.stream) != (9, 1, 0):
            continue
        if not ((r1.dtype, r1.count, r1.stream) == (7, 1, 0)
                or (r1.dtype, r1.count, r1.stream, r1.norm) == (1, 1, 0, 1)):
            continue
        rm, _ = mdl.resolve_mesh_material(mi)
        if _is_subdiv_template(raw, mdl, p_mats, layouts, rm, mi):
            continue
        mat = mdl.materials[rm]
        tids = [int(t) for t in mat.tex_ids if t != 0xFFFFFFFF]
        if len(tids) != 1 or tids[0] < 0 or tids[0] >= len(mdl.txs3.descs):
            continue
        if not bool(mdl.txs3.descs[tids[0]].is_srgb):
            continue
        dws = struct.unpack_from("<12I", raw, p_mats + rm * 48)
        lay = int(dws[2] & 0xFFFF)
        tptr = int(dws[4])
        if not (0 < tptr and tptr + 4 <= len(raw)):
            continue
        if struct.unpack_from("<i", raw, tptr)[0] != tids[0]:
            continue
        cap = 0
        w3 = 0
        if layouts + 40 * lay + 40 <= len(raw):
            lw = struct.unpack_from("<10I", raw, layouts + 40 * lay)
            cap = int(lw[2] & 0xFFFF)
            w3 = int(lw[3])
            n_p = w3 & 0xFFFF
            p_params = lw[6] | (lw[7] << 32)
            if p_params and p_params + n_p * 8 <= len(raw) and str_pool:
                rejected = False
                for pi in range(n_p):
                    noff = struct.unpack_from("<I", raw, p_params + pi * 8)[0]
                    pname = _read_cstr(raw, str_pool + noff)
                    if any(pname.startswith(bad) for bad in _banned_params):
                        rejected = True
                        break
                if rejected:
                    continue
        mesh = mdl.decode_mesh(mi)
        tris = len(mesh.indices) // 3 if mesh is not None else 0
        if not tris:
            continue
        w0 = int(struct.unpack_from("<I", raw, base)[0])
        cand = {
            "template_mesh": int(mi),
            "template_material": int(rm),
            "fvf": int(fvf_idx),
            "layout": lay,
            "w0": w0,
            "tex_id": int(tids[0]),
            "sampler_tex_offset": 0,
            "triangles": int(tris),
            "is_srgb": True,
            "capacity": cap,
            "w3": w3,
        }
        # Prefer plain const_roughnessMap0-only sRGB diffuse (cap=52, w3=0x10001).
        key = (0 if (cap == 52 and w3 == 0x10001) else 1, -cand["triangles"], cand["template_mesh"])
        if best is None or key < best_key:
            best = cand
            best_key = key
    return best


def inspect_donor_body(raw: bytes, *, hq: bool) -> dict:
    """Semantically discover body slots, inline BC7 slots, and light channels."""
    mdl = gt7_mdl4.parse_mdl4(raw, None)
    _, sep_imgs = txs3.parse_sepdat_map(raw)
    sep_set = set(sep_imgs)
    shadow = _pick_shadow_plane(raw, mdl, sep_set)
    comb = _pick_combined0(raw, mdl, sep_set, hq=hq)
    # Ensure ground shadow and diffuse atlas never alias the same TXS3 descriptor.
    if comb["diffuse_tex_slot"] == shadow["ground_tex_slot"]:
        alt_lin = [t for t in _inline_bc7_candidates(mdl, sep_set, srgb=False) if t != shadow["ground_tex_slot"]]
        if alt_lin:
            alt_lin.sort(key=lambda t: mdl.txs3.img_entries[mdl.txs3.descs[t].img_idx][1], reverse=True)
            comb["diffuse_tex_slot"] = int(alt_lin[0])
            comb["diffuse_slot_is_srgb"] = False
    uncond = _unconditional_body_slots(raw, mdl, shadow["shadow_plane_slot"])
    body_vm_cmds = _body_vm_cmd_map(raw, mdl)
    paint_slot = _pick_paint_slot(raw, mdl, shadow["shadow_plane_slot"], hq=hq, unconditional=uncond)
    lights = _discover_light_channels(raw, mdl, body_vm_cmds=body_vm_cmds)
    basic_tail_pair = _pick_basic_tail_pair(raw, mdl, hq=hq)
    basic_tail_slot = basic_tail_pair[-1] if basic_tail_pair else None
    lights["basic_tail_pair"] = basic_tail_pair
    comb_rm, _ = mdl.resolve_mesh_material(comb["combined0"]["source_mesh"])
    surface_slots = _pick_surface_slots(
        raw, mdl, sep_set, comb["diffuse_tex_slot"], shadow["ground_tex_slot"],
        shadow["shadow_plane_slot"], comb_rm, hq=hq,
    )
    aux_proxies = _discover_aux_proxies(raw, mdl)
    proxy_slots = sorted({
        int(entry["slot"]) for entry in aux_proxies.values() if entry is not None
    })
    body_slots = set(body_vm_cmds)
    mat_set_off = struct.unpack_from("<Q", raw, 0x100)[0]
    p_mats = struct.unpack_from("<Q", raw, mat_set_off + 0x48)[0]
    layouts = struct.unpack_from("<Q", raw, mat_set_off + 0x50)[0]
    cabin_slots = _discover_cabin_slots(raw, mdl, body_slots)
    material_roles = {
        "solid_pbr": _discover_solid_pbr(raw, mdl, p_mats, layouts, body_slots),
        "glass": _discover_glass(raw, mdl, p_mats, layouts, body_slots),
        "lens": _discover_lens(raw, mdl, p_mats, layouts, body_slots),
        "cabin_slots": cabin_slots,
        "cabin": _discover_cabin(raw, mdl, p_mats, layouts, cabin_slots),
    }
    return {
        "hq": bool(hq),
        "mesh_count": int(mdl._mesh_cnt),
        "paint_slot": int(paint_slot),
        "unconditional_slots": [int(s) for s in uncond],
        "body_vm_cmds": {str(k): int(v) for k, v in sorted(body_vm_cmds.items())},
        **shadow,
        **comb,
        "basic_tail_slot": basic_tail_slot,
        "surface_slots": surface_slots,
        "proxy_slots": proxy_slots,
        "aux_proxies": aux_proxies,
        "material_roles": material_roles,
        "lights": lights,
    }


def select_donor(spec: dict, *, available=None, override: str | None = None) -> str:
    """Deterministically route a vehicle spec to the best matching donor archetype."""
    avail = set(available) if available is not None else set(DONOR_ARCHETYPES)
    if not avail:
        raise ValueError("No donor archetypes available")
    if override is not None:
        if override not in avail:
            raise ValueError(f"Requested donor archetype {override!r} not in available donors: {sorted(avail)}")
        return override
    explicit = spec.get("donor_profile")
    if explicit is not None:
        if explicit not in avail:
            raise ValueError(f"Spec donor_profile {explicit!r} not in available donors: {sorted(avail)}")
        return explicit
    if avail == {"legacy_787b"}:
        return "legacy_787b"

    phys = spec.get("phys") or {}
    label = str(spec.get("label") or spec.get("ir_key") or "").lower()
    cat = str((phys.get("vehicle_category") or {}).get("name") or phys.get("category") or "").lower()
    chassis = phys.get("chassis") or {}
    ride_mm = float(chassis.get("ride_height_front_mm") or chassis.get("ground_clearance_mm") or 0.0)
    year = int(phys.get("year") or spec.get("year") or 2000)
    # Prefer source classifications. Only generic class words may help with
    # older inventories that have no structured category or roof fields.
    words = set(label.replace("-", "_").replace(" ", "_").split("_"))
    open_hint = bool(words & {"roadster", "spyder", "spider", "convertible", "carriage"})
    is_open = phys.get("open_top", spec.get("open_top", open_hint))
    classes = set(cat.replace("-", "_").replace(" ", "_").split("_")) if cat else words
    is_formula = "formula" in cat or bool(classes & {"f1", "formula"})
    is_kart = "kart" in cat or "kart" in classes
    race_hint = "race" in cat or bool(classes & {"gt3", "gt2", "lmp", "lmp1", "lmp2", "gr3", "rm"})
    is_race = phys.get("is_race", race_hint)
    is_vintage_open = (chassis.get("topology") == "single_front" or ride_mm >= 250.0
                       or (is_open and (year < 1946 or "carriage" in words)))

    def _pick(*prefs):
        for p in prefs:
            if p in avail:
                return p
        raise ValueError(f"No compatible donor among {sorted(avail)} for {prefs}")

    if is_kart:
        return _pick("open_kart", "open_formula", "legacy_787b")
    if is_formula:
        return _pick("open_formula", "race_general", "legacy_787b")
    if is_vintage_open:
        return _pick("open_vintage", "open_roadster", "legacy_787b")
    if is_open:
        return _pick("open_roadster", "street_universal", "legacy_787b")
    if is_race:
        return _pick("race_general", "legacy_787b")
    return _pick("street_universal", "legacy_787b")


# Body-template donors whose material roles are audited for non-legacy body
# rebuilds.  V13/V14 failed because donor paint/livery shaders were reused
# without their streamed dependencies; V16 added role discovery
# (material_roles: solid_pbr/glass/lens + map1 paint + GTBE_MENU_INTERIOR
# cabin slots), role-template material allocation, t4 factory colour rows and
# model-membership checks for street_universal and race_general.
# GT4 Daimler/Benz bodies also use street_universal roles while keeping the
# open_vintage CAR5 info/cameras.  The remaining archetypes still have
# incomplete body material roles and stay on legacy_787B until audited.
BODY_REBUILD_AUDITED = frozenset({"legacy_787b", "street_universal", "race_general"})


def select_body_donor(spec: dict, *, available=None, override: str | None = None) -> str:
    """Select the body-template donor; only audited templates may be used."""
    avail = set(available) if available is not None else set(DONOR_ARCHETYPES)
    if not avail:
        raise ValueError("No donor archetypes available")
    if override is not None:
        if override not in avail:
            raise ValueError(f"Requested body donor {override!r} not in available donors: {sorted(avail)}")
        if override not in BODY_REBUILD_AUDITED:
            raise ValueError(
                f"Body donor {override!r} has unaudited material/FVF roles; "
                f"allowed body templates: {sorted(BODY_REBUILD_AUDITED)}"
            )
        return override
    if "legacy_787b" in avail:
        return "legacy_787b"
    if avail <= BODY_REBUILD_AUDITED:
        return sorted(avail)[0]
    raise ValueError(
        "No audited body donor available; pass a runtime pack containing legacy_787b. "
        f"available={sorted(avail)}"
    )
