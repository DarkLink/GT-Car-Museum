# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Assemble and read back a non-deployable plaintext PVFS preview archive.

Public output is an independent PVFS v1 container (``gt.pvfs`` plus sibling
``.raw`` volumes). It is not an encrypted game index/volume and cannot be
mounted by the retail game. Slot allocation and payload bytes follow the same
rules as the reference pipeline.
"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile

from modkit.config import get_config
from modkit.formats.gt7 import vfs as pvfs
from modkit.formats.gt7 import vfs_writer as writer
from modkit.paths import open_plaintext_vfs, sha256_file
from modkit.registry.build_registry import make_target_car_label
from modkit.targets.gt7 import compile_gt7 as gt


def allocate(vfs, records, suffixes, installed, *, meter_labels=None):
    """Allocate stable model codes and check slot collisions.

    Published paths remain fixed. New allocations belong to this preview only.
    """
    reserved = set(installed.get('inserted_vfs_slots', {}).values())
    published = installed.get('cars', {})
    codes = {}
    used = set()
    for item in sorted(records, key=lambda r: r['label']):
        label = item['label']
        required = tuple(s for s in suffixes if s != 'meter' or meter_labels is None or label in meter_labels)
        old = published.get(make_target_car_label(label))
        if old:
            code = old['model_code']
        else:
            for prefix in range(95, 69, -1):
                try:
                    code, _, _ = writer.find_vacant_car_model_code(
                        vfs, str(prefix), item['car_id'], required, reserved)
                    break
                except RuntimeError:
                    continue
            else:
                raise ValueError(f'No free model path for {label}')
        for suffix in required:
            path = f'car/{code[:4]}/{code[4:]}/{suffix}'
            slot, busy = writer.mph_slot_index(vfs, path)
            if (busy or slot in used or
                    (slot in reserved and installed.get('inserted_vfs_slots', {}).get(path) != slot)):
                raise ValueError(f'Path collision: {path}')
            used.add(slot)
            reserved.add(slot)
        codes[label] = code
    return codes


def audio_ids(vfs, records, codes, suffixes, installed):
    """Reserve distinct startup and streaming paths alongside the model paths."""
    reserved = set(installed.get('inserted_vfs_slots', {}).values())
    for code in codes.values():
        for suffix in suffixes:
            reserved.add(writer.mph_slot_index(vfs, f'car/{code[:4]}/{code[4:]}/{suffix}')[0])
    result = {}
    for item in sorted(records, key=lambda r: r['label']):
        label = item['label']
        old = installed.get('cars', {}).get(make_target_car_label(label))
        fixed = old['engine_refs']['sound_bank_id'] if old else None
        for bank in ([fixed] if fixed else range(95000, 100000)):
            if bank in result.values():
                continue
            try:
                gt.engine_audio.compatible_layout(bank)
            except ValueError:
                continue
            paths = gt.engine_audio.bank_paths(bank)
            slots = [writer.mph_slot_index(vfs, path) for path in paths]
            ids = {slot for slot, _ in slots}
            if len(ids) != 3 or any(busy for _, busy in slots):
                continue
            if fixed:
                if any(installed.get('inserted_vfs_slots', {}).get(path) != slot
                       for path, (slot, _) in zip(paths, slots)):
                    raise ValueError(f'Unexpected published sound slots for {label}')
            elif reserved & ids:
                continue
            result[label] = bank
            reserved.update(ids)
            break
        else:
            raise ValueError(f'No verified free audio paths for {label}')
    return result


def _published_manifest(baseline):
    if baseline is None:
        return get_config().build.published_manifest
    path = Path(baseline)
    return path if path.suffix.lower() == '.json' else path / 'deploy_manifest.json'


def _write_pvfs(index_path: Path, volumes: list[tuple[Path, bytes]], result: pvfs.GT7Vfs) -> None:
    with ExitStack() as rollback:
        for target, contents in (*volumes, (index_path, result.to_bytes())):
            with target.open('xb') as stream:
                rollback.callback(target.unlink, missing_ok=True)
                stream.write(contents)
        rollback.pop_all()


def assemble(run, records, suffixes, runtime=None, *, baseline=None, interiors=False, pack=None,
             plaintext_archive=None):
    if not records or len({r['car_id'] for r in records}) != len(records):
        raise ValueError('Expected unique target vehicle IDs')
    cfg = get_config()
    vfs = open_plaintext_vfs(cfg, plaintext_archive)
    published = _published_manifest(baseline)
    cabins = {}
    if interiors:
        from modkit.targets.gt7 import meter
        from modkit.targets.gt7.cockpit import build, bind_steering_box, bind_body_pose
        suffixes = (*suffixes, 'interior', 'meter')
        template = vfs.read_node(vfs.lookup('car/0001/0102/interior')[2])
    installed = json.loads(published.read_text('utf8')) if published.is_file() else {}
    panels = {}
    if interiors:
        for item in records:
            manifest = Path(json.loads((Path(item['path']) / 'report.json').read_text('utf8'))['source_manifest'])
            panels[item['label']] = meter.build(manifest.parent)
    meter_labels = {k for k, (payload, _) in panels.items() if payload is not None}
    codes = allocate(vfs, records, suffixes, installed, meter_labels=meter_labels)
    banks = audio_ids(vfs, records, codes, suffixes, installed) if runtime else {}
    from modkit.targets.gt7 import brand_preview
    entries, hashes, audio, brands = {}, {}, {}, {}
    reserved = set(installed.get('inserted_vfs_slots', {}).values())
    for code in codes.values():
        for suffix in suffixes:
            reserved.add(writer.mph_slot_index(vfs, f'car/{code[:4]}/{code[4:]}/{suffix}')[0])
    for bank in banks.values():
        reserved.update(writer.mph_slot_index(vfs, p)[0] for p in gt.engine_audio.bank_paths(bank))
    pack_obj = pack
    if pack_obj is None:
        try:
            from modkit.packs import get_pack
            pack_obj = get_pack(required=False)
        except Exception:
            pack_obj = None
    regular_payloads = {}
    race_reports = {}
    audio_payloads = {}
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        root = Path(tmp)
        for item in sorted(records, key=lambda r: r['label']):
            folder = Path(item['path'])
            files = json.loads((folder / 'report.json').read_text('utf8'))['files']
            code = codes[item['label']]
            race_stats = files['race/body']['stats']
            race_reports[f'car/{code[:4]}/{code[4:]}/race/body'] = race_stats
            payloads = []
            manifest = Path(json.loads((folder / 'report.json').read_text('utf8'))['source_manifest'])
            maker = json.loads(manifest.read_text('utf8'))['maker']
            brand = maker['maker_code']
            locations = pack_obj.brands().get('locations', {}) if pack_obj is not None else {}
            if (not maker['maker_in_gt7'] and brand in locations and brand not in brands):
                logos, brands[brand] = brand_preview.preview(
                    vfs, gt.GPB_VFS_PATH, manifest.parents[2], brand, installed, reserved,
                    pack=pack_obj)
                for name, data in sorted(logos.items()):
                    hashes[name] = hashlib.sha256(data).hexdigest()
                    payloads.append((name, data))
            if interiors:
                panel, report = panels[item['label']]
                cabin, details = build(manifest.parent, template, display=report)
                cabin_model = gt.mdl4_compiler.gt7_mdl4.parse_mdl4(cabin)
                details['body_binding'] = {}
                cabins[item['label']] = details
                if panel is not None:
                    details['meter'] = report
            for suffix in suffixes:
                name = f'car/{code[:4]}/{code[4:]}/{suffix}'
                if suffix == 'interior':
                    data = cabin
                elif suffix == 'meter':
                    if panel is None:
                        continue
                    data = panel
                else:
                    data = (folder / suffix).read_bytes()
                hashes[name] = hashlib.sha256(data).hexdigest()
                if suffix not in ('interior', 'meter') and hashes[name] != files[suffix]['sha256']:
                    raise ValueError(f'Asset changed before packaging: {name}')
                if interiors and suffix in ('hq/body', 'race/body'):
                    data, details['body_binding'][suffix] = bind_body_pose(data, cabin_model)
                    hashes[name] = hashlib.sha256(data).hexdigest()
                if suffix == 'info':
                    if interiors and 'steering_bounds' in details:
                        data = bind_steering_box(data, details['steering_bounds'])
                    # Exterior lamps do not depend on a cockpit or steering wheel.
                    if race_stats.get('native_lod') and (race_stats.get('light_states')
                            or race_stats.get('diffuse_atlas', {}).get('controlled_tail')):
                        from modkit.targets.gt7.source_lights import bind_source_boxes
                        inv = json.loads((manifest.parent / 'source_inventory.json').read_text('utf8'))
                        src = 'car/info/' + inv['model_code']
                        source = (manifest.parent / 'source' / src).read_bytes()
                        if hashlib.sha256(source).hexdigest() != inv['files'][src]['sha256']:
                            raise ValueError('Unverified source light boxes')
                        data = bind_source_boxes(data, source)
                        if interiors:
                            details['source_lamp_boxes'] = True
                    hashes[name] = hashlib.sha256(data).hexdigest()
                payloads.append((name, data))
            if interiors and details['steering']:
                from modkit.targets.gt7.cockpit_sight import sightline
                files_by_path = dict(payloads)
                prefix = f'car/{code[:4]}/{code[4:]}/'
                race_model = gt.mdl4_compiler.gt7_mdl4.parse_mdl4(files_by_path[prefix + 'race/body'])
                details['sightline'] = sightline(files_by_path[prefix + 'info'], cabin_model, race_model)
            if banks:
                label = item['label']
                bank = banks[label]
                layout = gt.engine_audio.compatible_layout(bank)
                ir = Path(json.loads((folder / 'report.json').read_text('utf8'))['source_manifest']).parent
                try:
                    sounds, audio[label] = gt.engine_audio.compile_audio(None, ir, layout, bank, runtime)
                except Exception as exc:
                    raise ValueError(f'{label} GT5 audio: {exc}') from exc
                for name, data in sounds:
                    hashes[name] = hashlib.sha256(data).hexdigest()
                for name, data in sounds[:2]:
                    audio_payloads[name] = data
                payloads.append(sounds[2])
            for name, data in payloads:
                if name.startswith('carsound/gtes2/'):
                    audio_payloads[name] = data
                else:
                    regular_payloads[name] = data

        # Partition into updates of existing nodes and inserts of new nodes.
        updates, inserts = {}, {}
        for path, data in {**regular_payloads, **audio_payloads}.items():
            if vfs.lookup(path) is not None:
                updates[path] = data
            else:
                inserts[path] = data
        if not updates and not inserts:
            raise ValueError('No preview payloads to write')

        volume_paths: list[tuple[Path, bytes]] = []
        nodes = {}
        volume_index = len(vfs.volumes)
        if regular_payloads:
            reg_path = root / 'gt98.raw'
            image, reg_nodes = writer.build_delta_vol(regular_payloads, volume_index=volume_index)
            nodes.update({k.lower(): v for k, v in reg_nodes.items()})
            volume_paths.append((reg_path, image))
            volume_index += 1
        if audio_payloads:
            aud_path = root / 'gt97.raw'
            image, aud_nodes = writer.build_delta_vol(audio_payloads, volume_index=volume_index)
            nodes.update({k.lower(): v for k, v in aud_nodes.items()})
            volume_paths.append((aud_path, image))
        if not volume_paths:
            raise ValueError('No PVFS volume payloads to write')
        update_nodes = {p.lower(): nodes[p.lower()] for p in updates}
        insert_nodes = {p.lower(): nodes[p.lower()] for p in inserts}
        extra_volumes = tuple(pvfs.VolumeEntry(path, len(image)) for path, image in volume_paths)
        result = writer.patch_index(
            vfs,
            updates=update_nodes,
            inserts=insert_nodes,
            extra_volumes=extra_volumes,
        )
        index_path = root / 'gt.pvfs'
        _write_pvfs(index_path, volume_paths, result)

        check = pvfs.GT7Vfs.open(index_path)
        expected_count = vfs.node_count + len(insert_nodes)
        if check.node_count != expected_count:
            raise ValueError('Unexpected preview node count')
        slots = {}
        for path, expected in hashes.items():
            slot, busy = writer.mph_slot_index(vfs, path)
            hit = check.lookup(path)
            if hit is None:
                raise IOError(f'Preview readback failed: {path}')
            node = hit.node
            if node.volume_index < len(vfs.volumes):
                raise IOError(f'Preview node was not relocated: {path}')
            payload = check.read_node(node)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise IOError(f'Preview readback failed: {path}')
            if path in race_reports:
                from modkit.targets.gt7.surface_audit import lamps
                lamps(gt.mdl4_compiler.gt7_mdl4.parse_mdl4(payload), race_reports[path], race=True)
            slots[path] = slot
        result_data = dict(
            format='PVFS',
            index=index_path.name,
            volumes=[p.name for p, _ in volume_paths],
            model_codes=codes,
            audio=audio,
            brands=brands,
            slots=slots,
            verified=len(hashes),
            sha256={p.name: sha256_file(p) for p in root.iterdir()},
        )
        if cabins:
            result_data['cockpits'] = cabins
            result_data['interior_runtime_sha256'] = hashlib.sha256(template).hexdigest()
        root.rename(run / 'preview')
    return result_data
