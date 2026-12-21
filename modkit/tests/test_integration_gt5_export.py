# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Local integration checks requiring GT5/GT7 inputs, IR, registry, and a pack.

Every test skips with an explicit reason when the local workspace is not
configured. No local drive paths or vehicle-specific text are embedded here.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

INTEGRATION = True


def _context():
    from modkit.config import get_config
    from modkit.packs import PackError, get_pack
    cfg = get_config()
    try:
        pack = get_pack(cfg=cfg, required=True)
    except PackError:
        return cfg, None, "reference pack not configured"
    if not cfg.registry.dir.is_dir():
        return cfg, None, "registry directory missing"
    if not cfg.ir.roots or not (cfg.ir.roots[0] / 'gt5').is_dir():
        return cfg, None, "GT5 IR root missing"
    return cfg, pack, None


def _parse_glb(path: Path):
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from('<III', raw, 0)
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw), path
    j_len, j_type = struct.unpack_from('<II', raw, 12)
    assert j_type == 0x4E4F534A, path
    gltf = json.loads(raw[20:20 + j_len].decode('utf-8'))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from('<II', raw, b_off)
    assert b_type == 0x004E4942, path
    binary = raw[b_off + 8:b_off + 8 + b_len]
    points, tris = [], 0
    for mesh in gltf['meshes']:
        for prim in mesh['primitives']:
            p_acc = gltf['accessors'][prim['attributes']['POSITION']]
            i_acc = gltf['accessors'][prim['indices']]
            tris += i_acc['count'] // 3
            bv = gltf['bufferViews'][p_acc['bufferView']]
            arr = np.frombuffer(binary[bv['byteOffset']:bv['byteOffset'] + bv['byteLength']], '<f4').reshape(p_acc['count'], 3)
            points.append(arr)
    return gltf, binary, tris, np.vstack(points)


class TestGt5ExportIntegration(unittest.TestCase):
    def _require(self):
        cfg, pack, reason = _context()
        if reason:
            self.skipTest(reason)
        return cfg, pack

    def _baseline_labels(self, pack):
        labels = pack.six_car().get('baseline_cars') or pack.six_car().get('six_cars')
        if not labels:
            self.skipTest('pack has no baseline labels')
        return labels

    def test_verified_vehicle_input(self):
        from modkit.targets.gt7.vehicle_input import load_vehicle, physics_gaps
        cfg, pack = self._require()
        registry_path = cfg.registry.dir / 'id_allocations.json'
        if not registry_path.is_file():
            self.skipTest('id_allocations.json missing')
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
        for label in self._baseline_labels(pack):
            root = cfg.ir.roots[0] / 'gt5' / label
            if not (root / 'manifest.json').is_file():
                self.skipTest(f'IR bundle missing for {label}')
            spec = load_vehicle(root, registry)
            self.assertEqual(spec['label'], label + '__gt5')
            self.assertIsInstance(physics_gaps(spec['phys']), list)
            uid = 'gt5:' + label
            bad = {uid: dict(registry[uid], target_car_id=-1)}
            with self.assertRaisesRegex(ValueError, 'registry mismatch'):
                load_vehicle(root, bad)

    def test_automatic_atlas(self):
        from modkit.targets.gt7.single_vehicle import AutomaticAtlas
        from modkit.targets.gt7.vehicle_input import chassis_offsets
        from modkit.frontends.gt5.factory_paint import load_groups
        cfg, pack = self._require()
        for label in self._baseline_labels(pack):
            root = cfg.ir.roots[0] / 'gt5' / label
            if not (root / 'geometry/exterior_textured.glb').is_file():
                self.skipTest(f'IR geometry missing for {label}')
            geom = root / 'geometry'
            phys = json.loads((root / 'physics.json').read_text(encoding='utf-8'))
            groups, _ = load_groups(root, 1, 'hq')
            args = (geom / 'exterior_textured.glb', geom / 'materials.json', *chassis_offsets(phys))
            atlas = AutomaticAtlas(args, groups)
            self.assertTrue(set(groups) <= atlas.rects.keys())
            self.assertEqual(atlas.ids, set(atlas.rects) | set(atlas.deferred))
            occupied = np.zeros((1024, 2048), dtype=bool)
            for x, y, w, h in atlas.rects.values():
                region = occupied[y:y + h, x:x + w]
                self.assertEqual(region.shape, (h, w))
                self.assertFalse(region.any())
                region[:] = True

    def test_factory_paint(self):
        from modkit.frontends.gt5.factory_paint import load, bake
        cfg, pack = self._require()
        hashes = set()
        checked = 0
        for label in self._baseline_labels(pack):
            root = cfg.ir.roots[0] / 'gt5' / label
            variations = root / 'variations.json'
            if not variations.is_file():
                self.skipTest(f'variations missing for {label}')
            palette = json.loads(variations.read_text(encoding='utf-8'))
            for mode in ('hq', 'race'):
                for item in palette['items']:
                    inputs, report = load(root, item['var_index'], mode)
                    checked += 1
                    if inputs is not None:
                        hashes.add(hashlib.sha256(bake(inputs).tobytes()).digest())
        self.assertGreater(checked, 0)
        if any(json.loads((cfg.ir.roots[0] / 'gt5' / label / 'variations.json').read_text(encoding='utf-8'))['count'] > 1
               for label in self._baseline_labels(pack)):
            self.assertGreater(len(hashes), 0)

    def test_original_inputs_present(self):
        cfg, pack = self._require()
        checks = 0
        if cfg.gt5.vol_path is not None:
            self.assertTrue(cfg.gt5.vol_path.is_file())
            checks += 1
        if cfg.gt5.pdipfs_dir is not None:
            self.assertTrue(cfg.gt5.pdipfs_dir.is_dir())
            before = cfg.gt5.pdipfs_dir.parent / 'PDIPFS_before_mod'
            self.assertTrue(before.exists() or (cfg.gt5.pdipfs_dir / 'K/4D').is_file())
            checks += 1
        if cfg.gt7.eboot is not None and cfg.gt7.index is not None:
            self.assertTrue(cfg.gt7.eboot.is_file())
            self.assertTrue(cfg.gt7.index.is_file())
            checks += 1
        if checks == 0:
            self.skipTest('no local GT5/GT7 input paths configured')

    def test_registry_integrity(self):
        cfg, pack = self._require()
        db_path = cfg.registry.dir / 'vehicles.sqlite'
        alloc_path = cfg.registry.dir / 'id_allocations.json'
        if not db_path.is_file() or not alloc_path.is_file():
            self.skipTest('registry outputs missing')
        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            gt7_cnt = cur.execute("SELECT COUNT(*) FROM vehicles WHERE source_gen='gt7'").fetchone()[0]
            gt5_cnt = cur.execute("SELECT COUNT(*) FROM vehicles WHERE source_gen='gt5'").fetchone()[0]
            self.assertGreater(gt7_cnt, 0)
            self.assertGreater(gt5_cnt, 0)
            tot_alloc = cur.execute('SELECT COUNT(*) FROM allocations').fetchone()[0]
            uniq_ids = cur.execute('SELECT COUNT(DISTINCT target_car_id) FROM allocations').fetchone()[0]
            uniq_lbls = cur.execute('SELECT COUNT(DISTINCT target_car_label) FROM allocations').fetchone()[0]
            uniq_mcs = cur.execute('SELECT COUNT(DISTINCT target_model_code) FROM allocations').fetchone()[0]
            self.assertEqual(tot_alloc, gt7_cnt + gt5_cnt)
            self.assertEqual(uniq_ids, tot_alloc)
            self.assertEqual(uniq_lbls, tot_alloc)
            self.assertEqual(uniq_mcs, tot_alloc)
            bad_lens = cur.execute(
                'SELECT target_car_label FROM allocations WHERE length(target_car_label) > 34').fetchall()
            self.assertEqual(bad_lens, [])
        finally:
            conn.close()
        alloc = json.loads(alloc_path.read_text(encoding='utf-8'))
        self.assertTrue(all(uid.startswith('gt5:') for uid in alloc))

    def test_ir_bundles(self):
        cfg, pack = self._require()
        tag = pack.localization()['generation_tag']
        for label in self._baseline_labels(pack):
            bdir = cfg.ir.roots[0] / 'gt5' / label
            if not (bdir / 'manifest.json').is_file():
                self.skipTest(f'IR bundle missing for {label}')
            manifest = json.loads((bdir / 'manifest.json').read_text(encoding='utf-8'))
            for rel, expected_sha in manifest['file_sha256'].items():
                actual = hashlib.sha256((bdir / rel).read_bytes()).hexdigest()
                self.assertEqual(actual, expected_sha, f'{label}: SHA mismatch on {rel}')
            loc = json.loads((bdir / 'localization.json').read_text(encoding='utf-8'))
            self.assertIn(tag, loc['gt7_target_names']['en']['name'])
            for sub in ('geometry/exterior_hq.glb', 'geometry/wheel_hq.glb'):
                if (bdir / sub).is_file():
                    _gltf, _bin, tris, pts = _parse_glb(bdir / sub)
                    self.assertGreater(tris, 100)
                    self.assertTrue(np.isfinite(pts).all())
            with Image.open(bdir / 'media/thumbnail_gt7_1200x776.png') as im:
                self.assertEqual(im.size, (1200, 776))

    def test_shared_source_inventory(self):
        cfg, pack = self._require()
        labels = self._baseline_labels(pack)
        sample = cfg.ir.roots[0] / 'gt5' / labels[0] / 'source_inventory.json'
        if not sample.is_file():
            self.skipTest('source inventory missing')
        inv = json.loads(sample.read_text(encoding='utf-8'))
        root = cfg.ir.roots[0] / 'shared/gt5' / inv['patch_sha256']
        inventory = json.loads((root / 'source_inventory.json').read_text(encoding='utf-8'))
        for path, item in inventory['files'].items():
            if item['status'] != 'archived':
                continue
            raw = (root / 'source' / path).read_bytes()
            self.assertEqual(len(raw), item['bytes'])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), item['sha256'])
        if cfg.gt5.pdipfs_dir is not None:
            original = cfg.gt5.pdipfs_dir.parent / 'PDIPFS_before_mod' / 'K' / '4D'
            header = original if original.is_file() else cfg.gt5.pdipfs_dir / 'K' / '4D'
            if header.is_file():
                self.assertEqual(inventory['patch_sha256'], hashlib.sha256(header.read_bytes()).hexdigest())

    def test_unfiltered_source_inventory(self):
        cfg, pack = self._require()
        for label in self._baseline_labels(pack):
            root = cfg.ir.roots[0] / 'gt5' / label
            if not (root / 'manifest.json').is_file():
                self.skipTest(f'IR bundle missing for {label}')
            manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
            inventory = json.loads((root / manifest['source_inventory']).read_text(encoding='utf-8'))
            for path, item in inventory['files'].items():
                if item['status'] != 'archived':
                    continue
                raw = (root / 'source' / path).read_bytes()
                self.assertEqual(item['bytes'], len(raw))
                self.assertEqual(item['sha256'], hashlib.sha256(raw).hexdigest())
                self.assertEqual(manifest['file_sha256']['source/' + path], item['sha256'])

    def test_manufacturer_package(self):
        cfg, pack = self._require()
        maker = pack.compile_gt7()['new_manufacturer']['maker_code']
        mdir = cfg.ir.roots[0] / 'manufacturers' / maker
        if not (mdir / 'manufacturer.json').is_file():
            self.skipTest('manufacturer IR package missing')
        meta = json.loads((mdir / 'manufacturer.json').read_text(encoding='utf-8'))
        self.assertEqual(meta['maker_code'], maker)
        for size in ('L', 'M', 'S'):
            item = meta['logos'].get(size)
            if not item:
                continue
            png = mdir / item['file']
            self.assertTrue(png.is_file())
            self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(), item['sha256'])


if __name__ == '__main__':
    unittest.main()
