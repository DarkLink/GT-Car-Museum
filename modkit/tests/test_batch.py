# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Offline queue safety, cache and allocation checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modkit.targets.gt7 import batch, batch_volume


class TestBatch(unittest.TestCase):
    def test_overlap_is_not_a_filter(self):
        row = dict(category='official_unique', overlap='exact_label_match', notes='', missing='')
        rows = {'a': row, 'b': dict(row, category='standard_twin', overlap='canonical_match'),
                'c': dict(row, missing='car/info')}
        self.assertEqual(batch.shortlist(rows), [row])
        self.assertEqual(batch.shortlist(rows, True), [row, rows['b']])

    def test_numbered_wheel_switches(self):
        from modkit.frontends.gt5.mdl3 import wheel_switch
        self.assertEqual(wheel_switch(['GT_WHEEL_BLUR2', 'MODEL']), 'model')
        self.assertEqual(wheel_switch(['GT_WHEEL_BLUR', 'BLUR1']), 'blur')
        self.assertIsNone(wheel_switch(['MODEL', 'BLUR']))
        self.assertIsNone(wheel_switch(['GT_WHEEL_BLUR', 'BLUR_EFFECT']))

    def test_fixed_type_109(self):
        from modkit.targets.gt7.vehicle_input import rear_differential
        keys = ('initial_torque', 'acceleration', 'braking')
        diff = dict(category=0, front=dict(type_code=102, **{k: [0]*3 for k in keys}),
                    rear=dict(type_code=109, **{k: [v]*3 for k, v in zip(keys, (7, 30, 15))}))
        self.assertEqual(rear_differential(diff), (10000, 3))
        diff['rear']['acceleration'][1] = 40
        with self.assertRaisesRegex(ValueError, 'range'):
            rear_differential(diff)

    def test_relocate_race_buffers(self):
        import struct
        import numpy as np
        from types import SimpleNamespace
        # A live VB, IB and two inline textures with one protected hole.
        out = bytearray(5120)
        struct.pack_into('<I', out, 8, 2048)
        struct.pack_into('<Q', out, 112, 144)
        struct.pack_into('<IIQQ', out, 160, 128, 64, 4352, 4608)
        struct.pack_into('<Q', out, 0x108, 320)
        struct.pack_into('<Q', out, 360, 400)
        struct.pack_into('<QI', out, 400+37*48, 4096, 160)
        struct.pack_into('<QI', out, 400+8*48, 4864, 256)
        for off, length, value in [(4096,160,1), (4352,128,2), (4608,64,3), (4864,256,4)]:
            out[off:off+length] = bytes([value])*length
        mask = np.zeros(4096, dtype=bool)
        mask[2560:3584] = True
        mask[2816:3072] = False
        out[2816:3072] = b'X'*256
        relocate = batch.compiler._reuse_retired_buffers
        saved = relocate(out, SimpleNamespace(_mesh_tbl=0), [0], mask, 4096)
        self.assertEqual(saved, 768)
        self.assertEqual(out[2816:3072], b'X'*256)
        for field, length, value in [(400+37*48,160,1), (168,128,2), (176,64,3), (400+8*48,256,4)]:
            off, = struct.unpack_from('<Q', out, field)
            self.assertEqual(off % 256, 0)
            self.assertEqual(out[off:off+length], bytes([value])*length)

    def test_selection(self):
        row = dict(notes='', missing='', default_color=2, colors=4)
        rows = {'b': row, 'a': row}
        self.assertEqual(batch.selection(['b', 'a@4', 'b@2'], rows), [('a', 4), ('b', 2)])
        for tokens in ([], ['../a'], ['a@0'], ['a@5'], ['a@'], ['a@2', 'a@3'], ['a@-1']):
            with self.assertRaises(ValueError):
                batch.selection(tokens, rows)
        with self.assertRaises(ValueError):
            batch.selection(['a'], {'a': dict(row, missing='wheel/race')})

    def test_cache_requires_all_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for name in batch.FILES:
                path = root/name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(name.encode())
                files[name] = {'sha256': hashlib.sha256(name.encode()).hexdigest()}
            batch.write_json(root/'report.json', dict(key='old', files=files))
            self.assertTrue(batch.valid_result(root, 'old'))
            self.assertFalse(batch.valid_result(root, 'new'))
            (root/'race/wheel').write_bytes(b'corrupt')
            self.assertFalse(batch.valid_result(root, 'old'))

    def test_no_partial_volume_or_lost_success(self):
        from modkit.config import load_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'runtime.zip').write_bytes(b'not-a-real-runtime')
            (root / 'registry').mkdir()
            (root / 'registry' / 'id_allocations.json').write_text('{}', encoding='utf-8')
            (root / 'variations.json').write_text(json.dumps(dict(items=[dict(var_index=1)])), encoding='utf-8')
            (root / 'report.json').write_text(json.dumps(dict(
                physics_gaps=['drivetrain'], deferred_scene_issues=[], files={})), encoding='utf-8')
            spec = dict(ir_dir=tmp, man={}, car_id=1)
            cfg = load_config(overrides={
                'workspace.root': str(root),
                'build.dir': str(root / 'out'),
                'registry.dir': str(root / 'registry'),
                'runtime.pack': str(root / 'runtime.zip'),
                'packs.dir': str(root / 'packs'),
            })
            with (patch.object(batch, 'get_config', return_value=cfg),
                  patch.object(batch, 'compiler_hash', return_value='hash'),
                  patch.object(batch, 'sha256_file', return_value='hash'),
                  patch.object(batch, 'binding_hashes', return_value=('idx', 'eboot')),
                  patch.object(batch.runtime_pack, 'load', return_value={}),
                  patch.object(batch, 'vehicle', side_effect=[ValueError('bad mesh'), spec]),
                  patch.object(batch, 'wheel_specs', return_value=[]),
                  patch.object(batch, 'compile_one', return_value=(root, 'built')),
                  patch.object(batch_volume, 'assemble') as assemble):
                report = batch.run([('a', 1), ('b', 1)], root / 'runtime.zip', [], True)
            self.assertFalse(report['complete'])
            self.assertEqual([r['status'] for r in report['cars']], ['failed', 'built'])
            self.assertIn('bad mesh', report['cars'][0]['error'])
            self.assertEqual(report['cars'][1]['physics_gaps'], ['drivetrain'])
            assemble.assert_not_called()
            saved = json.loads(next((root / 'out/batch/runs').glob('*/batch.json')).read_text())
            self.assertFalse(saved['deployed'])

    def test_published_slots_cannot_collide(self):
        installed = dict(cars={'a__gt5': dict(model_code='90000001')}, inserted_vfs_slots={'other': 1})
        with patch.object(batch_volume.writer, 'mph_slot_index', return_value=(1, False)):
            with self.assertRaisesRegex(ValueError, 'collision'):
                batch_volume.allocate(None, [dict(label='a')], ['info'], installed)
