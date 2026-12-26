# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Public ``compile_gt7`` expansion for admissible ``gt4-target-1`` IRs.

The adapter consumes validated GT4 target IR through ``vehicle_input.load_vehicle``
and feeds the shared ``compile_gt7.build_preview`` row compiler, model payload
plumbing, final PVFS assembly and admission checks. It reuses existing GT7
brand rows when present (for example Mercedes-Benz) and creates a new brand
only from explicit source brand metadata and a decoded source logo.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

from modkit.config import get_config
from modkit.formats.gt7 import dmsb_writer as db
from modkit.formats.gt7 import vfs as pvfs
from modkit.formats.gt7 import vfs_writer
from modkit.packs import get_pack
from modkit.registry.build_registry import allocate_gt4_targets, iter_gt4_target_roots
from modkit.targets.gt7 import compile_gt7 as gt
from modkit.targets.gt7 import engine_audio, gt4_vehicle, logo_compiler, six_car, stock_import
from modkit.targets.gt7.vehicle_input import load_vehicle


def _load_manifest(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'deploy_manifest.json'
    return json.loads(path.read_text(encoding='utf-8')), path


def _words(slots):
    return {int(s) >> 5 for s in slots}


def _block(slots):
    out = set()
    for slot in slots:
        base = (int(slot) >> 5) << 5
        out.update(range(base, base + 32))
    return out


def _audio_signature(manifest, physics):
    hashes = manifest.get('file_sha256') or {}
    return (
        int((physics.get('engine') or {}).get('sound_id') or -1),
        json.dumps(manifest.get('audio_sources') or {}, sort_keys=True),
        hashes.get('audio/engine.engn'), hashes.get('audio/exhaust.engn'),
    )


class Gt4TargetExpansion(six_car.Expansion):
    """Compile GT4 target IRs through ``compile_gt7.build_preview`` hooks."""

    def __init__(self, run, *, ir_dirs, registry=None, pack=None, cfg=None,
                 runtime_pack_path=None, previous_manifest=None, previous_pvfs=None,
                 base_vfs=None, reserved_manifests=(), isolate_words=False,
                 tire_template_dir=None, descriptions_path=None, tag='[GT4]'):
        self.cfg = cfg or get_config()
        self.pack = pack or get_pack(required=True)
        self.runtime_pack_path = runtime_pack_path
        self.tire_template_dir = Path(tire_template_dir) if tire_template_dir else None
        self.descriptions = (
            json.loads(Path(descriptions_path).read_text(encoding='utf-8'))
            if descriptions_path is not None else {}
        )
        self.run = Path(run)
        self.run_id = self.run.name
        self.tag = tag
        self.isolate_words = bool(isolate_words)
        self.refresh_standard = False
        self.rebuilt = {}
        self.batch = {'cars': []}
        self.volume = {'brands': {}, 'cockpits': {}, 'model_codes': {}, 'audio': {}}
        self.brand_code = ''
        self.brand = {}
        self.brands = []
        self.logos = {}
        self.after_tables_bound = False
        self.brands_pack = self.pack.brands()
        self.languages = self.brands_pack['six_car_languages']
        if previous_manifest is None:
            raise ValueError('GT4 target expansion needs a previous preview manifest')
        self.old, self.previous_manifest_path = _load_manifest(previous_manifest)
        if previous_pvfs is None:
            index = (self.old.get('pvfs') or {}).get('index')
            if index:
                candidate = self.previous_manifest_path.parent / index
                if candidate.is_file():
                    previous_pvfs = candidate
        if previous_pvfs is None:
            raise ValueError('GT4 target expansion needs a previous plaintext PVFS preview')
        self.previous = pvfs.GT7Vfs.open(Path(previous_pvfs))
        self.preview = self.previous
        if isinstance(registry, (str, Path)):
            registry = json.loads(Path(registry).read_text(encoding='utf-8'))
        roots = iter_gt4_target_roots(ir_dirs)
        if not roots:
            raise ValueError('No gt4-target-1 IR directories supplied')
        if registry is None:
            records = allocate_gt4_targets(
                [root for root, _manifest in roots], allocated_ids=set(),
                allocated_labels=set(), allocated_mcs=set(), gt7_brands_norm=set())
            registry = {
                r['museum_uid']: {
                    **{k: r[k] for k in (
                        'orig_car_id', 'orig_label', 'orig_model_code', 'target_car_id',
                        'target_car_label', 'target_model_code', 'quality_tier',
                        'variant_category')},
                    'maker_code': r['maker_code'],
                } for r in records
            }
        self.registry = registry
        self.base_specs = []
        seen_labels = set()
        for root, _manifest in roots:
            spec = load_vehicle(root, registry, gen='gt4')
            if spec['label'] in seen_labels:
                raise ValueError(f'Duplicate GT4 target label {spec["label"]}')
            seen_labels.add(spec['label'])
            self.base_specs.append(spec)
        self.base_specs.sort(key=lambda s: s['ir_key'])

        self.base_vfs = base_vfs
        if self.base_vfs is None:
            archive = self.cfg.gt7.plaintext_archive
            if archive is None or not Path(archive).is_file():
                raise ValueError('GT4 target expansion needs a plaintext GT7 archive')
            self.base_vfs = pvfs.GT7Vfs.open(Path(archive))

        existing_paths = set(self.old.get('inserted_vfs_slots', {}))
        reserved = set(self.old.get('inserted_vfs_slots', {}).values())
        self.reserved_manifests = []
        for item in reserved_manifests or ():
            man, man_path = _load_manifest(item)
            self.reserved_manifests.append((man, man_path))
            existing_paths.update(man.get('inserted_vfs_slots', {}))
            reserved.update(man.get('inserted_vfs_slots', {}).values())
        self.existing_paths = existing_paths
        self.reserved = reserved
        self.all_words = set(_words(reserved))
        self.blocked = set(reserved) | (_block(reserved) if self.isolate_words else set())

        self.brand_metas = {}
        for spec in self.base_specs:
            meta = json.loads((Path(spec['ir_dir']) / 'brand.json').read_text(encoding='utf-8'))
            slug = str(meta.get('slug') or '')
            if slug != spec['maker_code']:
                raise ValueError(f'{spec["label"]}: brand metadata mismatch')
            prior = self.brand_metas.setdefault(slug, meta)
            if prior != meta:
                raise ValueError(f'{spec["label"]}: conflicting brand metadata for {slug}')

        # Determine which source brands already exist in the base GPB TUNER table.
        raw_gpb = self.base_vfs.read_node(self.base_vfs.lookup(gt.GPB_VFS_PATH)[2])
        _, entries = db.parse_gpb4_full(raw_gpb)
        tables = {name.split('/')[-1]: data for name, data in entries}
        tuner = db.DmsbEditor(tables['TUNER.dmsb'], 'TUNER.dmsb')
        self.base_tuner_slugs = {tuner.get_str(r, 8): r for r in tuner.rows}
        self.new_brand_meta = {}
        for slug, meta in sorted(self.brand_metas.items()):
            if slug in self.base_tuner_slugs:
                continue
            if not meta.get('asiabrand'):
                raise ValueError(
                    f'New GT4 brand {slug!r} requires asiabrand metadata in brand.json; '
                    'existing GT7 brands are reused automatically')
            self.new_brand_meta[slug] = meta
            self._allocate_brand_logos(slug, meta)

        self.model_codes = {}
        self._allocate_model_codes()
        self._allocate_sound_banks()
        self.shared_payloads = {}
        self.invisible_tire_model_id = None
        if any(stock_import.gt4_uses_invisible_tire(spec['phys']) for spec in self.base_specs):
            self._allocate_invisible_tire()
        self.tucked_tire_rows = []

    def _allocate_brand_logos(self, source_slug, meta):
        blocked = self.blocked
        while True:
            cand, paths, slots = vfs_writer.find_vacant_brand_slug(
                self.base_vfs, prefix=f'{source_slug}_gt4', include_2k=True,
                reserved_slots=blocked, max_attempts=10_000_000)
            cwords = _words(slots)
            if not self.isolate_words or (len(cwords) == len(slots) and not (cwords & self.all_words)):
                break
            blocked |= _block(slots) | set(slots)
        # Locate the source logo from the first car carrying this brand.
        ir = next(s['ir_dir'] for s in self.base_specs if s['maker_code'] == source_slug)
        logos = logo_compiler.compile_brand_logos_from_png(
            self.base_vfs, cand, str(Path(ir) / 'media/brand_logo.png'),
            template_slug='mazda', include_2k=True, orange_only=False)
        if set(logos) != set(paths):
            raise ValueError(f'GT4 brand logo paths disagree for {source_slug}')
        self.logos.update(logos)
        self.existing_paths.update(paths)
        self.reserved.update(slots)
        self.all_words |= _words(slots)
        self.blocked |= _block(slots) | set(slots)
        meta['_target_slug'] = cand
        meta['_logo_paths'] = sorted(logos)

    def _allocate_model_codes(self):
        for spec in self.base_specs:
            while True:
                cand, paths, slots = vfs_writer.find_vacant_car_model_code(
                    self.base_vfs, gen_prefix='94', start_hint=0,
                    suffixes=vfs_writer.CAR_VFS_SUFFIXES_CORE,
                    reserved_slots=self.blocked, max_attempts=1_000_000)
                cwords = _words(slots)
                if (not self.isolate_words
                        or (len(cwords) == len(slots) and not (cwords & self.all_words))):
                    break
                self.blocked |= _block(slots) | set(slots)
            self.model_codes[spec['ir_key']] = (cand, paths, slots)
            self.existing_paths.update(paths)
            self.reserved.update(slots)
            self.all_words |= _words(slots)
            self.blocked |= _block(slots) | set(slots)

    def _allocate_sound_banks(self):
        used_banks = set()
        for source_man in (self.old, *(man for man, _path in self.reserved_manifests)):
            for car in source_man.get('cars', {}).values():
                sb = (car.get('engine_refs') or {}).get('sound_bank_id')
                if sb:
                    used_banks.add(int(sb))
        groups = {}
        for spec in self.base_specs:
            sig = _audio_signature(spec['man'], spec['phys'])
            groups.setdefault(sig, []).append(spec)
        self.audio_banks = {}
        self.audio_owners = {}
        for sig in sorted(groups, key=lambda s: groups[s][0]['ir_key']):
            members = groups[sig]
            chosen = None
            for bank in range(96000, 99999):
                if bank in used_banks:
                    continue
                try:
                    if engine_audio.compatible_layout(bank) != 70141:
                        continue
                except ValueError:
                    continue
                paths = engine_audio.bank_paths(bank)
                if any(path in self.existing_paths for path in paths):
                    continue
                infos = [vfs_writer.mph_slot_index(self.base_vfs, path) for path in paths]
                if any(busy for _slot, busy in infos):
                    continue
                slots = [slot for slot, _busy in infos]
                if self.isolate_words:
                    if (len(_words(slots)) != len(slots)
                            or _words(slots) & self.all_words):
                        continue
                elif set(slots) & self.reserved:
                    continue
                chosen = bank
                self.existing_paths.update(paths)
                self.reserved.update(slots)
                self.all_words |= _words(slots)
                if self.isolate_words:
                    self.blocked |= _block(slots) | set(slots)
                used_banks.add(bank)
                break
            if chosen is None:
                raise RuntimeError('No vacant compatible GTES2 sound bank found')
            owner = members[0]['label']
            for index, member in enumerate(members):
                self.audio_banks[member['ir_key']] = chosen
                self.audio_owners[member['ir_key']] = None if index == 0 else owner

    def _allocate_invisible_tire(self):
        chosen = None
        for mid in range(9400, 10000):
            paths = (f'tire/hq/m{mid:04d}', f'tire/race/m{mid:04d}')
            if any(p in self.existing_paths for p in paths):
                continue
            infos = [vfs_writer.mph_slot_index(self.base_vfs, p) for p in paths]
            if any(busy for _slot, busy in infos):
                continue
            slots = [slot for slot, _busy in infos]
            if len(set(slots)) != len(slots):
                continue
            if self.isolate_words:
                if len(_words(slots)) != len(slots) or _words(slots) & self.all_words:
                    continue
            elif set(slots) & self.reserved:
                continue
            chosen = mid
            self.invisible_tire_model_id = mid
            self.existing_paths.update(paths)
            self.reserved.update(slots)
            self.all_words |= _words(slots)
            if self.isolate_words:
                self.blocked |= _block(slots) | set(slots)
            break
        if chosen is None:
            raise RuntimeError('No vacant tire/hq+race/mXXXX pair found for GT4 invisible tire')
        template_dir = self.tire_template_dir
        if template_dir is None and self.cfg.gt7.plaintext_archive:
            template_dir = Path(self.cfg.gt7.plaintext_archive).parent / 'tire-templates'
        for tier, vfs_path, fname in (
            ('hq', 'tire/hq/m0023', 'hq_m0023.4ldm'),
            ('race', 'tire/race/m0023', 'race_m0023.4ldm'),
        ):
            hit = self.base_vfs.lookup(vfs_path)
            if hit is not None and hit[2].uncompressed_size > 0:
                raw = self.base_vfs.read_node(hit[2])
            else:
                tpl = (template_dir / fname) if template_dir is not None else None
                if tpl is None or not tpl.is_file():
                    raise FileNotFoundError(
                        f'Missing native {vfs_path} template for invisible GT4 tire: {tpl}'
                    )
                raw = tpl.read_bytes()
            self.shared_payloads[f'tire/{tier}/m{chosen:04d}'] = (
                gt4_vehicle.compile_invisible_tire_model(raw)
            )

    def register(self, specs, cc, tuner, open_ed, save_ed, registry):
        existing = {tuner.get_str(r, 8): r for r in tuner.rows}
        existing_ids = {tuner.u32(r, 0) for r in tuner.rows}
        next_id = max(tuner.max_u32(0), 165) + 1
        self.brand_infos = {}
        for slug, meta in sorted(self.brand_metas.items()):
            if slug in existing:
                row = existing[slug]
                info = dict(
                    code=slug, slug=slug, tuner_id=tuner.u32(row, 0),
                    nation=tuner.u32(row, 0x10), names=meta.get('display_names', {}),
                    source_logo=meta.get('source_logo'), logo_paths=[],
                    registered=True, reused=True,
                )
            else:
                while next_id in existing_ids:
                    next_id += 1
                tuner_id = next_id
                next_id += 1
                existing_ids.add(tuner_id)
                target_slug = meta['_target_slug']
                info = dict(
                    code=slug, slug=target_slug, tuner_id=tuner_id,
                    nation=0, names=meta.get('display_names', {}),
                    source_logo=meta.get('source_logo'),
                    logo_paths=list(meta['_logo_paths']),
                    registered=False, reused=False,
                )
                # Nation is copied from the same template row used in after_tables.
                template = next((r for r in tuner.rows if tuner.get_str(r, 8) == 'mazda'), tuner.rows[0])
                info['nation'] = tuner.u32(template, 0x10)
            self.brand_infos[slug] = info
        self.brands = [self.brand_infos[s] for s in sorted(self.brand_infos)]
        self.brand = self.brands[0]
        self.brand_code = self.brand['code']

        for base_spec in self.base_specs:
            brand_info = self.brand_infos[base_spec['maker_code']]
            manifest = base_spec['man']
            phys = base_spec['phys']
            loc = base_spec['loc']
            engine = phys['engine']
            names_src = loc.get('names', {})
            en_name = (names_src.get('american') or {}).get('Name') or base_spec['ir_key']
            zh_name = ((names_src.get('big5') or {}).get('Name')
                       or (names_src.get('american') or {}).get('Name') or en_name)
            jp_name = (names_src.get('japanese') or {}).get('Name') or en_name
            tag = self.tag
            names = {
                'en_short': f'{en_name} {tag}', 'en_long': f'{en_name} {tag}',
                'cn_short': f'{zh_name} {tag}', 'cn_long': f'{zh_name} {tag}',
                'jp_short': f'{jp_name} {tag}', 'jp_long': f'{jp_name} {tag}',
            }
            summary = (f'{tag} {en_name} · {engine["layout"]} {engine["displacement"]} '
                       f'· {phys["chassis"]["mass_kg"]} kg')
            entry = self.descriptions.get(base_spec['ir_key'])
            if entry:
                required_langs = ('us', 'cn', 'tw', 'jp')
                desc_src = entry['desc']
                hist_src = entry['histories']
                brand_src = entry['intro_brand']
                used_src = entry['intro_used']
                for k in ('en', 'cn', 'tw', 'jp'):
                    if not str(desc_src.get(k) or '').strip():
                        raise ValueError(f'{base_spec["ir_key"]}: empty desc[{k!r}] in descriptions')
                for name_tbl, tbl in (
                    ('histories', hist_src),
                    ('intro_brand', brand_src),
                    ('intro_used', used_src),
                ):
                    for lang in required_langs:
                        val = tbl.get(lang)
                        if not val:
                            raise ValueError(f'{base_spec["ir_key"]}: empty {name_tbl}[{lang!r}] in descriptions')
                desc = {k: str(desc_src[k]) for k in ('en', 'cn', 'tw', 'jp')}
                histories = {lang: str(hist_src[lang]) for lang in required_langs}
                intro_brand = {lang: list(brand_src[lang]) for lang in required_langs}
                intro_used = {lang: list(used_src[lang]) for lang in required_langs}
                intro = intro_brand
            else:
                desc = {'en': summary, 'cn': summary, 'jp': summary}
                pages = [summary]
                intro = {lang: list(pages) for lang in ('us', 'cn', 'tw', 'jp')}
                intro_brand = intro
                intro_used = intro
                histories = {lang: summary for lang in ('us', 'cn', 'tw', 'jp')}
            bounds = manifest['models']['menu']['bounds']
            model_code = self.model_codes[base_spec['ir_key']][0]
            bank = self.audio_banks[base_spec['ir_key']]
            owner = self.audio_owners[base_spec['ir_key']]
            spec = {
                'ir_key': base_spec['ir_key'],
                'ir_dir': base_spec['ir_dir'],
                'phys': phys,
                'man': manifest,
                'loc': loc,
                'car_id': base_spec['car_id'],
                'label': base_spec['label'],
                'year': int(phys['year']),
                'price': int(phys['price_cr']),
                'default_color': int(base_spec['default_color']),
                'model_code': model_code,
                'suffix_mode': 'core',
                'private_bank': bank,
                'maker_id': brand_info['tuner_id'],
                'country_id': brand_info['nation'],
                'paint_index': 1,
                'dealer_colors': True,
                'lock_palette': True,
                'names': names,
                'desc': desc,
                'intro': intro,
                'intro_brand': intro_brand,
                'intro_used': intro_used,
                'histories': histories,
                'eng_meta': (
                    engine['displacement'].removesuffix('cc'), engine['layout'],
                    engine['valvetrain'], engine['aspiration'], engine['layout'],
                ),
                'preview_files': {'gt4_direct': True},
                'gt4_direct': True,
                'bbox_min': bounds[:3],
                'bbox_max': bounds[3:],
                'engine_refs': {'sound_bank_id': bank},
                'share_private_bank': bool(owner),
                'shared_bank_owner': owner,
                'stock_axles': {},
                'stock_tires': [],
                'controls': {},
                'gt4_brand': brand_info,
                'logical_target_model_code': base_spec.get('model_code'),
            }
            specs.append(spec)

    def localize(self, editor, lang):
        for info in self.brands:
            if info.get('reused'):
                continue
            meta = self.brand_metas[info['code']]
            slug = info['slug']
            editor.upsert('TunerName', 'TNN_' + slug, meta['tuner_names'][lang])
            editor.upsert('TunerName', 'TNN_SORT_' + slug, meta.get('tuner_sort', ''))
            profile = meta['brandcentral_profile'][lang]
            for field, value in zip(('HeadOffice', 'Founder', 'EstablishmentDate'), profile):
                editor.upsert('BrandCentralMuseum', slug.upper() + '_' + field, value)

    def after_tables(self, open_ed, save_ed):
        if self.after_tables_bound:
            return
        pending = [info for info in self.brands if not info.get('reused')]
        if pending:
            ed_tuner = open_ed('TUNER.dmsb')
            ed_asb = open_ed('AsiaBrand.dmsb')
            tuner_template = next((r for r in ed_tuner.rows if ed_tuner.get_str(r, 8) == 'mazda'), ed_tuner.rows[0])
            asb_template = next((r for r in ed_asb.rows if ed_asb.get_str(r, 8) == 'mazda'), ed_asb.rows[0])
            for info in pending:
                meta = self.brand_metas[info['code']]
                if any(ed_tuner.get_str(r, 8) == info['slug'] for r in ed_tuner.rows):
                    raise ValueError(f'GT4 brand slug already exists: {info["slug"]}')
                row = bytearray(tuner_template)
                ed_tuner.set_u32(row, 0x00, info['tuner_id'])
                ed_tuner.set_str(row, 0x08, info['slug'])
                ed_tuner.set_u32(row, 0x10, info['nation'])
                ed_tuner.set_u32(row, 0x14, 1)
                ed_tuner.set_str(row, 0x18, meta['display_names']['en'])
                ed_tuner.rows.append(row)
                used_asb = {ed_asb.u32(r, 0) for r in ed_asb.rows}
                asb_id = max([ed_asb.max_u32(0), 2021]) + 1
                while asb_id in used_asb:
                    asb_id += 1
                ab = meta['asiabrand']
                asb = bytearray(asb_template)
                ed_asb.set_u32(asb, 0x00, asb_id)
                ed_asb.set_str(asb, 0x08, info['slug'])
                ed_asb.set_str(asb, 0x10, str(ab.get('language', 'jp')))
                ed_asb.set_str(asb, 0x18, str(ab.get('region', 'asia')))
                ed_asb.set_u32(asb, 0x20, int(ab.get('country_code', 85)))
                ed_asb.set_u32(asb, 0x24, int(ab.get('order', 1)))
                ed_asb.set_f64(asb, 0x28, float(ab.get('lon', 0)))
                ed_asb.set_f64(asb, 0x30, float(ab.get('lat', 0)))
                ed_asb.set_u32(asb, 0x38, int(ab.get('year', 0)))
                ed_asb.set_str(asb, 0x48, str(ab.get('extra', '')))
                ed_asb.rows.append(asb)
                info['asiabrand_id'] = asb_id
                info['registered'] = True
            save_ed(ed_tuner)
            save_ed(ed_asb)
        lip_offsets = sorted({
            stock_import.gt4_tucked_tire_lip_mm(rim, diameter)
            for spec in self.base_specs
            if not stock_import.gt4_uses_invisible_tire(spec['phys'])
            for rim, _, _, diameter in stock_import.gt4_wheel_specs_from_physics(spec['phys'])
        })
        self.tucked_tire_rows = stock_import.ensure_tucked_tire_rows(
            open_ed, save_ed, lip_offsets, invisible_model_id=self.invisible_tire_model_id,
        )
        self.after_tables_bound = True

    def add_models(self, spec, payloads, reports):
        if not spec.get('gt4_direct'):
            return super().add_models(spec, payloads, reports)
        label = spec['label']
        mc = spec['model_code']
        ir_dir = Path(spec['ir_dir'])
        manifest = spec['man']
        directory = f'car/{mc[:4]}/{mc[4:]}'
        hq_body = (ir_dir / 'models/menu/body.mdl4').read_bytes()
        hq_wheel = (ir_dir / 'models/menu/wheel.mdl4').read_bytes()
        info = (ir_dir / 'models/menu/info').read_bytes()
        race_body = (ir_dir / 'models/lod/body.mdl4').read_bytes()
        race_wheel = (ir_dir / 'models/lod/wheel.mdl4').read_bytes()
        # An absent optional display must have no VFS entry. Keep the
        # reserved suffix in model-code allocation for stable path selection.
        thumb_png = ir_dir / 'media/thumbnail_gt7_1200x776.png'
        thumb_jpg = gt._encode_jpeg_1200x776(str(thumb_png))
        tmpl_thumb = self.base_vfs.read_node(self.base_vfs.lookup('car/0328/0001/thumbnail/73_00.img')[2])
        thumb_73 = logo_compiler.compile_thumbnail_73_img(tmpl_thumb, str(thumb_png))
        payloads.extend([
            (f'{directory}/hq/body', hq_body),
            (f'{directory}/hq/wheel', hq_wheel),
            (f'{directory}/race/body', race_body),
            (f'{directory}/race/wheel', race_wheel),
            (f'{directory}/info', info),
            (f'{directory}/thumbnail/used_00.jpg', thumb_jpg),
            (f'{directory}/thumbnail/73_00.img', thumb_73),
        ])
        man_models = manifest['models']
        gear = spec['phys']['gear']
        source_gear = spec['phys']['gt4_raw']['parts']['GEAR']
        short_fixed = (source_gear.get('geartype') == 0 and source_gear.get('Nshift') in (1, 2)
                       and not gear['auto_set'])
        reports[label] = {
            'car_id': spec['car_id'], 'model_code': mc, 'vfs_dir': directory,
            'donor_profile': manifest.get('donor_plan', {}).get('info'),
            'body_donor': manifest.get('donor_plan', {}).get('body'),
            'hq_mode': 'gt4_import',
            'body': dict(man_models['menu']['body']['stats'], output_size=len(hq_body),
                         sha256=hashlib.sha256(hq_body).hexdigest()),
            'race_body': dict(man_models['lod']['body']['stats'], output_size=len(race_body),
                              sha256=hashlib.sha256(race_body).hexdigest()),
            'wheel': dict(man_models['menu']['wheel']['stats'], output_size=len(hq_wheel),
                          sha256=hashlib.sha256(hq_wheel).hexdigest()),
            'race_wheel': dict(man_models['lod']['wheel']['stats'], output_size=len(race_wheel),
                               sha256=hashlib.sha256(race_wheel).hexdigest()),
            'info': {'output_size': len(info), 'sha256': hashlib.sha256(info).hexdigest(),
                     'bench_view': man_models['menu'].get('bench_view', False),
                     'view_report': man_models['menu'].get('view_report')},
            'meter': {'output_size': 0, 'omitted': True},
            'suffix_mode': 'core',
            'engine_refs': spec.get('engine_refs'),
            'stock_axles': spec.get('stock_axles'),
            'stock_tires': spec.get('stock_tires'),
            'controls': spec.get('controls'),
            'wheel_width_fallbacks': spec.get('wheel_width_fallbacks', []),
            'gt4_brand': spec.get('gt4_brand'),
            'gt4_topology': manifest.get('topology'),
            'gt4_limr': spec['phys']['gt4_limr'],
            'gt4_basic_kinematics': spec.get('gt4_basic_kinematics', False),
            'gt4_fixed_bumpstops': spec['phys'].get('gt4_fixed_bumpstops'),
            'gt4_arb_zero_preserved': spec['phys'].get('gt4_arb_zero_preserved'),
            'gt4_single_front_camber_gain': spec['phys'].get('gt4_single_front_camber_gain'),
            'gt4_fixed_short_gear': gear if short_fixed else None,
            'gt4_invisible_tire': bool(spec.get('gt4_invisible_tire', False)),
            'gt4_invisible_tire_model_id': (
                self.invisible_tire_model_id if spec.get('gt4_invisible_tire') else None
            ),
            'gt4_tire_lips_mm': spec['gt4_tire_lips_mm'],
            'gt4_vehicle_category': spec['phys'].get('vehicle_category'),
            'gt4_shift_fallback': spec['phys']['gear'].get('shift_pattern_fallback'),
            'gt4_unresolved': manifest.get('unresolved', []),
        }


def build_gt4_preview(ir_dirs, out_dir, *, registry=None, reference_pack=None,
                      plaintext_archive=None, runtime_pack_path=None,
                      previous_manifest=None, previous_pvfs=None,
                      reserved_manifests=(), isolate_words=False,
                      tire_template_dir=None, descriptions_path=None):
    """Build a standalone preview containing the reference baseline + GT4 IRs."""
    cfg = get_config()
    pack = get_pack(reference_pack, cfg, required=True)
    out_dir = Path(out_dir)
    if (out_dir / 'deploy_manifest.json').exists():
        raise ValueError(f'Output directory already contains a preview: {out_dir}')
    if previous_manifest is None:
        previous_manifest = cfg.test.six_checkpoint / 'deploy_manifest.json'
    old, _old_path = _load_manifest(previous_manifest)
    if runtime_pack_path is None:
        runtime_pack_path = cfg.runtime.pack
    if plaintext_archive is None:
        plaintext_archive = cfg.gt7.plaintext_archive
    exp = Gt4TargetExpansion(
        out_dir, ir_dirs=ir_dirs, registry=registry, pack=pack, cfg=cfg,
        runtime_pack_path=runtime_pack_path, previous_manifest=previous_manifest,
        previous_pvfs=previous_pvfs, base_vfs=pvfs.GT7Vfs.open(Path(plaintext_archive)),
        reserved_manifests=reserved_manifests, isolate_words=isolate_words,
        tire_template_dir=tire_template_dir, descriptions_path=descriptions_path,
    )
    sig = inspect.signature(gt.build_preview).parameters
    args = {k: old[k] for k in sig if k in old and k not in (
        'out_dir', 'published_manifest', 'reference_pack', 'plaintext_archive',
        'runtime_pack_path', 'expansion', 'ir_root',
    )}
    preview_models = pack.six_car().get('preview_models', {})
    args.update(
        out_dir=out_dir, reference_pack=str(pack.root), plaintext_archive=str(plaintext_archive),
        runtime_pack_path=str(runtime_pack_path), dealer_dialogue=True,
        source_swatches=True, preview_models=preview_models, expansion=exp,
    )
    manifest = gt.build_preview(**args)
    from modkit.targets.gt7 import admission
    report = admission.verify_preview(out_dir)
    return manifest, report


def main(argv=None):
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ir', '--ir-root', dest='ir_dirs', type=Path, action='append', required=True,
                        help='GT4 target IR directory or root containing gt4-target-1 dirs')
    parser.add_argument('--out', type=Path, required=True, help='new preview output directory')
    parser.add_argument('--registry', type=Path, help='id_allocations.json (otherwise allocate locally)')
    parser.add_argument('--reference-pack', help='local reference pack directory')
    parser.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS GT7 input')
    parser.add_argument('--runtime-pack', type=Path, help='version-bound runtime pack zip')
    parser.add_argument('--previous-manifest', type=Path, help='baseline preview deploy_manifest.json')
    parser.add_argument('--previous-pvfs', type=Path, help='baseline preview gt.pvfs')
    parser.add_argument('--reserved-manifest', type=Path, action='append', default=[],
                        help='extra preview manifest whose inserted slots must be avoided')
    parser.add_argument('--descriptions', type=Path,
                        help='optional local JSON file containing GT4 vehicle descriptions and dealer dialogues')
    parser.add_argument('--isolate-words', action='store_true',
                        help='give every new path a disjoint 32-slot index word (conservative allocation)')
    args = parser.parse_args(argv)
    manifest, report = build_gt4_preview(
        args.ir_dirs, args.out, registry=args.registry, reference_pack=args.reference_pack,
        plaintext_archive=args.plaintext_archive, runtime_pack_path=args.runtime_pack,
        previous_manifest=args.previous_manifest, previous_pvfs=args.previous_pvfs,
        reserved_manifests=args.reserved_manifest, isolate_words=args.isolate_words,
        descriptions_path=args.descriptions,
    )
    print(f"GT4 preview written: {args.out} ({len(manifest.get('cars', {}))} cars)")
    print(f"ADMISSION OK: {report['cars']} cars, {report['inserted']} inserted paths")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
