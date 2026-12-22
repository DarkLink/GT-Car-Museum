# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Stage a six-car plaintext PVFS preview alongside a baseline checkpoint.

The public path outputs plaintext payloads, PVFS preview archives, a structured
localization_patch.json, and a shop catalog. Encrypted overlays and RT05
editing remain outside the public tree.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
import shutil

from modkit.config import ConfigError, get_config
from modkit.formats.gt7 import vfs as pvfs
from modkit.packs import get_pack
from modkit.paths import binding_hashes, sha256_file
from modkit.targets.gt7 import batch as b, brand_preview, runtime_pack
from modkit.targets.gt7 import compile_gt7 as gt

FILES = b.FILES


def _manifest_from_baseline(args, cfg):
    if getattr(args, 'published_manifest', None):
        path = Path(args.published_manifest)
        return path if path.is_file() else path / 'deploy_manifest.json'
    if getattr(args, 'baseline_checkpoint', None):
        path = Path(args.baseline_checkpoint)
        return path if path.is_file() else path / 'deploy_manifest.json'
    path = cfg.test.six_checkpoint
    if path.suffix.lower() == '.json':
        return path
    return path / 'deploy_manifest.json'


def _previous_pvfs(args):
    value = getattr(args, 'previous_pvfs', None)
    return Path(value) if value else None


class Expansion:
    def __init__(self, run, *, pack=None, cfg=None, runtime_pack_path=None,
                 previous_manifest=None, previous_pvfs=None):
        self.cfg = cfg or get_config()
        self.pack = pack or get_pack(required=True)
        self.run = Path(run)
        self.run_id = self.run.name
        self.batch = b.read_json(self.run / 'batch.json')
        self.volume = self.batch['volume']
        self.refresh_standard = any(
            c.get('layout_version', 0) >= 4 for c in self.volume.get('cockpits', {}).values()
        )
        self.rebuilt = {}
        manifest_path = Path(previous_manifest) if previous_manifest else (
            self.cfg.test.six_checkpoint / 'deploy_manifest.json'
        )
        if manifest_path.is_dir():
            manifest_path = manifest_path / 'deploy_manifest.json'
        if not manifest_path.is_file():
            raise ConfigError(f'baseline checkpoint manifest not found: {manifest_path}')
        self.previous_manifest_path = manifest_path
        self.old = b.read_json(manifest_path)
        runtime_path = Path(runtime_pack_path) if runtime_pack_path else self.cfg.runtime.pack
        if not runtime_path.is_file():
            raise ConfigError(f'runtime pack not found: {runtime_path}')
        expected_runtime = sha256_file(runtime_path)
        if not self.batch.get('complete') or self.batch.get('runtime') != expected_runtime:
            raise ValueError('Incomplete or stale preview')
        preview_dir = self.run / 'preview'
        for filename, digest in self.volume.get('sha256', {}).items():
            path = preview_dir / filename
            if not path.is_file() or sha256_file(path).lower() != str(digest).lower():
                raise ValueError(filename)
        self.preview = pvfs.GT7Vfs.open(preview_dir / 'gt.pvfs')
        self.previous = None
        if previous_pvfs is not None:
            self.previous = pvfs.GT7Vfs.open(previous_pvfs)
        brands = self.volume.get('brands', {})
        if len(brands) != 1:
            raise ValueError('Expected one new manufacturer brand in preview volume')
        self.brand_code, self.brand = next(iter(brands.items()))
        self.logos = {k: self.payload(self.preview, k) for k in self.brand['logos']}
        self.brands_pack = self.pack.brands()
        self.languages = self.brands_pack['six_car_languages']

    @staticmethod
    def payload(vfs, path):
        return vfs.read_node(vfs.lookup(path)[2])

    def register(self, specs, cc, tuner, open_ed, save_ed, registry):
        eu = open_ed('EuropeBrand.dmsb')
        if any(tuner.get_str(r, 8) == self.brand['slug'] for r in tuner.rows):
            raise ValueError('Duplicate brand')
        locations = self.brands_pack.get('locations_raw') or {}
        if self.brand_code not in locations:
            raise ValueError(f'Brand location missing for {self.brand_code}')
        info = brand_preview.register(
            tuner, eu, self.brand_code, self.brand['slug'],
            dict(display_names=self.brand['names']), self.old,
            location=tuple(locations[self.brand_code]),
        )
        for field in ('nation', 'tuner_id', 'europe_brand_id'):
            if info[field] != self.brand[field]:
                raise ValueError('Brand identity mismatch')
        self.brand.update(info, registered=True)
        save_ed(eu)
        makers = {tuner.get_str(r, 8): (tuner.u32(r, 0), tuner.u32(r, 16)) for r in tuner.rows}
        ids = {cc.u32(r, 0) for r in cc.rows} | {s['car_id'] for s in specs}
        labels = {cc.get_str(r, 8) for r in cc.rows} | {s['label'] for s in specs}
        for item in self.batch['cars']:
            key = item['label']
            folder = Path(item['path'])
            report = b.read_json(folder / 'report.json')
            spec = b.load_vehicle(Path(report['source_manifest']).parent, registry)
            if (not b.valid_result(folder, item['key']) or spec['ir_key'] != key or
                    spec['car_id'] != item['car_id'] or item['physics_gaps'] or
                    spec['label'] in labels or spec['car_id'] in ids or
                    report['files']['race/body']['size'] >= b.compiler.PROJECT_RACE_BODY_BUDGET):
                raise ValueError(f'Unverified or conflicting vehicle {key}')
            ids.add(spec['car_id'])
            labels.add(spec['label'])
            phys = spec['phys']
            maker = phys['maker_code']
            mid, nation = makers[self.brand['slug'] if maker == self.brand_code else maker]
            engine = phys['engine']
            from modkit.targets.gt7.vehicle_history import localized
            names, desc, intro, histories = {}, {}, {}, {}
            cache_root = self.cfg.gt5.cache_dir
            for lang, src in self.languages.items():
                name = spec['loc']['gt7_target_names'][src]
                prefix = 'cn' if lang == 'tw' else ('en' if lang == 'us' else lang)
                names[prefix + '_short'] = name['short_name']
                names[prefix + '_long'] = name['name']
                desc[prefix] = name['name'] + ' · ' + engine['layout'] + ' ' + engine['displacement']
                histories[lang], intro[lang] = localized(
                    cache_root / 'raw/description/gt5', key, lang, pack=self.pack)
            spec.update(model_code=self.volume['model_codes'][key], preview_files=report['files'],
                        private_bank=self.volume['audio'][key]['sound_bank_id'], maker_id=mid,
                        country_id=nation, paint_index=item['color'], dealer_colors=False, lock_palette=True,
                        names=names, desc=desc, intro=intro, histories=histories,
                        eng_meta=(engine['displacement'].removesuffix('cc'), engine['layout'],
                                  engine['valvetrain'], engine['aspiration'], engine['layout']))
            palettes = [report['files'][k]['stats'].get('dealer_indices') for k in ('hq/body', 'race/body')]
            if palettes[0] != palettes[1]:
                raise ValueError('Dealer colour disagreement between levels')
            if palettes[0]:
                spec['dealer_colors'] = True
            specs.append(spec)
            print('Register', key, spec['car_id'], mid, nation, flush=True)

    def localize(self, editor, lang):
        brands = self.brands_pack
        slug = self.brand['slug']
        editor.upsert('TunerName', 'TNN_' + slug, self.brand['names'][self.languages[lang]])
        editor.upsert('TunerName', 'TNN_SORT_' + slug, brands.get('lotus_tuner_sort', ''))
        profile = brands['lotus_brandcentral'][lang]
        for field in ('HeadOffice', 'Founder', 'EstablishmentDate'):
            editor.upsert('BrandCentralMuseum', slug.upper() + '_' + field, profile[field])

    def add_models(self, spec, payloads, reports):
        label = spec['label']
        code = spec['model_code']
        directory = f'car/{code[:4]}/{code[4:]}'
        source = self.preview if 'preview_files' in spec else self.previous
        if source is None:
            raise ConfigError('previous plaintext PVFS archive is required for non-refreshed baseline models; '
                              'supply --previous-pvfs or use --cockpits')
        cabin = self.volume.get('cockpits', {}).get(spec['ir_key'])
        names = (*FILES, 'interior') if cabin else FILES
        if cabin and cabin.get('meter'):
            names += ('meter',)
        for name in names:
            path = directory + '/' + name
            data = self.payload(source, path)
            if source is self.previous and name == 'hq/body' and self.volume.get('cockpits'):
                stats = self.old['cars'][label]['body']
                data = b.compiler.build_body_proxies(data, stats, True, root=spec['ir_dir'])
                stats['output_size'] = len(data)
            payloads.append((path, data))
        if 'preview_files' not in spec:
            reports[label] = self.old['cars'][label]
        else:
            files = spec['preview_files']
            reports[label] = dict(car_id=spec['car_id'], model_code=code, vfs_dir=directory,
                                  cockpit=cabin, hq_mode='batch', body=files['hq/body']['stats'],
                                  race_body=files['race/body']['stats'], wheel=files['hq/wheel']['stats'],
                                  race_wheel=files['race/wheel']['stats'], suffix_mode='core',
                                  engine_refs=spec['engine_refs'], stock_axles=spec['stock_axles'],
                                  stock_tires=spec['stock_tires'], controls=spec['controls'])


def cockpit_preview(run, *, pack=None, cfg=None, runtime_pack_path=None,
                    previous_manifest=None, plaintext_archive=None):
    from modkit.targets.gt7.batch_volume import assemble
    cfg = cfg or get_config()
    pack = pack or get_pack(required=True)
    run = Path(run)
    report = b.read_json(run / 'batch.json')
    runtime_path = Path(runtime_pack_path) if runtime_pack_path else cfg.runtime.pack
    if not report.get('complete') or not report.get('audio') or report.get('runtime') != sha256_file(runtime_path):
        raise ValueError('Need verified source preview with sound')
    for item in report['cars']:
        if not b.valid_result(Path(item['path']), item['key']):
            raise ValueError('Stale vehicle bundle')
    runtime = runtime_pack.load(runtime_path, *binding_hashes(cfg))
    target = run.parent / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    target.mkdir()
    report['base_run'] = run.name
    baseline = Path(previous_manifest) if previous_manifest else cfg.test.six_checkpoint / 'deploy_manifest.json'
    report['volume'] = assemble(target, report['cars'], FILES, runtime, baseline=baseline,
                                interiors=True, pack=pack, plaintext_archive=plaintext_archive)
    b.write_json(target / 'batch.json', report)
    print('Cockpit preview', target, flush=True)
    return target


def stage(run, out, *, pack=None, cfg=None, runtime_pack_path=None, previous_manifest=None,
          previous_pvfs=None, plaintext_archive=None, ir_root=None):
    cfg = cfg or get_config()
    pack = pack or get_pack(required=True)
    expansion = Expansion(run, pack=pack, cfg=cfg, runtime_pack_path=runtime_pack_path,
                          previous_manifest=previous_manifest, previous_pvfs=previous_pvfs)
    base = expansion.old
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cache_src = cfg.build.dir / 'vacant_slots_cache.json'
    if cache_src.is_file():
        shutil.copyfile(cache_src, out / 'vacant_slots_cache.json')
    sig = inspect.signature(gt.build_preview).parameters
    args = {k: base[k] for k in sig if k in base and k not in (
        'out_dir', 'published_manifest', 'reference_pack', 'plaintext_archive',
        'runtime_pack_path', 'expansion', 'ir_root',
    )}
    runtime_path = Path(runtime_pack_path) if runtime_pack_path else cfg.runtime.pack
    preview_models = pack.six_car().get('preview_models', {})
    args.update(
        out_dir=out,
        ir_root=ir_root,
        reference_pack=str(pack.root),
        plaintext_archive=plaintext_archive,
        runtime_pack_path=runtime_path,
        dealer_dialogue=True,
        source_swatches=True,
        preview_models=preview_models,
        expansion=expansion,
    )
    gt.build_preview(**args)
    verify(run, out, pack=pack, cfg=cfg, runtime_pack_path=runtime_path,
           previous_manifest=previous_manifest, previous_pvfs=previous_pvfs,
           plaintext_archive=plaintext_archive)


def _final_map(patch, lang, table):
    final = {}
    for op in patch['languages'][lang][table]:
        final[(op['category'], op['key'])] = op['value']
    return final


def verify(run, out, *, pack=None, cfg=None, runtime_pack_path=None,
           previous_manifest=None, previous_pvfs=None, plaintext_archive=None, manifest=None):
    cfg = cfg or get_config()
    pack = pack or get_pack(required=True)
    out = Path(out)
    obj = Expansion(run, pack=pack, cfg=cfg, runtime_pack_path=runtime_pack_path,
                    previous_manifest=previous_manifest, previous_pvfs=previous_pvfs)
    meta = b.read_json(Path(manifest) if manifest else out / 'deploy_manifest.json')
    pvfs_rel = meta.get('pvfs', {}).get('index')
    if not pvfs_rel:
        raise ValueError('Manifest has no plaintext PVFS index')
    index_path = out / pvfs_rel
    vfs = pvfs.GT7Vfs.open(index_path)
    if sha256_file(index_path) != meta['pvfs']['index_sha256']:
        raise ValueError('PVFS index hash mismatch')
    for rel, digest in meta['pvfs'].get('volume_sha256', {}).items():
        vol = out / 'preview' / rel
        if not vol.is_file() or sha256_file(vol) != digest:
            raise ValueError(f'PVFS volume hash mismatch: {rel}')
    expected_cars = len(pack.six_car().get('six_cars', []))
    if len(meta['cars']) != expected_cars or len(meta.get('source_swatches', {})) != expected_cars:
        raise ValueError(f'Expected {expected_cars} cars and palettes')
    paths = meta['inserted_vfs_slots']
    old = obj.old.get('inserted_vfs_slots', {})
    new = obj.volume.get('slots', {})
    if old or new:
        if set(paths) != set(old) | set(new) or set(old) & set(new) or len(set(paths.values())) != len(paths):
            raise ValueError('Resource overlap')
    rebuilt = meta.get('rebuilt_models', {})
    if obj.refresh_standard or rebuilt:
        expected_rebuilt = {path for path in old if path.endswith(('/body', '/wheel'))}
        if set(rebuilt) != expected_rebuilt or len(expected_rebuilt) != 8:
            raise ValueError('Incomplete Standard model rebuild')
    from modkit.targets.gt7.audit_overlay import geometry
    from modkit.targets.gt7.surface_audit import lamps
    race_reports = {c['vfs_dir'] + '/race/body': c['race_body'] for c in meta['cars'].values()}
    for path in paths:
        hit = vfs.lookup(path)
        if hit is None:
            raise ValueError('Missing inserted path: ' + path)
        data = vfs.read_node(hit[2])
        if path in race_reports:
            lamps(b.compiler.gt7_mdl4.parse_mdl4(data), race_reports[path], race=True)
        if path in rebuilt:
            if hashlib.sha256(data).hexdigest() != rebuilt[path]:
                raise ValueError('Rebuilt model mismatch: ' + path)
            if path.endswith(('/body', '/wheel')):
                geometry(data)
        elif path in new:
            expected = obj.payload(obj.preview, path)
            if data != expected:
                raise ValueError('Payload mismatch: ' + path)
            if path.endswith(('/body', '/wheel', '/interior')):
                geometry(data)
        elif obj.previous is not None and path in old:
            expected = obj.payload(obj.previous, path)
            if path.endswith('/hq/body'):
                labels = [k for k, c in obj.old.get('cars', {}).items() if c['vfs_dir'] + '/hq/body' == path]
                if labels:
                    label = labels[0]
                    if meta['cars'][label]['body'].get('source_hulls'):
                        root = Path(obj.old['cars'][label].get('ir_dir', cfg.ir.roots[0] / 'gt5' / label.removesuffix('__gt5')))
                        expected = b.compiler.build_body_proxies(expected, obj.old['cars'][label]['body'], True, root=root)
            elif path.endswith('/info'):
                matches = [c for c in meta['cars'].values() if c['vfs_dir'] + '/info' == path]
                if matches and matches[0]['race_body'].get('derived_head_boxes'):
                    from modkit.targets.gt7.source_lights import bind_head_geometry
                    race_hit = vfs.lookup(matches[0]['vfs_dir'] + '/race/body')
                    expected = bind_head_geometry(expected, vfs.read_node(race_hit[2]),
                                                  matches[0]['race_body']['light_states'])
            if data != expected:
                raise ValueError('Payload mismatch: ' + path)
    print(len(paths), 'verified inserts')

    # Shop catalog check
    shop_path = out / meta.get('shop_catalog', {}).get('file', 'shop_catalog_1710.json')
    shop = b.read_json(shop_path)['used_car_dealer']['online_car_shop']['cars']
    base_shop = b.read_json(out / 'shop_catalog_1710.json.bak')['used_car_dealer']['online_car_shop']['cars']
    if shop[expected_cars:] != base_shop or len({x['id'] for x in shop}) != len(shop):
        raise ValueError('Unexpected shop change')
    if {x['car_parameter']['car_label'] for x in shop[:expected_cars]} != set(meta['cars']):
        raise ValueError('Shop mismatch')

    # Publisher/catalog tables in the modified GPB
    db = gt.gt7_dmsb_writer
    tables = {k.split('/')[-1]: v for k, v in db.parse_gpb4_full(vfs.read_node(vfs.lookup(gt.GPB_VFS_PATH)[2]))[1]}

    def editor(k):
        return db.DmsbEditor(tables[k + '.dmsb'], k)

    def by_label(k, field=8):
        ed = editor(k)
        return {ed.get_str(r, field): r for r in ed.rows}

    cc = editor('CarCodeList')
    ids = [cc.u32(r, 0) for r in cc.rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate vehicle IDs')
    cars, wheels, engines = by_label('CarCodeList'), by_label('NormalWHEEL'), by_label('ENGINE', 16)
    models = by_label('MODEL_INFO')
    variants = by_label('VARIATION_CARLIST')
    perf = editor('PerformanceInfo')
    for label, spec in meta['cars'].items():
        if (cc.u32(models[spec['model_code']], 16) != spec['car_id']
                or cc.u32(variants[label], 0) != spec['car_id']
                or not any(perf.u32(r, 16) == spec['car_id'] and perf.get_str(r, 24) == label for r in perf.rows)):
            raise ValueError('Model, palette or performance link: ' + label)
        if (cc.u32(cars[label], 0) != spec['car_id']
                or cc.u32(wheels[label], 20) != int(spec['model_code'])
                or cc.u32(engines[label], 0x244) != spec['engine_refs']['sound_bank_id']):
            raise ValueError(label)
    brand = meta.get('lotus_manufacturer')
    if brand:
        for k, id_key in [('TUNER', 'tuner_id'), ('EuropeBrand', 'europe_brand_id')]:
            if cc.u32(by_label(k)[brand['slug']], 0) != brand[id_key]:
                raise ValueError('Maker mismatch')

    # Localization patch checks
    patch = b.read_json(out / meta.get('localization_patch', {}).get('file', 'localization_patch.json'))
    tag = pack.localization()['generation_tag']
    brands_pack = pack.brands()
    for lang in obj.languages:
        common = _final_map(patch, lang, 'common')
        dsc = _final_map(patch, lang, 'car_description')
        for label in meta['cars']:
            long_name = common.get(('CarNameLong', 'CNL_' + label), '')
            if tag not in long_name:
                raise ValueError('Localization mismatch ' + lang + ' ' + label)
            if ('DescriptionCatch', 'DSC_' + label) not in dsc:
                raise ValueError('Missing description ' + label)
        slug = obj.brand['slug']
        if not any(k == 'TNN_' + slug and v for (cat, k), v in common.items() if cat == 'TunerName'):
            raise ValueError('Missing manufacturer ' + lang)
        if meta.get('batch_run'):
            profile = brands_pack['lotus_brandcentral'][lang]
            for field in ('HeadOffice', 'Founder', 'EstablishmentDate'):
                if not common.get(('BrandCentralMuseum', slug.upper() + '_' + field)):
                    raise ValueError('Missing brand field ' + field)
                if any(s.get('cockpit', {}).get('auxiliary') for s in meta['cars'].values()):
                    if not common.get(('BrandCentralMuseum', meta['dome_manufacturer']['slug'].upper() + '_' + field)):
                        raise ValueError('Missing new manufacturer field ' + field)
    print('Verified plaintext PVFS preview, shop, catalog links, and localization patch')


def _resolve_run(value, build_dir):
    path = Path(value)
    if path.is_dir():
        return path
    for base in (Path(build_dir) / 'batch/runs' / str(value), build_dir / 'runs' / str(value)):
        if base.is_dir():
            return base
    raise FileNotFoundError(f'batch run not found: {value}')


def main(argv=None):
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch_run', help='batch run ID or directory')
    parser.add_argument('output', help='diagnostic output name (alphanumeric)')
    parser.add_argument('--cockpits', action='store_true')
    parser.add_argument('--out-dir', type=Path, help='explicit final output directory')
    parser.add_argument('--build-dir', type=Path, help='build root containing batch/runs (default: build.dir)')
    parser.add_argument('--published-manifest', type=Path, help='baseline checkpoint manifest')
    parser.add_argument('--baseline-checkpoint', type=Path, help='baseline checkpoint directory')
    parser.add_argument('--previous-pvfs', type=Path, help='plaintext PVFS of the previous overlay state')
    parser.add_argument('--reference-pack', help='local non-public reference pack')
    parser.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS GT7 input')
    parser.add_argument('--runtime-pack', type=Path, help='runtime pack path')
    parser.add_argument('--ir-root', type=Path, help='IR root for baseline vehicles')
    args = parser.parse_args(argv)
    if not args.output.isalnum():
        parser.error('Expected a simple alphanumeric output name')
    pack = get_pack(args.reference_pack, cfg, required=True)
    build_root = cfg.ensure_output_path(args.build_dir or cfg.build.dir, label='six build dir')
    run = _resolve_run(args.batch_run, build_root)
    previous_manifest = _manifest_from_baseline(args, cfg)
    runtime_path = args.runtime_pack or cfg.runtime.pack
    if args.cockpits:
        run = cockpit_preview(run, pack=pack, cfg=cfg, runtime_pack_path=runtime_path,
                              previous_manifest=previous_manifest,
                              plaintext_archive=args.plaintext_archive)
    if args.out_dir is not None:
        out = cfg.ensure_output_path(args.out_dir, label='six output')
    else:
        out = cfg.ensure_output_path(cfg.workspace.diagnostics / args.output, label='six output')
    stage(run, out, pack=pack, cfg=cfg, runtime_pack_path=runtime_path,
          previous_manifest=previous_manifest, previous_pvfs=args.previous_pvfs,
          plaintext_archive=args.plaintext_archive, ir_root=args.ir_root)


if __name__ == '__main__':
    main()
