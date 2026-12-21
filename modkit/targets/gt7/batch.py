# SPDX-License-Identifier: GPL-2.0-only
# Copyright (C) 2026 DarkLink (https://github.com/DarkLink/)
"""Prepare selected GT5 stock vehicles offline. No live game writes.

Public previews are written as plaintext PVFS archives; inputs are explicit
configuration/CLI paths plus a user-supplied plaintext GT7 archive and local
reference pack.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

from modkit.config import get_config
from modkit.paths import binding_hashes, resolve_output, sha256_file
from modkit.targets.gt7 import runtime_pack
from modkit.targets.gt7.single_vehicle import gt, compiler, compile_models, audit_scenes
from modkit.targets.gt7.stock_import import wheel_specs
from modkit.targets.gt7.vehicle_input import load_vehicle, chassis_offsets, physics_gaps
from modkit.frontends.gt5 import export_ir

FILES = (*runtime_pack.MODELS, 'info', 'thumbnail/73_00.img', 'thumbnail/used_00.jpg')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def candidates(queue_path=None):
    cfg = get_config()
    queue = Path(queue_path) if queue_path is not None else (cfg.build.dir / 'stock_queue.csv')
    if not queue.exists():
        from modkit.targets.gt7.stock_queue import main as stock_queue_main
        stock_queue_main()
    with queue.open(encoding='utf-8-sig', newline='') as f:
        return {r['label']: r for r in csv.DictReader(f)}


def shortlist(rows, all_variants=False):
    return [r for r in rows.values() if (all_variants or r['category'] == 'official_unique')
            and not (r['notes'] or r['missing'])]


def selection(tokens, rows):
    jobs = {}
    for token in tokens:
        label, sep, value = token.partition('@')
        if Path(label).name != label or label in (".", "..") or label not in rows or (sep and not value.isdecimal()):
            raise ValueError(f'Unknown selection {token!r}, expected LABEL or LABEL@COLOR')
        row = rows[label]
        if row['notes'] or row['missing']:
            raise ValueError(f"{label}: {row['notes']} {row['missing']}")
        color = int(value if sep else row['default_color'])
        if not 1 <= color <= int(row["colors"]) or (label in jobs and jobs[label] != color):
            raise ValueError(f'Choose one available variation per car: {label}')
        jobs[label] = color
    if not jobs:
        raise ValueError('An explicit selection is required')
    return sorted(jobs.items())


@lru_cache(maxsize=1)
def exporter(ir):
    reader = export_ir.Gt5ArchiveReader()
    reader.ensure_indexes()
    files = export_ir.VehicleFiles(reader)
    shared = export_ir.archive_shared(reader, files, Path(ir))
    db = export_ir.Gt5SpecDb.load(reader=reader, cache_raw_dir=shared)
    return db, reader, files


def vehicle(label, registry, roots, *, fallback_ir=None):
    for base in roots:
        path = Path(base) / 'gt5' / label
        if (path / 'manifest.json').is_file():
            return load_vehicle(path, registry)
    ir = Path(fallback_ir) if fallback_ir is not None else get_config().build.dir / 'batch/ir'
    db, reader, files = exporter(ir)
    path = export_ir.export_car_ir(label, db, reader, registry, ir_root=ir, source_index=files)
    return load_vehicle(path, registry)


def compiler_hash() -> str:
    cfg = get_config()
    digest = hashlib.sha256()
    for path in sorted((cfg.repo_root / 'modkit').rglob('*.py')):
        if 'tests' in path.parts or path.name == 'batch_volume.py':
            continue
        digest.update(path.relative_to(cfg.repo_root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def valid_result(folder, key):
    try:
        report = read_json(Path(folder) / 'report.json')
        return (report['key'] == key and set(report['files']) == set(FILES)
                and all(sha256_file(Path(folder) / name) == report['files'][name]['sha256'] for name in FILES))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def compile_one(spec, color, runtime, wheels, key, *, objects_dir=None):
    root = Path(spec['ir_dir'])
    spec = dict(spec, dealer_colors=True)
    if objects_dir is None:
        objects_dir = get_config().build.dir / 'batch/objects'
    cache = Path(objects_dir) / spec['ir_key'] / str(color)
    cache.mkdir(parents=True, exist_ok=True)
    for folder in cache.glob(key + '-*'):
        if valid_result(folder, key):
            return folder, 'cached'
    report = dict(uid=spec['man']['museum_uid'], key=key, color=color, wheels=wheels,
                  physics_gaps=physics_gaps(spec['phys']), deferred_scene_issues=audit_scenes(spec),
                  files={}, source_manifest=str(root / 'manifest.json'))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp)

        def emit(name, data, stats=None):
            path = stage / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
            report['files'][name] = dict(sha256=hashlib.sha256(data).hexdigest(),
                                         size=len(data), stats=stats)

        for name, data, stats in compile_models(spec, color, None, runtime):
            emit(name, data, stats)
        bounds = report['files']['hq/body']['stats']
        front, rear, *_ = chassis_offsets(spec['phys'])
        info = compiler.compile_car5_info(runtime['info'], bounds['bbox_min'], bounds['bbox_max'],
                                          front, rear, wheels[0][3] / 1000, source_dir=root)
        parsed = compiler.gt7_mdl4.parse_car5_info(info)
        if not parsed or not parsed.front_axle_z < 0 < parsed.rear_axle_z:
            raise ValueError('Invalid CAR5 axle data')
        emit('info', info)
        png = root / 'media/thumbnail_gt7_1200x776.png'
        emit('thumbnail/73_00.img', gt.logo_compiler.compile_thumbnail_73_img(runtime['thumbnail'], png))
        emit('thumbnail/used_00.jpg', gt._encode_jpeg_1200x776(png))
        write_json(stage / 'report.json', report)
        if not valid_result(stage, key):
            raise IOError('Incomplete model set or digest mismatch')
        destination = cache / (key + '-' + stage.name)
        stage.rename(destination)
    return destination, 'built'


def run(jobs, pack=None, roots=None, build_volume=False, audio=False, *,
        out_dir=None, published_manifest=None, reference_pack=None,
        plaintext_archive=None, baseline_checkpoint=None):
    cfg = get_config()
    if roots is None:
        roots = list(cfg.ir.roots)
    roots = [Path(r) for r in roots]
    build_root = resolve_output(out_dir, cfg.build.dir, cfg, label='batch output')
    base = build_root / 'batch'
    pack_path = Path(pack) if pack is not None else cfg.runtime.pack
    if not pack_path.is_file():
        raise ConfigError(f"runtime pack not found: {pack_path}; build it with `modkit runtime build`")
    registry_path = cfg.registry.dir / 'id_allocations.json'
    if not registry_path.is_file():
        raise ConfigError(f"registry not found: {registry_path}; run `modkit registry build`")
    registry = read_json(registry_path)
    runtime = runtime_pack.load(pack_path, *binding_hashes(cfg))
    version = compiler_hash()
    pack_hash = sha256_file(pack_path)
    records = []
    run_dir = base / 'runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run_dir.mkdir(parents=True)
    report = dict(scope='offline assets only', deployed=False, pack=build_volume, audio=audio, compiler=version,
                  runtime=pack_hash, selected=jobs, cars=records, complete=False)
    print(run_dir, flush=True)
    write_json(run_dir / 'batch.json', report)
    fallback_ir = base / 'ir'
    for label, color in jobs:
        item = dict(label=label, color=color)
        try:
            spec = vehicle(label, registry, roots, fallback_ir=fallback_ir)
            ir = Path(spec['ir_dir'])
            variants = read_json(ir / 'variations.json')['items']
            if color not in {r['var_index'] for r in variants}:
                raise ValueError(f'No GT5 paint variation {color}')
            wheels = wheel_specs(ir)
            identity = [version, pack_hash, spec['man'], color, wheels]
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            folder, status = compile_one(spec, color, runtime, wheels, key, objects_dir=base / 'objects')
            detail = read_json(Path(folder) / 'report.json')
            race = detail.get('files', {}).get('race/body', {})
            item.update(race_body_bytes=race.get('size'),
                        over_project_budget=race.get('stats', {}).get('over_project_budget'))
            item.update(status=status, path=str(folder), key=key, car_id=spec['car_id'],
                        physics_gaps=detail['physics_gaps'], deferred=len(detail['deferred_scene_issues']))
        except Exception as exc:
            item.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        records.append(item)
        write_json(run_dir / 'batch.json', report)
        print(label, item['status'], item.get('error', ''), flush=True)
    report['complete'] = all(r['status'] != 'failed' for r in records)
    if build_volume and report['complete']:
        from modkit.targets.gt7.batch_volume import assemble
        from modkit.packs import get_pack
        report['complete'] = False
        try:
            pack_obj = get_pack(reference_pack, cfg, required=False)
            baseline = published_manifest
            if baseline is None and baseline_checkpoint is not None:
                baseline = Path(baseline_checkpoint) / 'deploy_manifest.json'
            if baseline is None:
                baseline = cfg.build.published_manifest
            report['volume'] = assemble(run_dir, records, FILES, runtime if audio else None,
                                        baseline=baseline, pack=pack_obj,
                                        plaintext_archive=plaintext_archive)
            print(run_dir / 'preview', report['volume']['verified'], 'verified')
            report['complete'] = True
        except Exception as exc:
            report['volume_error'] = f'{type(exc).__name__}: {exc}'
            print(report['volume_error'])
    write_json(run_dir / 'batch.json', report)
    return report


def main(argv=None):
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cars', nargs='+', help='GT5 labels, optionally LABEL@COLOR')
    parser.add_argument('--queue', type=Path, help='UTF-8 file with one selection per line')
    parser.add_argument('--runtime-pack', type=Path, default=cfg.runtime.pack)
    parser.add_argument('--ir-root', type=Path, action='append')
    parser.add_argument('--pack', action='store_true', help='Write and read back an offline plaintext PVFS preview')
    parser.add_argument('--plan', action='store_true', help='Only check selection against stock queue')
    parser.add_argument('--audio', action='store_true', help='Include GT5 sounds in preview (implies --pack)')
    parser.add_argument('--screen', action='store_true', help='Check parts conversion for shortlisted vehicles')
    parser.add_argument('--all-variants', action='store_true', help='Also list regional, special and test variants')
    parser.add_argument('--out', '--build-dir', dest='build_dir', type=Path,
                        help='output build directory (runs/objects/preview)')
    parser.add_argument('--published-manifest', type=Path, help='published deploy manifest used for stable slots/sounds')
    parser.add_argument('--baseline-checkpoint', type=Path, help='checkpoint directory supplying a baseline manifest')
    parser.add_argument('--reference-pack', type=Path, help='local non-public reference pack')
    parser.add_argument('--plaintext-archive', type=Path, help='user-prepared plaintext PVFS GT7 input')
    args = parser.parse_args(argv)
    args.pack |= args.audio
    if args.screen and (args.cars or args.queue):
        parser.error('--screen scans the stock queue without selections')
    build_root = cfg.ensure_output_path(args.build_dir or cfg.build.dir, label='batch output')
    queue_path = args.queue if args.queue else build_root / 'stock_queue.csv'
    if not queue_path.exists() and (cfg.build.dir / 'stock_queue.csv').exists():
        queue_path = cfg.build.dir / 'stock_queue.csv'
    rows = candidates(queue_path)
    if not args.cars and not args.queue:
        if args.pack or args.plan:
            parser.error('Provide --cars or --queue')
        choices = shortlist(rows, args.all_variants)
        if args.screen:
            from modkit.targets.gt7.batch_checks import screen
            screen(choices, out_dir=build_root, plaintext_archive=args.plaintext_archive)
            return
        out = build_root / 'batch_candidates.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(sorted(choices, key=lambda r: (bool(r['physics_gaps']), r['label'])))
        print(out, len(choices), 'source candidates,', sum(not r['physics_gaps'] for r in choices), 'initial physics passes')
        return
    if args.all_variants:
        parser.error('--all-variants only applies to listing and screening')
    tokens = list(args.cars or [])
    if args.queue:
        tokens.extend(line.split('#')[0].strip() for line in args.queue.read_text('utf-8-sig').splitlines()
                      if line.split('#')[0].strip())
    try:
        jobs = selection(tokens, rows)
    except ValueError as exc:
        parser.error(str(exc))
    if args.plan:
        for label, color in jobs:
            print(label, color, rows[label]['physics_gaps'] or 'initial physics pass')
        return
    roots = [r.resolve() for r in (args.ir_root or cfg.ir.roots)] + [build_root / 'batch/ir']
    report = run(jobs, args.runtime_pack, roots, args.pack, args.audio,
                 out_dir=build_root, published_manifest=args.published_manifest,
                 reference_pack=args.reference_pack, plaintext_archive=args.plaintext_archive,
                 baseline_checkpoint=args.baseline_checkpoint)
    if not report['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
