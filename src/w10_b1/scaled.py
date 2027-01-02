"""Freeze the supplied W06 scaled export; never claim full partition verification."""
from __future__ import annotations

import csv
import math
import shutil
from pathlib import Path

import numpy as np

from .snapshot import (VERSION, CLASSES, build_plan, check_export, counts, digest,
                       file_at, read_json, relative, require, sha_file, valid_hash,
                       write_json, check_pair)

SCOPE = 'SCALED_NON_OFFICIAL'
KIND = 'verified_scaled_snapshot'
NAMES = ('X.npy', 'y.npy', 'metadata.csv', 'report.json')


def package_manifest(root, cfg):
    p = file_at(root, 'SHA256SUMS.txt')
    require(sha_file(p) == valid_hash(cfg['checksum_manifest_sha256']),
            'scaled checksum manifest differs from pinned supplied package')
    entries = {}
    for line in p.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        value, name = line.split(maxsplit=1)
        name = relative(name.removeprefix('./'))
        require(name not in entries, f'duplicate checksum: {name}')
        entries[name] = valid_hash(value)
    require('README_DATA.txt' in entries, 'package README checksum missing')
    return entries


def metadata_keys(root, base, sources, n):
    """Check row identity, labels, timestamps and sample uniqueness."""
    y = np.load(file_at(root, base + '/y.npy'), mmap_mode='r', allow_pickle=False)
    ids = {s: i for i, s in enumerate(sources)}
    keys = np.empty(n, dtype=np.int64)
    i = 0
    with file_at(root, base + '/metadata.csv').open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        require(set(reader.fieldnames or []) >= {'timestamp', 'source_file', 'source_line',
                                                  'attack_type', 'mapped_label'},
                f'metadata columns missing: {base}')
        for row in reader:
            require(i < n, f'metadata row count mismatch: {base}')
            src, line = row['source_file'], int(row['source_line'])
            label = int(row['mapped_label'])
            require(src in ids and 0 <= line < 2**32 and math.isfinite(float(row['timestamp']))
                    and 0 <= label < len(CLASSES) and row['attack_type'] == CLASSES[label]
                    and label == int(y[i]), f'metadata row mismatch: {base} row {i}')
            keys[i] = (ids[src] << 32) | line
            i += 1
    require(i == n, f'metadata row count mismatch: {base}')
    require(np.unique(keys).size == n, f'duplicate metadata row: {base}')
    return keys


def capture_scaled(repo, config_path, scenario, export_root):
    cfg = read_json(file_at(repo, config_path))['scaled']
    require(cfg['scope'] == SCOPE, 'scaled config scope mismatch')
    reference = build_plan(repo, config_path, scenario)
    plan = reference['plan']
    root = Path(export_root)
    entries = package_manifest(root, cfg)
    k = len(plan['clients'])
    expected_dirs = {f'client_{i}' for i in range(k)}
    require(expected_dirs == {p.name for p in (root/scenario).glob('client_*')},
            'scaled client directory set mismatch')
    full_splits = [s for s in plan['splits'] if s['path'] != 'global/test']
    require(len(full_splits) == k + 1, 'scaled split reference mismatch')
    names = ['README_DATA.txt'] + [s['path'] + '/' + n for s in full_splits for n in NAMES]
    files = []
    for name in sorted(names):
        require(name in entries, f'checksum missing: {name}')
        p = file_at(root, name)
        require(sha_file(p) == entries[name], f'scaled SHA-256 mismatch: {name}')
        files.append({'path': name, 'sha256': entries[name], 'bytes': p.stat().st_size})
    splits, train_keys = [], []
    for full in full_splits:
        base = full['path']
        r = read_json(file_at(root, base+'/report.json'))
        n = r['rows']
        dist = counts(r['label_counts'], n)
        sub = r.get('subsample', {})
        is_val = base == 'global/val'
        require(sub == {'tag': 'val' if is_val else 'client',
                        'fraction': cfg['val_fraction'] if is_val else cfg['train_fraction'],
                        'block': cfg['block'], 'seed': cfg['seed'], 'source_rows': full['rows'],
                        'official': False}, f'subsample provenance mismatch: {base}')
        require(n <= full['rows'] and all(dist[c] <= full['class_counts'][c] for c in CLASSES),
                f'subsample exceeds reference: {base}')
        check_export(root, {'path': base, 'rows': n, 'class_counts': dist})
        keys = metadata_keys(root, base, plan['source_order'], n)
        splits.append({'path': base, 'rows': n, 'class_counts': dist,
                       'source_rows': full['rows'], 'subsample': sub})
        if is_val:
            val_keys = keys
        else:
            train_keys.append(keys)
    train = np.concatenate(train_keys)
    require(np.unique(train).size == train.size, 'overlap between scaled clients')
    require(np.intersect1d(train, val_keys).size == 0, 'scaled train/val overlap')
    body = {'scope': SCOPE, 'official': False, 'full_partition_verified': False,
            'test_available': False, 'reference': reference,
            'checksum_manifest_sha256': cfg['checksum_manifest_sha256'],
            'files': files, 'splits': splits, 'train_rows': int(train.size),
            'val_rows': int(val_keys.size), 'data_bytes': sum(f['bytes'] for f in files)}
    return {'kind': KIND, 'snapshot_id': digest(body), 'body': body}


def assert_scaled(snapshot):
    require(snapshot.get('kind') == KIND and snapshot.get('snapshot_id') == digest(snapshot['body'])
            and snapshot['body']['scope'] == SCOPE and snapshot['body']['official'] is False,
            'invalid scaled snapshot ID/scope')


def verify_scaled(snapshot, repo, config_path, root):
    assert_scaled(snapshot)
    scenario = snapshot['body']['reference']['plan']['scenario']
    require(capture_scaled(repo, config_path, scenario, root) == snapshot,
            'scaled snapshot differs from current inputs')
    return snapshot


def freeze_scaled(snapshot, repo, config_path, root, dest):
    verify_scaled(snapshot, repo, config_path, root)
    dest, root = Path(dest).resolve(), Path(root).resolve()
    require(not dest.exists() and not dest.is_relative_to(root),
            'freeze destination must be a new directory outside data root')
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for name in ['SHA256SUMS.txt'] + [f['path'] for f in snapshot['body']['files']]:
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file_at(root, name), target)
        verify_scaled(snapshot, repo, config_path, dest)
        write_json(dest/'snapshot.json', snapshot)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise


def make_scaled_pair(snapshot, seed, security_case):
    assert_scaled(snapshot)
    plan = snapshot['body']['reference']['plan']
    require(type(seed) is int and seed in plan['fl']['seeds'], 'seed not in experiment config')
    require(isinstance(security_case, str) and security_case.strip(), 'security case required')
    shared = {'snapshot_id': snapshot['snapshot_id'], 'scenario': plan['scenario'],
              'seed': seed, 'security_case': security_case, 'fl': plan['fl'],
              'model': plan['model'], 'experiment_config': plan['experiment_config'],
              'evaluation': plan['evaluation'], 'data_scope': SCOPE, 'official': False,
              'scaled_subsample': True, 'final_test': False}
    pair = {'version': VERSION, 'kind': 'planned_pair_not_execution', 'pair_id': digest(shared),
            'runs': [{'mode': 'without_verify', 'verify_enabled': False, 'shared': shared},
                     {'mode': 'with_verify', 'verify_enabled': True, 'shared': shared}]}
    check_scaled_pair(pair)
    return pair


def check_scaled_pair(pair):
    check_pair(pair)
    shared = pair['runs'][0]['shared']
    require(shared['data_scope'] == SCOPE and shared['official'] is False and
            shared['scaled_subsample'] is True and shared['final_test'] is False,
            'scaled pair must not enable final test or claim official data')
    return True
