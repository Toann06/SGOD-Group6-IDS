#!/usr/bin/env python
"""W10-B1 scaled W06 snapshot CLI; does not execute FL."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.w10_b1.snapshot import read_json, write_json
from src.w10_b1.scaled import (capture_scaled, verify_scaled, freeze_scaled,
                               make_scaled_pair, check_scaled_pair)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root', type=Path, default=ROOT)
    p.add_argument('--config', default='configs/w10/snapshot_config.json')
    sub = p.add_subparsers(dest='command', required=True)
    for cmd in ('capture', 'verify', 'freeze', 'pair', 'check-pair'):
        q = sub.add_parser(cmd)
        if cmd == 'check-pair':
            q.add_argument('--pair', type=Path, required=True)
            continue
        q.add_argument('--export-root', type=Path, required=True)
        if cmd == 'capture':
            q.add_argument('--scenario', required=True)
        else:
            q.add_argument('--snapshot', type=Path, required=True)
        if cmd in ('capture', 'pair'):
            q.add_argument('--out', type=Path, required=True)
        if cmd == 'freeze':
            q.add_argument('--dest', type=Path, required=True)
        if cmd == 'pair':
            q.add_argument('--seed', type=int, required=True)
            q.add_argument('--security-case', required=True)
    a = p.parse_args(argv)
    start = time.perf_counter()
    try:
        if a.command == 'check-pair':
            pair = read_json(a.pair)
            check_scaled_pair(pair)
            print('PAIR_INPUTS_MATCH | SCALED_NON_OFFICIAL | FL not executed')
            return 0
        args = (a.repo_root, a.config)
        if a.command == 'capture':
            s = capture_scaled(*args, a.scenario, a.export_root)
            write_json(a.out, s)
            status = 'CAPTURED'
        else:
            s = read_json(a.snapshot)
            if a.command == 'freeze':
                freeze_scaled(s, *args, a.export_root, a.dest)
                status = 'FROZEN_AND_VERIFIED'
            else:
                verify_scaled(s, *args, a.export_root)
                status = 'VERIFIED'
                if a.command == 'pair':
                    pair = make_scaled_pair(s, a.seed, a.security_case)
                    write_json(a.out, pair)
                    print(f"pair_id: {pair['pair_id']}")
                    status = 'PAIR_PLANNED_NOT_EXECUTED'
        b = s['body']
        print(f'{status} | SCALED_NON_OFFICIAL | {time.perf_counter()-start:.3f}s')
        print(f"snapshot_id: {s['snapshot_id']}")
        print(f"train_rows: {b['train_rows']} | val_rows: {b['val_rows']} | bytes: {b['data_bytes']}")
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        print(f'FAILED: {exc}', file=sys.stderr)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
