"""A4 - Event-level split and frozen tile manifest (Task 5, student 1).

Split rule: BY FIRE EVENT, before tiling - the team's frozen split
(`splits/events_split.json`): train = {A Tizi Ouzou 2021, B Bejaia 2023}, val = {C El Tarf 2022},
test = {D Jijel 2026}. No tile, origin or pixel moves between splits, so no event leakage is possible.
The manifest freezes this for the baselines AND Student 2's U-Net experiments.

It runs on a synthetic project built by `src.evaluation.synthetic` or a local copy of the Drive
`algeria_processed` folder; the split file is the source of truth (no Drive
`repo_files` dependency).

Output:
    data/processed/manifest.csv       one row per tile, the shared data contract
    data/processed/manifest.sha256     fingerprint of the frozen manifest
    results/task5_leakage_check.json  split integrity checks (PASS must be true)

Run:  python -m src.make_manifest
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .bands import BANDS_12
from .task5_common import (SPLIT_ORDER, build_valid_masks, event_path, is_synthetic, load_event_meta,
                           load_split, seed_everything)

DEFAULT_ROOT = Path('task5_part1')


def split_of(splits, ev):
    for name in SPLIT_ORDER:
        if ev in splits.get(name, []):
            return name
    return 'unassigned'


def build_manifest(event_dir, data_meta_dir, splits, out_dir, valid_masks_path=None, patch_default=64,
                   split_path=None, results_dir=None):
    """Build the manifest rows and the leakage checks. Returns (rows, checks)."""
    events = [e for s in SPLIT_ORDER for e in splits.get(s, [])]
    rows = []
    per_split_events = {s: [] for s in SPLIT_ORDER}
    for ev in events:
        sp = split_of(splits, ev)
        per_split_events.setdefault(sp, []).append(ev)
        meta = load_event_meta(event_dir, ev, data_meta_dir)
        z = dict(np.load(event_path(event_dir, ev)))
        if 'mask' not in z:
            raise ValueError(f'{ev}: no mask array')
        if valid_masks_path and Path(valid_masks_path).exists() and ev in np.load(valid_masks_path).files:
            valid = np.load(valid_masks_path)[ev]
        else:
            valid = build_valid_masks(z)
        org = z['origins'] if 'origins' in z else None
        patch = meta.get('patch', patch_default)
        g = meta.get('georef', {}) or {}
        for i in range(len(z['X'])):
            if org is not None:
                r, c = int(org[i, 0]), int(org[i, 1])
            else:                                    # no origins: a square raster-order grid
                cols = int(np.ceil(np.sqrt(len(z['X']))))
                r, c = (i // cols) * patch, (i % cols) * patch
            known = z['mask'][i] != 255
            rows.append({
                'tile_id': f'{ev}_t{i:04d}', 'fire_id': ev, 'split': sp,
                'image_ref': f'algeria_processed/{ev}.npz#X[{i}]',
                'pre_image_ref': f'algeria_processed/{ev}.npz#X_pre[{i}]',
                'mask_ref': f'algeria_processed/{ev}.npz#mask[{i}]',
                'valid_ref': f'data/processed/valid_masks.npz#{ev}[{i}]',
                'dnbr_ref': f'algeria_processed/{ev}.npz#dnbr[{i}]',
                'origins_row': r, 'origins_col': c,
                'n_valid_px': int(valid[i].sum()),
                'burned_frac_known': round(float(((z['mask'][i] == 1) & known).sum() / max(1, known.sum())), 4),
                'unknown_frac': round(float((z['mask'][i] == 255).mean()), 4),
                'bands': ','.join(meta.get('bands', BANDS_12)), 'crs': g.get('crs', ''),
                'res_m': g.get('res_m', ''), 'patch': patch, 'transform': json.dumps(g.get('transform', ''))})
    # ---- leakage / integrity checks ----------------------------------------------------------
    dupes = len(rows) - len({r['tile_id'] for r in rows})
    overlap = 0
    for ev in events:
        z = np.load(event_path(event_dir, ev))
        if 'origins' in z:
            org = z['origins']
            overlap += len(org) - len({(int(a), int(b)) for a, b in org})
    per_split = {s: sorted({r['fire_id'] for r in rows if r['split'] == s}) for s in SPLIT_ORDER}
    checks = {
        'events_per_split': per_split,
        'every_event_in_exactly_one_split': bool(sum(len(v) for v in per_split.values()) == len(events)),
        'unique_tile_ids': dupes == 0,
        'overlapping_tiles_within_event': int(overlap),
        'rows_total': len(rows),
        'rows_per_split': {s: sum(1 for r in rows if r['split'] == s) for s in SPLIT_ORDER},
        'split_source': str(split_path) if split_path else 'dict',
        'synthetic': any(is_synthetic(load_event_meta(event_dir, e, data_meta_dir)) for e in events),
    }
    checks['PASS'] = bool(checks['every_event_in_exactly_one_split'] and checks['unique_tile_ids']
                          and overlap == 0)
    # ---- write ---------------------------------------------------------------------------
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / 'manifest.csv'
    with open(mpath, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    (out / 'manifest.sha256').write_text(f'{sha}  manifest.csv\n')
    checks['manifest_sha256'] = sha
    res = Path(results_dir) if results_dir else (out.parent.parent / 'results')
    res.mkdir(parents=True, exist_ok=True)
    (res / 'task5_leakage_check.json').write_text(json.dumps(checks, indent=2))
    return rows, checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles')
    ap.add_argument('--data_meta', default=None, help='folder with <event>.json (default: the event folder)')
    ap.add_argument('--splits', default=str(DEFAULT_ROOT / 'splits' / 'events_split.json'),
                    help='frozen split (train/val/test events)')
    ap.add_argument('--out', default=str(DEFAULT_ROOT / 'data' / 'processed'), help='output folder')
    ap.add_argument('--valid_masks', default=None, help='valid_masks.npz to reuse (default: <out>/valid_masks.npz)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    event_dir = Path(a.event_dir)
    if not event_dir.exists():
        raise SystemExit(f'event folder not found: {event_dir}\nProvide a local full event archive '
                         'folder with --event_dir. To generate an isolated synthetic fixture, run '
                         'python scripts/make_synthetic_event.py --all and pass its events folder.')
    data_meta = Path(a.data_meta) if a.data_meta else event_dir
    splits = load_split(a.splits)
    seed_everything(a.seed)
    valid_masks = a.valid_masks or str(Path(a.out) / 'valid_masks.npz')
    out_path = Path(a.out)
    results_dir = out_path.parent.parent / 'results' if out_path.name == 'processed' else out_path / 'results'
    rows, checks = build_manifest(event_dir, data_meta, splits, a.out, valid_masks,
                                  split_path=a.splits, results_dir=results_dir)
    print(json.dumps({k: v for k, v in checks.items() if k != 'events_per_split'}, indent=2))
    print('events per split:', json.dumps(checks['events_per_split']))
    print(f'manifest: {len(rows)} tiles -> {Path(a.out) / "manifest.csv"}')
    if not checks['PASS']:
        raise SystemExit('leakage check FAILED: the split must stay by event, with unique tile ids and no overlap')


if __name__ == '__main__':
    main()
