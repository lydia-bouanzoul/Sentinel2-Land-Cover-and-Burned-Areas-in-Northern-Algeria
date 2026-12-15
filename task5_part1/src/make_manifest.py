"""A4 - Event-level split and frozen tile manifest (Student 1).

Split rule: BY FIRE EVENT, before tiling - reproduces the team's frozen split
(repo_files/splits/events_split.json): train = {A Tizi Ouzou 2021, B Bejaia 2023},
val = {C El Tarf 2022}, test = {D Jijel 2026}. No tile, origin or pixel moves between splits,
so no event leakage is possible. The manifest freezes this for the baselines AND Student 2's
U-Net experiments.

Output:
    data/processed/manifest.csv       one row per tile, the shared data contract
    data/processed/manifest.sha256    fingerprint of the frozen manifest
    results/task5_leakage_check.json  split integrity checks (must all pass)

Run:  python -m src.make_manifest
"""
import argparse
import csv
import hashlib
import json

import numpy as np

from .common import seed_everything,  event_dir, load_config, load_event_meta, load_event_tiles, pkg_path, repo_files_dir
from .preprocess import build_valid_masks

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']


def split_of(cfg, ev):
    for name, evs in cfg['events'].items():
        if name in ('train', 'val', 'test') and ev in evs:
            return name
    raise KeyError(ev)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = args.drive
    seed_everything(cfg['evaluation']['seed'])

    frozen = json.loads((repo_files_dir(cfg) / 'splits' / 'events_split.json').read_text())
    assert frozen == {k: cfg['events'][k] for k in ('train', 'val', 'test')}, \
        'config split differs from the frozen Drive split - refusing to build the manifest'

    rows = []
    for ev in EVENTS:
        meta = load_event_meta(cfg, ev)
        z = load_event_tiles(cfg, ev)
        valid = build_valid_masks(z)
        sp = split_of(cfg, ev)
        g = meta['georef']
        for i in range(len(z['X'])):
            r, c = (int(v) for v in z['origins'][i])
            v = valid[i]
            known = z['mask'][i] != 255
            rows.append({
                'tile_id': f'{ev}_t{i:04d}', 'fire_id': ev, 'split': sp,
                'image_ref': f'algeria_processed/{ev}.npz#X[{i}]',
                'pre_image_ref': f'algeria_processed/{ev}.npz#X_pre[{i}]',
                'mask_ref': f'algeria_processed/{ev}.npz#mask[{i}]',
                'valid_ref': f'data/processed/valid_masks.npz#{ev}[{i}]',
                'dnbr_ref': f'algeria_processed/{ev}.npz#dnbr[{i}]',
                'origins_row': r, 'origins_col': c,
                'n_valid_px': int(v.sum()),
                'burned_frac_known': round(float(((z['mask'][i] == 1) & known).sum() / max(1, known.sum())), 4),
                'unknown_frac': round(float((z['mask'][i] == 255).mean()), 4),
                'bands': ','.join(meta['bands']), 'crs': g['crs'], 'res_m': g['res_m'],
                'patch': meta['patch'], 'transform': json.dumps(g['transform'])})

    out = pkg_path(cfg, 'processed')
    mpath = out / 'manifest.csv'
    with open(mpath, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    sha = hashlib.sha256(mpath.read_bytes()).hexdigest()
    (out / 'manifest.sha256').write_text(f'{sha}  manifest.csv\n')

    # ---- leakage / integrity checks ----------------------------------------------------------
    per_split = {s: sorted({r['fire_id'] for r in rows if r['split'] == s}) for s in ('train', 'val', 'test')}
    ev_of_split = {s: len(v) for s, v in per_split.items()}
    dupes = len(rows) - len({r['tile_id'] for r in rows})
    overlap = 0
    for ev in EVENTS:
        org = load_event_tiles(cfg, ev, keys=('origins',))['origins']
        overlap += len(org) - len({(int(a), int(b)) for a, b in org})
    checks = {
        'events_per_split': per_split,
        'every_event_in_exactly_one_split': bool(sum(ev_of_split.values()) == len(EVENTS)),
        'unique_tile_ids': dupes == 0,
        'overlapping_tiles_within_event': overlap,
        'rows_total': len(rows),
        'rows_per_split': {s: sum(1 for r in rows if r['split'] == s) for s in ('train', 'val', 'test')},
        'manifest_sha256': sha,
        'split_source': 'repo_files/splits/events_split.json (frozen on the Drive)',
    }
    checks['PASS'] = bool(checks['every_event_in_exactly_one_split'] and checks['unique_tile_ids']
                          and overlap == 0)
    res = pkg_path(cfg, 'results')
    (res / 'task5_leakage_check.json').write_text(json.dumps(checks, indent=2))
    print(json.dumps({k: v for k, v in checks.items() if k != 'events_per_split'}, indent=2))
    print('events per split:', json.dumps(per_split))


if __name__ == '__main__':
    main()
