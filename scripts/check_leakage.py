"""Checks the frozen splits for leakage and mistakes. Run from the repo root:

    python scripts/check_leakage.py
    python scripts/check_leakage.py --shards /content/drive/MyDrive/pattern_recognition/algeria_unlabeled

Exit code 1 if any check FAILS (warnings do not fail). Run it after every change to the data.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bands import BANDS_13, EUROSAT_CLASSES  # noqa: E402

fails, warns = [], []


def check(cond, msg):
    print(('  ok    ' if cond else '  FAIL  ') + msg)
    if not cond:
        fails.append(msg)


def warn(cond, msg):
    if not cond:
        print('  WARN  ' + msg)
        warns.append(msg)


def eurosat(csv):
    print(f'\nEuroSAT splits: {csv.relative_to(ROOT)}')
    df = pd.read_csv(csv)
    check(len(df) == 27000, f'27000 rows (found {len(df)})')
    check(df['file'].is_unique, 'each file appears once (so no file is in two splits)')
    check(set(df['split']) == {'train', 'val', 'test'}, f'splits are train/val/test (found {sorted(set(df.split))})')
    check(set(df['class']) == set(EUROSAT_CLASSES), '10 EuroSAT classes')
    check((df['class'] == df['file'].str.split('_').str[0]).all(), 'class column matches the file name')
    # stratification: each class has the same share in each split (within 1 point)
    share = pd.crosstab(df['class'], df['split'], normalize='index')
    spread = (share.max() - share.min()).max()
    check(spread < 0.01, f'stratified: class shares per split differ by at most {spread:.4f}')
    print('        split sizes:', df['split'].value_counts().to_dict())
    budgets = [c for c in df.columns if c.startswith('frac')]
    check(len(budgets) == 6, f'6 budget columns, 1% and 10% x 3 seeds (found {budgets})')
    for c in budgets:
        sel = df[df[c] == 1]
        check((sel['split'] == 'train').all(), f'{c}: only train images')
        check(sel['class'].nunique() == 10, f'{c}: all 10 classes present ({len(sel)} images)')
    for f in ('0.01', '0.1'):
        cols = [c for c in budgets if c.startswith(f'frac{f}_')]
        for a, b in combinations(cols, 2):
            warn(not (df[a] == df[b]).all(), f'{a} and {b} are identical: seeds should give different subsets')
    for s in range(3):
        a, b = f'frac0.01_seed{s}', f'frac0.1_seed{s}'
        if a in df and b in df:
            nested = ((df[a] == 1) <= (df[b] == 1)).all()
            warn(nested, f'seed {s}: the 1% set is not inside the 10% set (optional, but nested '
                         f'subsets make the label-efficiency curve less noisy)')


def norm(path):
    print(f'\nNormalisation: {path.relative_to(ROOT)}')
    s = json.loads(path.read_text())
    check(s['bands_in_file_order'] == BANDS_13, 'band order = BANDS_13 (B8A last)')
    check(len(s['mean']) == 13 and len(s['std']) == 13, '13 means and 13 stds')
    check(min(s['std']) > 0, 'all std > 0')
    b10 = s['mean'][BANDS_13.index('B10')]
    check(b10 < 100, f'B10 (cirrus) mean is near 0 ({b10:.1f}): band order is right')


def events(meta_dir, split_path):
    print(f'\nFire events: {split_path.relative_to(ROOT)} + {meta_dir.relative_to(ROOT)}/')
    sp = json.loads(split_path.read_text())
    metas = {json.loads(p.read_text())['event']: json.loads(p.read_text()) for p in sorted(meta_dir.glob('event_*.json'))}
    names = [e for v in sp.values() for e in v]
    check(len(names) == len(set(names)), 'no event in two splits')
    check(set(names) == set(metas), f'split covers exactly the events in data_meta (diff: {set(names) ^ set(metas)})')
    check(all(len(sp.get(k, [])) >= 1 for k in ('train', 'val', 'test')), 'train, val and test each have an event')
    which = {e: k for k, v in sp.items() for e in v}
    for a, b in combinations(metas, 2):
        A, B = metas[a]['bbox'], metas[b]['bbox']
        apart = A[2] < B[0] or B[2] < A[0] or A[3] < B[1] or B[3] < A[1]
        check(apart, f'boxes do not overlap: {a} / {b}')
    for e, m in metas.items():
        pre_end, post_start, fd = m['pre'][1], m['post'][0], m['fire_date']
        check(pre_end < fd < post_start, f'{e}: pre ends before the fire, post starts after it')
        warn(m.get('verified', False), f'{e}: not verified by eye yet (set "verified": true after section 2.4)')
        bf = m['burned_fraction']
        warn(0.02 <= bf <= 0.5, f'{e} ({which.get(e)}): burned fraction {bf:.1%} is outside 2-50%: '
                               f'{"box misses most of the fire" if bf < 0.02 else "check seasonal drying / dNBR offset"}')
        warn(m.get('n_tiles', 0) >= 200, f'{e}: only {m.get("n_tiles")} clear tiles')


def shards(shard_dir, meta_dir, test_boxes_path):
    print(f'\nUnlabelled Algerian shards: {shard_dir}')
    from src.algeria_tiles import box_bbox, overlaps
    files = sorted(Path(shard_dir).glob('shard_*.npz'))
    check(len(files) > 0, f'{len(files)} shards found')
    if not files:
        return
    boxes, n = {}, 0
    for f in files:
        z = np.load(f)
        shape = z['X'].shape
        n += shape[0]
        check(shape[1:] == (13, 64, 64), f'{f.name}: patches are (13, 64, 64)')
        for b, lon, lat in zip(z['box_id'], z['lon'], z['lat']):   # read once per shard
            boxes[int(b)] = (float(lon), float(lat))
    print(f'        {n} patches from {len(boxes)} boxes')
    ev = [json.loads(p.read_text())['bbox'] for p in meta_dir.glob('event_*.json')]
    near = [b for b, c in boxes.items() if any(overlaps(box_bbox(*c), e) for e in ev)]
    check(not near, f'no SSL box within ~5 km of a fire-event box (offending boxes: {near[:10]})')
    if test_boxes_path.exists():
        tb = set(json.loads(test_boxes_path.read_text())['test_boxes'])
        check(tb <= set(boxes), 'every Algerian test box exists in the shards')
        print(f'        {len(tb)} boxes reserved for the Algerian test set: pass exclude_boxes to UnlabeledTilesDataset')
    else:
        warn(False, 'splits/algeria_test_boxes.json missing: the Algerian test set is not frozen yet')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shards', help='folder with the unlabelled Algerian shard_*.npz (optional)')
    a = ap.parse_args()
    eurosat(ROOT / 'splits' / 'eurosat_splits.csv')
    norm(ROOT / 'splits' / 'norm_stats.json')
    events(ROOT / 'data_meta', ROOT / 'splits' / 'events_split.json')
    if a.shards:
        shards(a.shards, ROOT / 'data_meta', ROOT / 'splits' / 'algeria_test_boxes.json')
    print(f'\n{len(fails)} failed, {len(warns)} warnings')
    sys.exit(1 if fails else 0)
