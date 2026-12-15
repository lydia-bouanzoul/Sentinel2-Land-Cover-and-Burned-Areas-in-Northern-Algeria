"""A7 runner - evaluate every available prediction run through the shared evaluator.

A "run" is a folder results/preds_<method>/ holding one npz per event:
    <event>.npz  with  'prob'   float16/float32 (n, 64, 64)   optional
                       'binary' uint8 (n, 64, 64)             optional (at least one required)
                       'threshold' scalar, if the method froze its own
Probability runs are thresholded once on the validation event (grid in configs/task5.yaml),
the threshold is frozen and recorded, then applied to every split. Binary runs are evaluated
as-is (their threshold is already part of the method definition).

Outputs:
    results/task5_metrics.csv   one long-format table for ALL methods (the shared schema;
                                Student 2 appends U-Net rows by dropping preds_unet_* here)

Run:  python -m src.evaluation.run_evaluation [--methods dnbr pixel_rf]
"""
import argparse
import csv
import json

import numpy as np

from ..common import seed_everything,  load_config, load_event_tiles, pkg_path
from ..preprocess import build_valid_masks
from .metrics import (best_threshold_on_val, bootstrap_ci_counts, confusion_counts,
                      metrics_from_counts, per_tile_counts)

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']
FIELDS = ['method', 'split', 'level', 'event', 'threshold', 'n_tiles', 'n_valid_px', 'n_gt_burned_px',
          'tp', 'fp', 'fn', 'tn', 'iou', 'dice', 'precision', 'recall',
          'iou_ci_low', 'iou_ci_high', 'dice_ci_low', 'dice_ci_high', 'note']


def load_gt_valid(cfg, ev):
    z = load_event_tiles(cfg, ev, keys=('X', 'X_pre', 'mask'))
    valid = build_valid_masks(z)
    return z['mask'], valid


def eval_method(cfg, method, res):
    """Evaluate one run folder; returns rows in the shared schema."""
    pdir = res / f'preds_{method}'
    if not pdir.exists():
        return []
    ev_cfg = cfg['events']
    threshold_note = {}
    # 1) freeze probability thresholds on the validation event(s)
    for ev in EVENTS:
        f = pdir / f'{ev}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        if 'prob' not in z.files:
            continue
        grid = cfg['pixel_rf']['prob_threshold_grid']
        if ev in ev_cfg['val']:
            gt, valid = load_gt_valid(cfg, ev)
            t, iou = best_threshold_on_val(z['prob'].astype(np.float32), gt, valid, grid)
            threshold_note[ev] = {'threshold': t, 'val_iou': round(iou, 4)}
        elif 'threshold' in z.files:
            threshold_note[ev] = {'threshold': float(z['threshold']), 'val_iou': ''}
    # propagate the val threshold to the other splits (one frozen threshold per method)
    val_ts = [v['threshold'] for v in threshold_note.values() if v['threshold'] is not None]
    frozen_t = float(np.median(val_ts)) if val_ts else None
    for ev in EVENTS:
        if ev in threshold_note:
            threshold_note[ev]['threshold'] = frozen_t

    rows = []
    for split in ('train', 'val', 'test'):
        evs = [e for e in EVENTS if e in ev_cfg[split]]
        per_ev_counts, per_ev_rows = [], []
        for ev in evs:
            f = pdir / f'{ev}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            gt, valid = load_gt_valid(cfg, ev)
            if 'prob' in z.files and frozen_t is not None:
                pred = (z['prob'].astype(np.float32) >= frozen_t).astype(np.uint8)
                thr_used = frozen_t
            else:
                pred = z['binary'].astype(np.uint8)
                thr_used = float(z['threshold']) if 'threshold' in z.files else ''
            counts = per_tile_counts(pred, gt, valid)
            tot = {k: sum(c[k] for c in counts) for k in ('tp', 'fp', 'fn', 'tn', 'n_gt_burned_px', 'n_valid_px')}
            m = metrics_from_counts(tot)
            lo_i, hi_i = bootstrap_ci_counts(counts, 'iou', cfg['evaluation']['bootstrap_reps'], cfg['evaluation']['seed'])
            lo_d, hi_d = bootstrap_ci_counts(counts, 'dice', cfg['evaluation']['bootstrap_reps'], cfg['evaluation']['seed'])
            row = dict(method=method, split=split, level='event', event=ev,
                       threshold=thr_used, n_tiles=len(counts), **tot, **{k: round(v, 4) for k, v in m.items()},
                       iou_ci_low=round(lo_i, 4), iou_ci_high=round(hi_i, 4),
                       dice_ci_low=round(lo_d, 4), dice_ci_high=round(hi_d, 4), note='')
            rows.append(row)
            per_ev_counts.append(counts)
            per_ev_rows.append(row)
        if per_ev_rows:
            macro_iou = float(np.mean([r['iou'] for r in per_ev_rows]))
            macro_dice = float(np.mean([r['dice'] for r in per_ev_rows]))
            tot = {k: sum(r[k] for r in per_ev_rows) for k in ('tp', 'fp', 'fn', 'tn', 'n_gt_burned_px', 'n_valid_px')}
            pooled = metrics_from_counts(tot)
            rows.append(dict(method=method, split=split, level='macro_avg', event='+'.join(evs),
                             threshold=frozen_t if frozen_t is not None else '', n_tiles=sum(r['n_tiles'] for r in per_ev_rows),
                             **tot, iou=round(macro_iou, 4), dice=round(macro_dice, 4),
                             precision=round(float(np.mean([r['precision'] for r in per_ev_rows])), 4),
                             recall=round(float(np.mean([r['recall'] for r in per_ev_rows])), 4),
                             iou_ci_low='', iou_ci_high='', dice_ci_low='', dice_ci_high='',
                             note='mean of per-event values'))
            rows.append(dict(method=method, split=split, level='pooled', event='+'.join(evs),
                             threshold=frozen_t if frozen_t is not None else '', n_tiles=sum(r['n_tiles'] for r in per_ev_rows),
                             **tot, **{k: round(v, 4) for k, v in pooled.items()},
                             iou_ci_low='', iou_ci_high='', dice_ci_low='', dice_ci_high='',
                             note='all pixels of the split pooled'))
    return rows, threshold_note


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--methods', nargs='*', default=None,
                    help='run folders to evaluate (default: every results/preds_* folder)')
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = args.drive
    seed_everything(cfg['evaluation']['seed'])
    res = pkg_path(cfg, 'results')

    if args.methods:
        methods = args.methods
    else:
        methods = sorted(p.name.replace('preds_', '') for p in res.glob('preds_*') if p.is_dir())

    all_rows, thresholds = [], {}
    for m in methods:
        out = eval_method(cfg, m, res)
        if not out:
            continue
        rows, thr = out
        all_rows += rows
        thresholds[m] = thr
        print(f'{m}: {len(rows)} rows')

    if not all_rows:
        print('no prediction runs found')
        return
    with open(res / 'task5_metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader(); w.writerows(all_rows)
    (res / 'task5_thresholds.json').write_text(json.dumps(thresholds, indent=2))
    print(f'task5_metrics.csv: {len(all_rows)} rows for {len(methods)} methods')


if __name__ == '__main__':
    main()
