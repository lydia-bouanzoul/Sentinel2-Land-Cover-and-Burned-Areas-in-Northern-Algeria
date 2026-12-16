"""Shared evaluator for burned-area predictions (Task 5 part 1, A7).

Every method (the U-Net runs of student 2, the pixel Random Forest, the dNBR baseline) is scored by the
SAME rules, so the comparison table in the reports is fair:

- reference     'mask_manual' when the event has one, else 'mask' (the automatic dNBR mask);
                0 unburned, 1 burned, 255 ignore.
- valid pixels  reference != 255 AND no band with DN 0 on either date (X or X_pre == 0 anywhere).
                Nodata pixels never count for or against a method. When an event has no X_pre (post
                only), only the post-fire zeros are checked.
- threshold     probability folders ('prob'): chosen on the VALIDATION events only, on the grid
                0.10 to 0.90 step 0.05, the value with the highest pooled validation IoU.
                Hard-mask folders ('mask', e.g. the dNBR baseline): the fixed threshold stored in the
                prediction file itself. The test events are never used to choose a threshold.
- rows          one row per event, then 'macro_avg' (mean of the per-event values) and 'pooled'
                (all valid pixels of the split together) for each split; event rows also carry a
                tile-bootstrap 95 % confidence interval for IoU and Dice.

Prediction folders (the Task 5 hand-off format, notebook cell 14 of student 2):
    <pred_root>/preds_<method>/<event>.npz   'prob' float16 [n, 64, 64], tile i = row i of <event>.npz
                                            or 'mask' uint8 [n, 64, 64] (+ 'threshold'): hard predictions
The method name is the folder name with a leading 'preds_' removed; a folder without any event file is
skipped with a message instead of aborting the whole run.

Library use:
    from src.evaluation.evaluator import evaluate_methods
    rows, thresholds = evaluate_methods('task5_part1/results/preds', 'task5_part1/data/processed/events',
                                       'task5_part1/splits/events_split.json', 'metrics.csv',
                                       'thresholds.json')

Command line: python -m src.evaluation.run_evaluation (see that module).
"""
import csv
import json
from pathlib import Path

import numpy as np

from .metrics import METRICS, metrics_from_counts as _counts_to_metrics

SPLIT_ORDER = ('train', 'val', 'test')
FIELDS = ['method', 'split', 'level', 'event', 'threshold', 'n_tiles', 'n_valid_px', 'n_gt_burned_px',
          'tp', 'fp', 'fn', 'tn', 'iou', 'dice', 'precision', 'recall',
          'iou_ci_low', 'iou_ci_high', 'dice_ci_low', 'dice_ci_high', 'note']
DEFAULT_GRID = [round(float(t), 2) for t in np.arange(0.10, 0.91, 0.05)]


class Event:
    """One fire event loaded for evaluation: post tiles, pre tiles, reference mask, valid pixels."""

    def __init__(self, event_dir, event, eval_mask='mask_manual'):
        path = Path(event_dir) / f'{event}.npz'
        if not path.exists():
            raise FileNotFoundError(f'event file not found: {path} (pass --event_dir pointing at the '
                                    f'folder that holds the <event>.npz files)')
        z = np.load(path)
        if 'X' not in z.files:
            raise ValueError(f'{path}: no "X" (post-fire 12-band tiles) array')
        self.name = event
        self.X = z['X']
        self.X_pre = z['X_pre'] if 'X_pre' in z.files else None
        self.ref_key = eval_mask if eval_mask in z.files else ('mask' if 'mask' in z.files else None)
        if self.ref_key is None:
            raise ValueError(f'{path}: no "mask" or {eval_mask!r} reference array')
        self.ref = z[self.ref_key]
        if self.ref.shape != (len(self.X),) + self.X.shape[2:]:
            raise ValueError(f'{event}: {self.ref_key} shape {self.ref.shape} does not match the '
                             f'tiles {self.X.shape}')
        zero = (self.X == 0).any(axis=1)
        if self.X_pre is not None:
            if self.X_pre.shape != self.X.shape:
                raise ValueError(f'{event}: X_pre {self.X_pre.shape} does not match X {self.X.shape}')
            zero = zero | (self.X_pre == 0).any(axis=1)
        self.valid = (self.ref != 255) & ~zero
        self.n_tiles = len(self.X)

    def tile_counts(self, pred):
        """(tp, fp, fn, tn, n_valid, n_gt) per tile, int64 arrays [n_tiles]. `pred` is bool [n, H, W]."""
        v = self.valid
        p = pred.astype(bool) & v
        g = (self.ref == 1) & v
        r = lambda a: a.reshape(self.n_tiles, -1).sum(1)
        return tuple(np.asarray(r(a), np.int64) for a in (p & g, p & ~g, ~p & g, v & ~p & ~g, v, g))

    def counts(self, pred):
        """Pooled confusion counts of a boolean prediction over all tiles (dict)."""
        return confusion_counts(pred, self.ref, self.valid)

    def __repr__(self):
        pre = 'pre+post' if self.X_pre is not None else 'post only'
        return f'<Event {self.name}: {self.n_tiles} tiles, {pre}, ref={self.ref_key}>'


def counts_to_metrics(tp, fp, fn, tn):
    """IoU, Dice, precision, recall from pooled counts (same formulas as src.evaluate)."""
    return _counts_to_metrics({'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn})


def tile_bootstrap_ci(counts, B=1000, seed=0):
    """95 % confidence interval of the pooled IoU and Dice by resampling the tiles with replacement."""
    tp, fp, fn, tn = counts[:4]
    n = len(tp)
    if B <= 0 or n < 2:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    TP, FP, FN = (a[idx].sum(1).astype(np.float64) for a in (tp, fp, fn))
    iou = TP / np.maximum(1.0, TP + FP + FN)
    dice = 2 * TP / np.maximum(1.0, 2 * TP + FP + FN)
    lo_iou, hi_iou = np.percentile(iou, [2.5, 97.5])
    lo_d, hi_d = np.percentile(dice, [2.5, 97.5])
    return {'iou_ci_low': round(float(lo_iou), 4), 'iou_ci_high': round(float(hi_iou), 4),
            'dice_ci_low': round(float(lo_d), 4), 'dice_ci_high': round(float(hi_d), 4)}


def load_pred(folder, ev):
    """One method's predictions for one event: {'kind', 'arr', 'fixed_threshold'} or None if absent."""
    f = Path(folder) / f'{ev.name}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    if 'prob' in z.files:
        kind, arr, thr = 'prob', z['prob'], None
    elif 'mask' in z.files:
        kind, arr = 'mask', z['mask']
        thr = float(z['threshold']) if 'threshold' in z.files else 0.27
    else:
        raise ValueError(f'{f}: needs a "prob" (float16 probabilities) or "mask" (uint8) array')
    if arr.shape != ev.ref.shape:
        raise ValueError(f'{f}: predictions {arr.shape} do not match the event tiles {ev.ref.shape}')
    return {'kind': kind, 'arr': arr, 'fixed_threshold': thr}


def _pred_at(pr, thr):
    """Boolean prediction of one method at one threshold (prob folder) or as stored (mask folder)."""
    return (pr['arr'] >= thr) if pr['kind'] == 'prob' else pr['arr'].astype(bool)


def _pooled_iou(events, preds, thr):
    tp = fp = fn = 0
    for ev, pr in zip(events, preds):
        c = ev.tile_counts(_pred_at(pr, thr))
        tp, fp, fn = tp + int(c[0].sum()), fp + int(c[1].sum()), fn + int(c[2].sum())
    return tp / max(1, tp + fp + fn)


def _event_iou(events, preds, thr):
    out = {}
    for ev, pr in zip(events, preds):
        c = ev.tile_counts(_pred_at(pr, thr))
        s = lambda i: int(c[i].sum())
        out[ev.name] = round(s(0) / max(1, s(0) + s(1) + s(2)), 4)
    return out


def choose_threshold(events, preds, grid=DEFAULT_GRID):
    """Threshold with the highest pooled validation IoU; returns (threshold, per-event IoU)."""
    best_t, best = None, -1.0
    for t in grid:
        iou = _pooled_iou(events, preds, t)
        if iou > best:
            best, best_t = iou, t
    return best_t, _event_iou(events, preds, best_t)


def _row(method, split, level, event, thr, nt, nv, ng, tp, fp, fn, tn, met, ci=None, note=''):
    r = {'method': method, 'split': split, 'level': level, 'event': event,
         'threshold': '' if thr is None else round(float(thr), 2),
         'n_tiles': int(nt), 'n_valid_px': int(nv), 'n_gt_burned_px': int(ng),
         'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
         **{k: round(float(v), 4) for k, v in met.items()},
         'iou_ci_low': '', 'iou_ci_high': '', 'dice_ci_low': '', 'dice_ci_high': '', 'note': note}
    if ci:
        r.update(ci)
    return r


def evaluate_methods(pred_root, event_dir, splits_json, out_csv, thresholds_json=None,
                     eval_mask='mask_manual', grid=None, bootstrap=1000, seed=0):
    """Score every prediction folder under `pred_root` on every event of the frozen split.

    Writes one CSV row per (method, split, level) in the shared format of
    results/task5_unet_shared_evaluator_metrics.csv (events, macro_avg, pooled), plus the chosen
    threshold of every method in `thresholds_json` ({method: {val event: {threshold, val_iou}}}).
    Missing events or folders are reported and skipped, never silently counted as zero.
    Returns (rows, thresholds).
    """
    grid = DEFAULT_GRID if grid is None else [round(float(t), 2) for t in grid]
    splits = json.loads(Path(splits_json).read_text())
    by_split = {}
    for s in SPLIT_ORDER:
        if s not in splits:
            continue
        evs = []
        for e in splits[s]:
            try:
                evs.append(Event(event_dir, e, eval_mask))
            except (FileNotFoundError, ValueError) as exc:
                print(f'!! event {e} ({s}) skipped: {exc}')
        if evs:
            by_split[s] = evs
    if not by_split:
        raise FileNotFoundError(f'no readable event under {event_dir} for the split {splits_json}; pass '
                                f'--event_dir pointing at the folder that holds the <event>.npz files')

    root = Path(pred_root)
    folders = sorted(p for p in root.iterdir()
                     if p.is_dir() and (p.name.startswith('preds_') or any(p.glob('*.npz')))) \
        if root.exists() else []
    if not folders:
        raise FileNotFoundError(f'no prediction folders (preds_<method>) under {pred_root}; build them '
                                f"with python -m src.evaluation.baselines or drop the student 2 "
                                f"preds_unet_* folders there")

    rows, thresholds = [], {}
    for folder in folders:
        method = folder.name[6:] if folder.name.startswith('preds_') else folder.name
        preds = {}
        for evs in by_split.values():
            for ev in evs:
                try:
                    pr = load_pred(folder, ev)
                except ValueError as exc:
                    print(f'!! {method}: {exc}')
                    pr = None
                if pr is not None:
                    preds[ev.name] = pr
        if not preds:
            print(f'!! {folder.name}: no predictions for any event, folder skipped')
            continue

        val_events = [ev for ev in by_split.get('val', []) if ev.name in preds]
        if val_events and all(preds[ev.name]['kind'] == 'prob' for ev in val_events):
            thr, per_event = choose_threshold(val_events, [preds[ev.name] for ev in val_events], grid)
        elif val_events:
            thr = preds[val_events[0].name]['fixed_threshold']
            per_event = _event_iou(val_events, [preds[ev.name] for ev in val_events], thr)
        else:
            print(f'!! {method}: no validation predictions, threshold defaults to 0.5')
            thr, per_event = 0.5, {}
        thresholds[method] = {e: {'threshold': round(float(thr), 2), 'val_iou': v}
                              for e, v in per_event.items()}

        summary = []
        for s in SPLIT_ORDER:
            if s not in by_split:
                continue
            ev_rows = []
            for ev in by_split[s]:
                pr = preds.get(ev.name)
                if pr is None:
                    print(f'!! {method}: no predictions for {ev.name} ({s}), event skipped')
                    continue
                c = ev.tile_counts(_pred_at(pr, thr))
                met = counts_to_metrics(c[0].sum(), c[1].sum(), c[2].sum(), c[3].sum())
                ev_rows.append(_row(method, s, 'event', ev.name, thr, ev.n_tiles,
                                    int(c[4].sum()), int(c[5].sum()), int(c[0].sum()), int(c[1].sum()),
                                    int(c[2].sum()), int(c[3].sum()), met,
                                    tile_bootstrap_ci(c, bootstrap, seed) if bootstrap else None))
            if not ev_rows:
                continue
            joined = '+'.join(r['event'] for r in ev_rows)
            sums = [sum(r[k] for r in ev_rows) for k in
                    ('n_tiles', 'n_valid_px', 'n_gt_burned_px', 'tp', 'fp', 'fn', 'tn')]
            macro = {k: float(np.mean([r[k] for r in ev_rows])) for k in METRICS}
            pooled = counts_to_metrics(sums[3], sums[4], sums[5], sums[6])
            rows += ev_rows
            rows.append(_row(method, s, 'macro_avg', joined, None, *sums[:3], *sums[3:],
                             macro, note='mean of per-event values'))
            rows.append(_row(method, s, 'pooled', joined, None, *sums[:3], *sums[3:],
                             pooled, note='all pixels of the split pooled'))
            summary.append(f"{s} iou {pooled['iou']:.3f} dice {pooled['dice']:.3f}")
        print(f'{method}: threshold {thr:g}, ' + ', '.join(summary))

    if not rows:
        raise ValueError(f'no prediction could be scored under {pred_root}')
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    if thresholds_json:
        Path(thresholds_json).parent.mkdir(parents=True, exist_ok=True)
        Path(thresholds_json).write_text(json.dumps(thresholds, indent=2))
    return rows, thresholds
