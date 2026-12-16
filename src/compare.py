"""A8 - Baseline comparison and figures (Task 5, student 1).

Reads results/task5_metrics.csv (written by the shared evaluator, A7) and produces:

    results/task5_baseline_comparison.csv  tidy per-method x per-event table (val + test focus)
    results/task5_tableC.csv               the report's Table C (methods x IoU/Dice/precision/recall,
                                           macro over the held-out test event)
    results/task5_interpretation.md        short interpretation notes next to the numbers
    figures/task5_comparison_bars.png      per-event IoU and Dice by method
    figures/task5_overlay_montage.png      representative tiles: RGB | GT | dNBR | RF prob | disagreement
    figures/task5_failure_cases.png        failure examples (unknown tiles, boundaries, false positives)

Everything is traceable to the CSV: the same numbers appear in the figures and the notes. Missing
prediction folders are reported and their figures are skipped, never a crash. When the metrics come from
the bundled synthetic project the notes say so explicitly.

Run:  python -m src.compare
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .task5_common import (SHORT, build_valid_masks, event_path, is_synthetic, load_event_meta,
                           load_event_tiles, mask_overlay, rgb_quicklook, seed_everything)

DEFAULT_ROOT = Path('task5_part1')
METHOD_LABEL = {'dnbr': 'dNBR >= 0.27 (pre+post)', 'pixel_rf': 'Pixel RF (post only)',
                'rf': 'Pixel RF (post only)', 'unet': 'U-Net (student 2)'}
SPLIT_ORDER = ('train', 'val', 'test')


def load_metrics(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def comparison_table(rows):
    """One row per (method, split, level=event): the tidy comparison."""
    out = []
    for r in rows:
        if r['level'] != 'event':
            continue
        out.append({'method': METHOD_LABEL.get(r['method'], r['method']), 'method_id': r['method'],
                    'split': r['split'], 'event': r['event'], 'event_short': SHORT.get(r['event'], r['event']),
                    'threshold': r['threshold'], 'iou': float(r['iou']), 'dice': float(r['dice']),
                    'precision': float(r['precision']), 'recall': float(r['recall']),
                    'iou_ci': f"[{float(r['iou_ci_low']):.3f}, {float(r['iou_ci_high']):.3f}]" if r['iou_ci_low'] else '',
                    'burned_px_gt': r['n_gt_burned_px'], 'n_tiles': r['n_tiles']})
    return out


def tableC(rows):
    """Report Table C: per-method test-event rows (macro = the single held-out test event here)."""
    out = []
    for m in sorted({r['method'] for r in rows}):
        sel = [r for r in rows if r['method'] == m and r['level'] in ('event', 'macro_avg') and r['split'] == 'test']
        if not sel:
            continue
        ev_rows = [r for r in sel if r['level'] == 'event']
        mac = next((r for r in sel if r['level'] == 'macro_avg'), None)
        if mac is None and ev_rows:
            mac = {'iou': float(np.mean([float(r['iou']) for r in ev_rows])),
                   'dice': float(np.mean([float(r['dice']) for r in ev_rows])),
                   'precision': float(np.mean([float(r['precision']) for r in ev_rows])),
                   'recall': float(np.mean([float(r['recall']) for r in ev_rows]))}
        if mac is None:
            continue
        out.append({
            'method': METHOD_LABEL.get(m, m), 'method_id': m,
            'input': 'pre+post' if m == 'dnbr' else 'post',
            'event': ev_rows[0]['event'] if ev_rows else '',
            'iou': round(float(mac['iou']), 4), 'dice': round(float(mac['dice']), 4),
            'precision': round(float(mac['precision']), 4), 'recall': round(float(mac['recall']), 4),
            'iou_ci_low': float(ev_rows[0]['iou_ci_low']) if ev_rows and ev_rows[0]['iou_ci_low'] else '',
            'iou_ci_high': float(ev_rows[0]['iou_ci_high']) if ev_rows and ev_rows[0]['iou_ci_high'] else ''})
    return out


def write_csv(path, table):
    if not table:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)


def comparison_bars(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    methods = sorted({r['method'] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    width = 0.8 / max(1, len(methods))
    for k, m in enumerate(methods):
        evs = [r for r in rows if r['method'] == m]
        xs = np.arange(len(evs))
        axes[0].bar(xs + k * width, [r['iou'] for r in evs], width, label=METHOD_LABEL.get(m, m))
        axes[1].bar(xs + k * width, [r['dice'] for r in evs], width, label=METHOD_LABEL.get(m, m))
    ev_order = [r['event'] for r in rows if r['method'] == methods[0]] if methods else []
    for ax, ylabel in zip(axes, ('IoU', 'Dice')):
        ax.set_xticks(np.arange(len(ev_order)) + width * (len(methods) - 1) / 2)
        ax.set_xticklabels([SHORT.get(e, e) for e in ev_order], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3)
    if methods:
        axes[1].legend(loc='lower left', fontsize=8)
    fig.suptitle('Per-event segmentation scores vs the reference labels (255/invalid excluded)')
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _load_preds(pred_root, method, ev):
    f = Path(pred_root) / f'preds_{method}' / f'{ev}.npz'
    return np.load(f) if f.exists() else None


def _thr(metrics, method):
    for r in metrics:
        if r['method'] == method and r['level'] == 'event' and r['threshold']:
            return float(r['threshold'])
    return 0.5


def overlay_montage(event_dir, pred_root, metrics, splits, path, tiles_per_event=2):
    """For the test and validation events: RGB | GT | dNBR pred | RF prob | disagreement."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi

    show_events = [e for s in ('test', 'val') for e in splits.get(s, []) if event_path(event_dir, e).exists()]
    if not show_events:
        return False
    dn = {e: _load_preds(pred_root, 'dnbr', e) for e in show_events}
    rf = {e: _load_preds(pred_root, 'pixel_rf', e) for e in show_events}
    thr = {e: _thr(metrics, 'pixel_rf') for e in show_events}
    fig, axes = plt.subplots(len(show_events) * tiles_per_event, 5,
                             figsize=(3.1 * 5, 3.0 * len(show_events) * tiles_per_event), squeeze=False)
    r_i = 0
    for ev in show_events:
        z = load_event_tiles(event_dir, ev, keys=('X', 'mask'))
        if 'mask' not in z:
            continue
        valid = build_valid_masks(z)
        burn = (z['mask'] == 1).reshape(len(z['mask']), -1).sum(axis=1)
        boundary = np.array([int((m & ~ndi.binary_erosion(m)).sum()) for m in (z['mask'] == 1)])
        picks = [int(np.argmax(burn)), int(np.argmax(boundary))][:tiles_per_event]
        for i in picks:
            rgbp = np.clip(rgb_quicklook(z['X'][i], gain=3.0), 0, 1)
            gt = np.where(valid[i] & (z['mask'][i] != 255), z['mask'][i], 255)
            dnb = dn[ev]['mask'][i] if dn[ev] is not None and 'mask' in dn[ev].files else None
            rfp = rf[ev]['prob'][i].astype(np.float32) if rf[ev] is not None else None
            rfb = (rfp >= thr[ev]).astype(np.uint8) if rfp is not None else None
            differ = (rfb != dnb) & (gt != 255) if (rfb is not None and dnb is not None) else None
            panels = [rgbp, mask_overlay(rgbp, gt), dnb, rfp if rfp is not None else rfb, differ]
            titles = ['post-fire RGB', 'GT (provisional)',
                      'dNBR pred' if dnb is not None else 'dNBR absent',
                      f'RF prob (thr {thr[ev]:.2f})' if rfp is not None else 'RF absent',
                      'RF vs dNBR differ' if differ is not None else 'disagreement unavailable']
            for c in range(5):
                a = axes[r_i, c]
                if panels[c] is None:
                    a.text(0.5, 0.5, 'absent', ha='center', va='center'); a.axis('off')
                    continue
                if c == 3:
                    im = a.imshow(panels[c], cmap='magma', vmin=0, vmax=1)
                else:
                    a.imshow(panels[c], cmap='gray' if c in (2, 4) else None, interpolation='nearest')
                a.set_title(titles[c], fontsize=7)
                a.axis('off')
            axes[r_i, 0].set_ylabel(f'{SHORT.get(ev, ev)} tile {i}', fontsize=7)
            r_i += 1
    fig.suptitle('Representative tiles: dNBR vs pixel RF vs reference labels', y=0.998)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=85)
    plt.close(fig)
    return True


def failure_cases(event_dir, pred_root, metrics, splits, path):
    """Failure examples: tiles with unknown pixels, boundary disagreement, false positives/negatives."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ev = (splits.get('test') or ['event_D_jijel_2026'])[0]
    z = load_event_tiles(event_dir, ev, keys=('X', 'mask'))
    if 'mask' not in z:
        return False
    rf = _load_preds(pred_root, 'pixel_rf', ev)
    dn = _load_preds(pred_root, 'dnbr', ev)
    if rf is None or dn is None:
        print(f'!! failure_cases skipped: {ev} needs preds_pixel_rf and preds_dnbr')
        return False
    valid = build_valid_masks(z)
    thr = _thr(metrics, 'pixel_rf')
    rfp = rf['prob'].astype(np.float32)
    rfb = (rfp >= thr).astype(np.uint8)
    dnb = dn['mask'] if 'mask' in dn.files else (dn['binary'] if 'binary' in dn.files else None)
    if dnb is None:
        return False
    n_tiles = len(z['mask'])
    unknown = (z['mask'] == 255).reshape(n_tiles, -1).sum(axis=1)
    picks = [int(np.argmax(unknown))]
    dis = ((rfb != dnb) & (z['mask'] != 255) & valid).reshape(n_tiles, -1).sum(axis=1)
    picks.append(int(np.argmax(dis)))
    fp = ((rfb == 1) & (z['mask'] == 0) & valid).reshape(n_tiles, -1).sum(axis=1)
    picks.append(int(np.argmax(fp)))
    fn = ((rfb == 0) & (z['mask'] == 1) & valid).reshape(n_tiles, -1).sum(axis=1)
    picks.append(int(np.argmax(fn)))
    fig, axes = plt.subplots(len(picks), 4, figsize=(12.5, 2.9 * len(picks)), squeeze=False)
    for r, i in enumerate(picks):
        rgbp = np.clip(rgb_quicklook(z['X'][i], gain=3.0), 0, 1)
        gt = np.where(valid[i] & (z['mask'][i] != 255), z['mask'][i], 255)
        panels = [rgbp, mask_overlay(rgbp, gt), (rfb[i] != dnb[i]) & (gt != 255),
                  np.where(gt == 255, 0.5, gt)]
        titles = ['post RGB', 'GT overlay', 'RF vs dNBR differ', 'GT (grey=unknown)']
        for c in range(4):
            axes[r, c].imshow(panels[c], cmap='gray' if c >= 2 else None, interpolation='nearest')
            axes[r, c].set_title(titles[c], fontsize=8)
            axes[r, c].axis('off')
        kind = ['most unknown px', 'most RF/dNBR disagreement', 'most RF false positives',
                'most RF false negatives'][r]
        axes[r, 0].set_ylabel(f'{kind}\ntile {i}', fontsize=7)
    fig.suptitle(f'Failure cases on {SHORT.get(ev, ev)} (reference labels)', y=0.995)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=85)
    plt.close(fig)
    return True


def interpretation_notes(rows, comp, tablec_rows, synthetic):
    test = [r for r in comp if r['split'] == 'test']
    val = [r for r in comp if r['split'] == 'val']
    lines = ['# Baseline comparison - interpretation notes (A8)', '',
             '_All scores are computed by the shared evaluator (A7) against the reference labels '
             '(mask_manual when available); 255/unknown and invalid pixels are excluded from every '
             'number. Thresholds: dNBR 0.27 (pre-registered); probability threshold frozen on the '
             'validation event by the evaluator._', '']
    if synthetic:
        lines += ['> **These numbers come from the bundled SYNTHETIC project.** They demonstrate that the '
                  'pipeline runs end to end; they are not real burned-area measurements. Pass '
                  '`--event_dir` and `--pred_root` pointing at the real Drive events to reproduce the '
                  'report numbers.', '']
    for r in test:
        lines.append(f"- **Test event {r['event_short']} - {r['method']}**: IoU {r['iou']:.3f} {r['iou_ci']}, "
                     f"Dice {r['dice']:.3f}, precision {r['precision']:.3f}, recall {r['recall']:.3f}.")
    for r in val:
        lines.append(f"- **Val event {r['event_short']} - {r['method']}**: IoU {r['iou']:.3f} {r['iou_ci']}, "
                     f"Dice {r['dice']:.3f}.")
    lines += ['', '## Reading of the numbers', '',
              '- The dNBR baseline is close to the labels because the labels were built from dNBR '
              '(provisional labels, finding F1); its scores are an upper bound, not an independent claim.',
              '- The pixel RF (post-only features) is compared with dNBR on the same labels. On the '
              'synthetic project they match because the labels themselves are dNBR-derived (circularity); '
              'on real events the gap is the price of not seeing the pre-fire image, and it is the honest '
              'comparison number for the U-Net (U-Net inputs are also post-only).',
              '- Per-event rows and the macro average are reported so a big fire cannot hide a small one; '
              'the bootstrap CI comes from resampling tiles within each event.',
              '- The failure gallery shows where both baselines struggle: water/cloud-adjacent unknowns, '
              'low-severity edges (dNBR just under 0.27), and bare fields that look burned.',
              '- Student 2\'s U-Net rows are appended to the same metrics CSV and Table C by running '
              'the same evaluator on `preds_unet_<variant>/` - no other change needed.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metrics', default=str(DEFAULT_ROOT / 'results' / 'task5_metrics.csv'),
                    help='metrics CSV written by python -m src.evaluation.run_evaluation')
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles')
    ap.add_argument('--pred_root', default=str(DEFAULT_ROOT / 'results' / 'preds'),
                    help='folder with preds_<method>/ (for the montage figures)')
    ap.add_argument('--splits', default=str(DEFAULT_ROOT / 'splits' / 'events_split.json'),
                    help='split file')
    ap.add_argument('--out', default=str(DEFAULT_ROOT / 'results'), help='output folder')
    ap.add_argument('--fig_dir', default=str(DEFAULT_ROOT / 'figures'), help='figure folder')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    if not Path(a.metrics).exists():
        raise SystemExit(f'metrics file not found: {a.metrics}\nRun first: '
                         f'python -m src.evaluation.run_evaluation')
    seed_everything(a.seed)
    rows = load_metrics(a.metrics)
    comp = comparison_table(rows)
    tc = tableC(rows)
    out = Path(a.out)
    write_csv(out / 'task5_baseline_comparison.csv', comp)
    write_csv(out / 'task5_tableC.csv', tc)
    comparison_bars(comp, Path(a.fig_dir) / 'task5_comparison_bars.png')
    splits = json.loads(Path(a.splits).read_text()) if Path(a.splits).exists() else {}
    if Path(a.pred_root).exists():
        overlay_montage(a.event_dir, a.pred_root, rows, splits, Path(a.fig_dir) / 'task5_overlay_montage.png')
        failure_cases(a.event_dir, a.pred_root, rows, splits, Path(a.fig_dir) / 'task5_failure_cases.png')
    else:
        print(f'!! no prediction root {a.pred_root}: montage and failure figures skipped')
    synthetic = any(is_synthetic(load_event_meta(a.event_dir, e)) for e in
                    (splits.get('train', []) + splits.get('val', []) + splits.get('test', []))
                    if event_path(a.event_dir, e).exists())
    (out / 'task5_interpretation.md').write_text(interpretation_notes(rows, comp, tc, synthetic))
    print(f'comparison: {len(comp)} rows; TableC: {len(tc)} methods; '
          f'figures and notes -> {a.fig_dir} / {out}')


if __name__ == '__main__':
    main()
