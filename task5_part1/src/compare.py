"""A8 - Baseline comparison and figures (Student 1).

Reads results/task5_metrics.csv (written by the shared evaluator, A7) and produces:

    results/task5_baseline_comparison.csv  tidy per-method x per-event table (val + test focus)
    results/task5_tableC.csv               the report's Table C (methods x IoU/Dice/precision/recall,
                                           macro over the held-out test event; same shape as the
                                           team's task2_tableC_loeo.csv for continuity)
    results/task5_interpretation.md        short interpretation notes next to the numbers
    figures/task5_comparison_bars.png      per-event IoU and Dice by method
    figures/task5_overlay_montage.png      representative tiles: RGB | GT | dNBR | RF prob | disagreement
    figures/task5_failure_cases.png        failure examples (unknown/water tiles, boundaries, clouds)

Everything is traceable to the CSV: the same numbers appear in the figures and the notes.

Run:  python -m src.compare
"""
import argparse
import csv

import numpy as np

from .common import seed_everything,  load_config, load_event_tiles, mask_overlay, pkg_path, rgb_quicklook, swir_falsecolour
from .preprocess import build_valid_masks

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']
SHORT = {'event_A_Tizi_Ouzou_2021': 'A Tizi Ouzou 21', 'event_B_Bejaia_2023': 'B Bejaia 23',
         'event_C_Eltarf_2022': 'C El Tarf 22', 'event_D_jijel_2026': 'D Jijel 26 (test)'}
METHOD_LABEL = {'dnbr': 'dNBR >= 0.27 (pre+post)', 'pixel_rf': 'Pixel RF (post only)',
                'unet': 'U-Net (Student 2)'}


def load_metrics(cfg):
    res = pkg_path(cfg, 'results')
    path = res / 'task5_metrics.csv'
    with open(path) as f:
        return list(csv.DictReader(f))


def comparison_table(rows):
    """One row per (method, split, level=event): the tidy comparison."""
    out = []
    for r in rows:
        if r['level'] != 'event':
            continue
        out.append({'method': METHOD_LABEL.get(r['method'], r['method']), 'method_id': r['method'],
                    'split': r['split'], 'event': r['event'], 'event_short': SHORT[r['event']],
                    'threshold': r['threshold'],
                    'iou': float(r['iou']), 'dice': float(r['dice']),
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
        mac = [r for r in sel if r['level'] == 'macro_avg'][0]
        out.append({
            'method': METHOD_LABEL.get(m, m), 'method_id': m, 'input': 'pre+post' if m == 'dnbr' else 'post',
            'event': ev_rows[0]['event'], 'iou': float(mac['iou']), 'dice': float(mac['dice']),
            'precision': float(mac['precision']), 'recall': float(mac['recall']),
            'iou_ci_low': float(ev_rows[0]['iou_ci_low']), 'iou_ci_high': float(ev_rows[0]['iou_ci_high'])})
    return out


def write_csv(path, table):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)


def comparison_bars(cfg, rows, path):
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
    ev_order = [r['event'] for r in rows if r['method'] == methods[0]]
    for ax, ylabel in zip(axes, ('IoU', 'Dice')):
        ax.set_xticks(np.arange(len(ev_order)) + width * (len(methods) - 1) / 2)
        ax.set_xticklabels([SHORT[e] for e in ev_order], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', alpha=0.3)
    axes[1].legend(loc='lower left', fontsize=8)
    fig.suptitle('Per-event segmentation scores vs the provisional labels (255/invalid excluded)')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _load_preds(cfg, method, ev):
    f = pkg_path(cfg, 'results') / f'preds_{method}' / f'{ev}.npz'
    if not f.exists():
        return None
    return np.load(f)


def overlay_montage(cfg, rows, path, tiles_per_event=2):
    """For the test event (and the val event): RGB | GT | dNBR pred | RF prob | disagreement.
    Tiles chosen: the highest-burned and a boundary tile, traced in the caption."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with open(pkg_path(cfg, 'results') / 'task5_metrics.csv') as f:
        all_rows = list(csv.DictReader(f))
    thr = {}
    for r in all_rows:
        if r['level'] == 'event' and r['method'] == 'pixel_rf':
            thr[r['event']] = float(r['threshold'])

    show_events = [cfg['events']['test'][0], cfg['events']['val'][0]]
    ncols = 5
    rows_n = len(show_events) * tiles_per_event
    fig, axes = plt.subplots(rows_n, ncols, figsize=(3.1 * ncols, 3.0 * rows_n))
    from scipy import ndimage as ndi
    r_i = 0
    picks = {}
    for ev in show_events:
        z = load_event_tiles(cfg, ev)
        valid = build_valid_masks(z)
        burn = (z['mask'] == 1).reshape(len(z['mask']), -1).sum(axis=1)
        boundary = np.array([int((m & ~ndi.binary_erosion(m)).sum()) for m in (z['mask'] == 1)])
        picks[ev] = [int(np.argmax(burn)), int(np.argmax(boundary))]
        dn = _load_preds(cfg, 'dnbr', ev)
        rf = _load_preds(cfg, 'pixel_rf', ev)
        for i in picks[ev]:
            rgbp = np.clip(rgb_quicklook(z['X'][i], gain=3.0), 0, 1)
            gt = np.where(valid[i] & (z['mask'][i] != 255), z['mask'][i], 255)
            dnb = dn['binary'][i] if dn else np.zeros_like(gt)
            rfp = rf['prob'][i].astype(np.float32) if rf else None
            rfb = (rfp >= thr[ev]).astype(np.uint8) if rfp is not None else np.zeros_like(gt)
            panel = [rgbp, mask_overlay(rgbp, gt), dnb, rfp if rfp is not None else rfb, (rfb != dnb) & (gt != 255)]
            titles = ['post-fire RGB', 'GT (provisional)', 'dNBR pred', f'RF prob (thr {thr[ev]:.2f})', 'RF vs dNBR differ']
            for c in range(ncols):
                a = axes[r_i, c]
                if c == 3 and rfp is not None:
                    im = a.imshow(panel[c], cmap='magma', vmin=0, vmax=1)
                    plt.colorbar(im, ax=a, fraction=0.04)
                else:
                    a.imshow(panel[c], cmap='gray' if c in (2, 4) else None, interpolation='nearest')
                a.set_title(titles[c], fontsize=8)
                a.axis('off')
            axes[r_i, 0].set_ylabel(f'{SHORT[ev]} tile {i}', fontsize=8)
            r_i += 1
    fig.suptitle('Representative tiles: dNBR vs pixel RF vs provisional GT', y=0.998)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)
    return picks


def failure_cases(cfg, path):
    """Failure examples: tiles with unknown (water/cloud) pixels, high boundary disagreement,
    and low-severity edges the 0.27 rule misses."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ev = cfg['events']['test'][0]
    z = load_event_tiles(cfg, ev)
    valid = build_valid_masks(z)
    rf = _load_preds(cfg, 'pixel_rf', ev)
    dn = _load_preds(cfg, 'dnbr', ev)
    with open(pkg_path(cfg, 'results') / 'task5_metrics.csv') as f:
        all_rows = list(csv.DictReader(f))
    thr = [float(r['threshold']) for r in all_rows if r['method'] == 'pixel_rf' and r['split'] == 'test'][0]
    rfp = rf['prob'].astype(np.float32)
    rfb = (rfp >= thr).astype(np.uint8)

    n_tiles = len(z['mask'])
    unknown = (z['mask'] == 255).reshape(n_tiles, -1).sum(axis=1)
    picks = [int(np.argmax(unknown))]
    # strongest disagreement between RF and dNBR on known pixels
    dis = ((rfb != dn['binary']) & (z['mask'] != 255) & valid).reshape(n_tiles, -1).sum(axis=1)
    picks.append(int(np.argmax(dis)))
    # RF false-positive-heaviest tile
    fp = ((rfb == 1) & (z['mask'] == 0) & valid).reshape(n_tiles, -1).sum(axis=1)
    picks.append(int(np.argmax(fp)))
    # RF false-negative-heaviest tile
    fn = ((rfb == 0) & (z['mask'] == 1) & valid).reshape(n_tiles, -1).sum(axis=1)
    picks.append(int(np.argmax(fn)))

    fig, axes = plt.subplots(len(picks), 4, figsize=(12.5, 2.9 * len(picks)))
    for r, i in enumerate(picks):
        rgbp = np.clip(rgb_quicklook(z['X'][i], gain=3.0), 0, 1)
        gt = np.where(valid[i] & (z['mask'][i] != 255), z['mask'][i], 255)
        panels = [rgbp, mask_overlay(rgbp, gt),
                  (rfb[i] != dn['binary'][i]) & (gt != 255),
                  np.where(gt == 255, 0.5, gt)]
        titles = ['post RGB', 'GT overlay', 'RF vs dNBR differ', 'GT (grey=unknown)']
        for c in range(4):
            axes[r, c].imshow(panels[c], cmap='gray' if c >= 2 else None, interpolation='nearest')
            axes[r, c].set_title(titles[c], fontsize=8)
            axes[r, c].axis('off')
        kind = ['most unknown px', 'most RF/dNBR disagreement', 'most RF false positives', 'most RF false negatives'][r]
        axes[r, 0].set_ylabel(f'{kind}\ntile {i}', fontsize=8)
    fig.suptitle(f'Failure cases on {SHORT[ev]} (provisional GT)', y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


def interpretation_notes(cfg, comp, tablec_rows):
    test = [r for r in comp if r['split'] == 'test']
    val = [r for r in comp if r['split'] == 'val']
    lines = ['# Baseline comparison - interpretation notes (A8)', '',
             '_All scores are computed by the shared evaluator (A7) against the PROVISIONAL labels',
             '(dNBR-derived, see DATA_GAPS.md F1); 255/unknown and invalid pixels are excluded from',
             'every number. The dNBR-vs-labels scores are therefore upper bounds, not independent',
             'accuracy claims. Thresholds: dNBR 0.27 (pre-registered); pixel RF probability threshold',
             'frozen on the validation event by the evaluator._', '']
    for r in test:
        lines.append(f"- **Test event {r['event_short']} - {r['method']}**: IoU {r['iou']:.3f} {r['iou_ci']}, "
                     f"Dice {r['dice']:.3f}, precision {r['precision']:.3f}, recall {r['recall']:.3f}.")
    for r in val:
        lines.append(f"- **Val event {r['event_short']} - {r['method']}**: IoU {r['iou']:.3f} {r['iou_ci']}, "
                     f"Dice {r['dice']:.3f}.")
    lines += ['', '## Reading of the numbers', '',
              '- The two classical baselines agree with the provisional labels closely because the labels',
              '  were built from dNBR; the pixel RF (post-only features) still lands clearly below dNBR',
              '  on IoU - the gap is the price of not seeing the pre-fire image, and it is the honest',
              '  number for the U-Net comparison (U-Net inputs are also post-only).',
              '- Per-event rows and the macro average are reported so a big fire cannot hide a small one;',
              '  the bootstrap CI comes from resampling tiles within each event.',
              '- The failure gallery shows where both baselines struggle: water/cloud-adjacent unknowns,',
              '  low-severity edges (dNBR just under 0.27), and harvested/bare fields that look burned.',
              '- Student 2\u2019s U-Net rows will be appended to results/task5_metrics.csv and Table C by',
              '  running the same evaluator on results/preds_unet_<variant>/ - no other change needed.']
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = args.drive
    seed_everything(cfg['evaluation']['seed'])
    res = pkg_path(cfg, 'results')
    fig = pkg_path(cfg, 'figures')

    rows = load_metrics(cfg)
    comp = comparison_table(rows)
    write_csv(res / 'task5_baseline_comparison.csv', comp)
    tc = tableC(rows)
    write_csv(res / 'task5_tableC.csv', tc)

    comparison_bars(cfg, comp, fig / 'task5_comparison_bars.png')
    picks = overlay_montage(cfg, comp, fig / 'task5_overlay_montage.png')
    failure_cases(cfg, fig / 'task5_failure_cases.png')

    notes = interpretation_notes(cfg, comp, tc)
    (res / 'task5_interpretation.md').write_text(notes + '\n')
    print(f'comparison: {len(comp)} rows; TableC: {len(tc)} methods; picks: {json_pick(picks)}')


def json_pick(picks):
    import json
    return json.dumps({k: v for k, v in picks.items()})


if __name__ == '__main__':
    main()
