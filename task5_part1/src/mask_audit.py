"""A3 - Ground-truth mask audit and quality control (Student 1).

The reference masks in the shared Drive are *provisional*: they were produced by thresholding
offset-corrected dNBR (0.27), morphological opening, small-hole filling, and masking water /
cloud / shadow pixels to 255. This module

  1. documents the label provenance in a label-source table,
  2. quantifies mask quality per event (value counts, burned fractions, per-tile pathologies,
     agreement with the threshold rule recomputed from the delivered tiles, dNBR provenance
     regression that exposes finding F2),
  3. renders a QC montage (full-scene RGB post, mask overlay, recomputed dNBR, disagreement map),
  4. ranks tiles by how much they need HUMAN hand-correction (the plan's "30 to 50 tiles"),
     ready for the team's `correct_mask` workflow (drop_ids / erase_boxes / add_boxes).

Outputs:
    results/task5_label_sources.csv
    results/task5_mask_audit.csv
    results/task5_review_priority.csv
    figures/task5_qc_montage.png

Run:  python -m src.mask_audit
"""
import argparse
import csv
import json

import numpy as np

from .common import seed_everything,  load_config, load_event_full, load_event_meta, load_event_tiles, mask_overlay, pkg_path, rgb_quicklook
from .masks import dnbr_offset_corrected, dnbr_from_tiles
from .preprocess import build_valid_masks, recompute_dnbr

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']


def rule_recomputed(dnbr_rec, valid, thr=0.27):
    """The mask rule applied to the RECOMPUTED dNBR (without offset correction) - for agreement stats."""
    m = (dnbr_rec >= thr) & valid
    out = np.where(valid, m, 255).astype(np.uint8)
    return out


def agreement(pred, gt):
    """IoU/precision/recall between binary prediction and GT, ignoring 255 in both."""
    ok = (pred != 255) & (gt != 255)
    p, g = (pred == 1) & ok, (gt == 1) & ok
    tp = (p & g).sum()
    iou = tp / max(1, (p | g).sum())
    return {'iou': round(float(iou), 5),
            'precision': round(float(tp / max(1, p.sum())), 5),
            'recall': round(float(tp / max(1, g.sum())), 5)}


def audit_event(cfg, ev):
    meta = load_event_meta(cfg, ev)
    z = load_event_tiles(cfg, ev)
    mask, dnbr_st = z['mask'], z['dnbr'].astype(np.float32)
    valid = build_valid_masks(z).astype(bool)
    dnbr_rec = recompute_dnbr(z)
    rec = rule_recomputed(dnbr_rec, valid.astype(bool), thr=0.27)

    known = mask != 255
    burned = mask == 1
    per_tile_burn = burned.reshape(len(mask), -1).mean(axis=1)
    unknown_frac = (mask == 255).mean()

    # F2: stored vs recomputed dNBR regression
    a = np.vstack([dnbr_rec[known], dnbr_st[known]])
    corr = float(np.corrcoef(a)[0, 1])
    slope, intercept = [float(v) for v in np.polyfit(dnbr_rec[known], dnbr_st[known], 1)]

    # disagreements of the stored mask vs the rule on recomputed dNBR: how far from the threshold?
    dis = known & (rec != mask)
    dis_dist = float(np.percentile(np.abs(dnbr_rec[dis & known] - 0.27), 50)) if dis.any() else 0.0

    # per-tile pathologies
    all_zero = int(((mask == 0).reshape(len(mask), -1).all(axis=1)).sum())
    all_one = int(((mask == 1).reshape(len(mask), -1).all(axis=1)).sum())
    burned_in_invalid = int((burned & ~valid).sum())
    # connected-component size spectrum (large blobs = plausible fire perimeters)
    from scipy import ndimage as ndi
    lab, n = ndi.label(burned)
    sizes = ndi.sum(burned, lab, index=np.arange(1, n + 1)).astype(int) if n else np.array([0])
    mc = meta.get('manual_correction', {})
    avm = meta.get('auto_vs_manual', {})

    row = {
        'event': ev,
        'burned_px': int(burned.sum()), 'unburned_px': int((mask == 0).sum()), 'unknown_px': int((mask == 255).sum()),
        'burned_fraction_known': round(float(burned.sum() / max(1, known.sum())), 4),
        'unknown_fraction': round(float(unknown_frac), 4),
        'per_tile_burn_p50': round(float(np.percentile(per_tile_burn, 50)), 4),
        'per_tile_burn_p95': round(float(np.percentile(per_tile_burn, 95)), 4),
        'tiles_all_zero': all_zero, 'tiles_all_one': all_one,
        'burned_px_in_invalid': burned_in_invalid,
        'blobs': int(n), 'blob_px_p50': int(np.median(sizes)), 'blob_largest': int(sizes.max()),
        'agree_stored_thr': round(float((mask[known] == ((dnbr_st >= 0.27)[known])).mean()), 5),
        'agree_rule_on_recomputed': round(float((mask[known] == (rec == 1)[known]).mean()), 5),
        'disagree_px': int(dis.sum()), 'disagree_dist_p50_from_thr': round(dis_dist, 4),
        'dnbr_stored_vs_recomputed_corr': round(corr, 4),
        'dnbr_stored_vs_recomputed_slope': round(slope, 4),
        'dnbr_stored_vs_recomputed_intercept': round(intercept, 4),
        'offset_in_meta': meta['dnbr_offset'],
        'manual_corrections': json.dumps(mc), 'auto_vs_manual_iou': avm.get('iou', ''),
    }
    return row, mask, dnbr_rec, valid


def label_source_rows(cfg):
    rows = []
    for ev in EVENTS:
        m = load_event_meta(cfg, ev)
        rows.append({
            'event': ev,
            'label_source': 'dNBR threshold (offset-corrected) - PROVISIONAL, not independent',
            'independence': 'NO - derived from the same index as the dNBR baseline (finding F1)',
            'production_rule': 'dNBR>=0.27 -> binary_opening(1) -> drop blobs<20px -> fill holes<50px -> water/cloud/shadow/nodata=255',
            'threshold': m['dnbr_threshold'], 'offset': m['dnbr_offset'],
            'export_version': m.get('version'), 'pre_window': f"{m['pre'][0]}..{m['pre'][1]}",
            'post_window': f"{m['post'][0]}..{m['post'][1]}",
            'product': m['product'],
            'scl_codes_masked': '0,1,3,8,9,10 (+ water 6)',
            'manual_correction': 'none yet (record empty)' if not any(
                m.get('manual_correction', {}).get(k) for k in ('drop_ids', 'erase_boxes', 'add_boxes')) else 'some',
            'independent_reference_available': 'NO - Copernicus EMS polygon named in source field not on Drive',
            'source_reference': m['source'][:120],
        })
    return rows


def review_priority(cfg, top_n=45):
    """Rank tiles for hand correction: boundary-heavy, unknown-heavy, threshold-ambiguous tiles,
    low-severity-edge candidates, tiny blobs. Test event first, then val, then train."""
    rows = []
    for ev in EVENTS:
        split = ('test' if ev in cfg['events']['test'] else 'val' if ev in cfg['events']['val'] else 'train')
        z = load_event_tiles(cfg, ev)
        mask = z['mask'].astype(np.int16)
        dnbr_rec = recompute_dnbr(z)
        valid = build_valid_masks(z).astype(bool)
        n = len(mask)
        for i in range(n):
            m, d = mask[i], dnbr_rec[i]
            known = m != 255
            burned = m == 1
            er = valid[i] & known
            if er.sum() == 0:
                continue
            boundary = 0.0
            if burned.any():
                b = ndi_binary_boundary(burned)
                boundary = float((b & er).sum() / max(1, er.sum()))
            unknown = float((m == 255).mean())
            ambig = float((er & (np.abs(d - 0.27) < 0.05)).sum() / max(1, er.sum()))
            low_edge = float((er & ~burned & (d >= 0.10) & (d < 0.27)).sum() / max(1, er.sum()))
            tiny = 0.0
            lab, nl = ndi_label(burned)
            if nl:
                sizes = ndi_sum(burned, lab, index=np.arange(1, nl + 1))
                tiny = float((sizes < 20).sum() / nl) if nl else 0.0
            score = (2.0 * boundary + 1.5 * unknown + 1.0 * ambig + 0.8 * low_edge + 0.5 * tiny)
            rows.append({'event': ev, 'split': split, 'tile_index': i, 'priority': round(score, 4),
                         'boundary_frac': round(boundary, 4), 'unknown_frac': round(unknown, 4),
                         'ambiguous_frac': round(ambig, 4), 'low_severity_edge_frac': round(low_edge, 4),
                         'tiny_blob_frac': round(tiny, 4),
                         'drop_ids': '', 'erase_boxes': '', 'add_boxes': ''})
    rows.sort(key=lambda r: -r['priority'])
    test_rows = [r for r in rows if r['split'] == 'test'][:top_n]
    val_rows = [r for r in rows if r['split'] == 'val'][:15]
    return test_rows + val_rows


def ndi_binary_boundary(m):
    from scipy import ndimage as ndi
    return m & ndi.binary_dilation(m) & ~ndi.binary_erosion(m)


def ndi_label(m):
    from scipy import ndimage as ndi
    return ndi.label(m)


def ndi_sum(m, lab, index):
    from scipy import ndimage as ndi
    return ndi.sum(m, lab, index=index)


def qc_montage(cfg, path):
    """4 rows (events) x 4 panels: RGB post, mask overlay, recomputed dNBR, disagreement map."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for r, ev in enumerate(EVENTS):
        z = load_event_tiles(cfg, ev)
        full = load_event_full(cfg, ev)
        row, mask, dnbr_rec, valid = audit_event(cfg, ev)
        post = full['post'].astype(np.float32)
        rgb = rgb_quicklook(post, gain=3.0)
        # downsample for display
        ds = 4
        rgb_s = rgb[::ds, ::ds]
        mask_full = np.zeros_like(full['mask'])
        for i, (rr, cc) in enumerate(z['origins']):
            mask_full[rr:rr + 64, cc:cc + 64] = mask[i]
        # disagreement between the stored mask and the plain threshold rule on the stored
        # (offset-corrected) dNBR - the difference is exactly the documented cleanup steps
        # (opening, small-hole fill, water/cloud -> 255), not a data mismatch
        rule_stored = np.where(full['mask'].astype(np.int16) != 255,
                               (full['dnbr'].astype(np.float32) >= 0.27), 255).astype(np.uint8)
        dis = (mask_full != rule_stored) & (mask_full != 255) & (rule_stored != 255)
        dis_px = int(dis.sum())

        axes[r, 0].imshow(rgb_s)
        axes[r, 0].set_title(f'{ev.replace("_", " ")}\npost-fire RGB', fontsize=9)
        axes[r, 1].imshow(mask_overlay(rgb_s, mask_full[::ds, ::ds]))
        axes[r, 1].set_title(f"mask overlay (burned {row['burned_fraction_known']})", fontsize=9)
        im = axes[r, 2].imshow(full['dnbr'].astype(np.float32)[::ds, ::ds], cmap='RdYlGn_r', vmin=-0.5, vmax=1.0)
        axes[r, 2].set_title('dNBR stored (offset-corrected)', fontsize=9)
        axes[r, 3].imshow(np.where(dis[::ds, ::ds], 1, 0), cmap=ListedColormap(['white', 'red']), interpolation='nearest')
        axes[r, 3].set_title(f"mask vs plain-threshold rule\ndisagreement {dis_px} px (cleanup steps)", fontsize=9)
        for c in range(4):
            axes[r, c].axis('off')
    fig.suptitle('Task 5 A3 - mask QC montage (red = rule/mask disagreement)', y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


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

    with open(res / 'task5_label_sources.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(label_source_rows(cfg)[0].keys()))
        w.writeheader(); w.writerows(label_source_rows(cfg))

    audits = []
    for ev in EVENTS:
        row, *_ = audit_event(cfg, ev)
        audits.append(row)
        print(ev, '| agree_rule_on_recomputed:', row['agree_rule_on_recomputed'],
              '| corr:', row['dnbr_stored_vs_recomputed_corr'], '| slope:', row['dnbr_stored_vs_recomputed_slope'])
    with open(res / 'task5_mask_audit.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audits[0].keys()))
        w.writeheader(); w.writerows(audits)

    prio = review_priority(cfg)
    with open(res / 'task5_review_priority.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(prio[0].keys()))
        w.writeheader(); w.writerows(prio)
    print(f'review priority: {len(prio)} tiles listed ({sum(1 for r in prio if r["split"]=="test")} test)')

    qc_montage(cfg, fig / 'task5_qc_montage.png')
    print('QC montage written')


if __name__ == '__main__':
    main()
