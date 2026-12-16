"""A3 - Ground-truth mask audit and quality control (Task 5, student 1).

The reference masks are *provisional*: they were produced by thresholding offset-corrected dNBR (0.27),
morphological opening, small-hole filling, and masking water / cloud / shadow pixels to 255. This module

  1. documents the label provenance in a label-source table,
  2. quantifies mask quality per event (value counts, burned fractions, per-tile pathologies,
     agreement with the threshold rule recomputed from the delivered tiles, dNBR provenance
     regression that exposes finding F2),
  3. renders a QC montage (full-scene RGB post, mask overlay, recomputed dNBR, disagreement map),
  4. ranks tiles by how much they need HUMAN hand-correction (the plan's "30 to 50 tiles"),
     ready for the team's `correct_mask` workflow (drop_ids / erase_boxes / add_boxes).

A missing stored dNBR is recomputed; a missing full-scene archive is rebuilt from the tiles at their
origins; an event without burned pixels is reported, never a crash.

Outputs:
    results/task5_label_sources.csv
    results/task5_mask_audit.csv
    results/task5_review_priority.csv
    figures/task5_qc_montage.png

Run:  python -m src.mask_audit
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .masks import DNBR_BURNED
from .task5_common import (all_events, assemble_full, build_valid_masks, event_path, is_synthetic,
                            load_event_meta, load_split, mask_overlay, recompute_dnbr, rgb_quicklook,
                            seed_everything, write_csv)

DEFAULT_ROOT = Path('task5_part1')


def _stored_or_recomputed(z):
    if 'dnbr' in z:
        return z['dnbr'].astype(np.float32), 'stored'
    if 'X_pre' in z:
        return recompute_dnbr(z), 'recomputed'
    return None, 'unavailable'


def audit_event(event_dir, ev, data_meta_dir=None):
    """One row of quantitative mask-quality statistics for one event."""
    z = dict(np.load(event_path(event_dir, ev)))
    meta = load_event_meta(event_dir, ev, data_meta_dir)
    mask = z['mask'] if 'mask' in z else None
    if mask is None:
        raise ValueError(f'{ev}: no mask array')
    valid = build_valid_masks(z).astype(bool)
    dnbr_st, source = _stored_or_recomputed(z)
    if dnbr_st is None:
        return {'event': ev, 'synthetic': is_synthetic(meta), 'dnbr_source': source,
                'notes': 'no stored dNBR and no X_pre: provenance regression skipped'}, mask
    dnbr_rec = recompute_dnbr(z) if 'X_pre' in z else dnbr_st
    known = mask != 255
    burned = mask == 1
    per_tile_burn = burned.reshape(len(mask), -1).mean(axis=1)
    unknown_frac = (mask == 255).mean()

    # F2: stored vs recomputed dNBR regression (only where both are finite and >= 2 pixels)
    sel = known & np.isfinite(dnbr_rec) & np.isfinite(dnbr_st)
    if sel.sum() >= 2 and np.std(dnbr_rec[sel]) > 0:
        corr = float(np.corrcoef(dnbr_rec[sel], dnbr_st[sel])[0, 1])
        slope, intercept = [float(v) for v in np.polyfit(dnbr_rec[sel], dnbr_st[sel], 1)]
    else:
        corr, slope, intercept = None, None, None

    rec = ((dnbr_rec >= 0.27) & valid)
    rec = np.where(valid, rec, 255).astype(np.uint8)
    dis = known & (rec != mask)
    dis_dist = float(np.percentile(np.abs(dnbr_rec[dis & known] - 0.27), 50)) if dis.any() else 0.0
    all_zero = int(((mask == 0).reshape(len(mask), -1).all(axis=1)).sum())
    all_one = int(((mask == 1).reshape(len(mask), -1).all(axis=1)).sum())
    burned_in_invalid = int((burned & ~valid).sum())
    lab, n = ndi.label(burned)
    sizes = ndi.sum(burned, lab, index=np.arange(1, n + 1)).astype(int) if n else np.array([0], int)
    mc = meta.get('manual_correction', {}) or {}
    avm = meta.get('auto_vs_manual', {}) or {}
    row = {
        'event': ev, 'synthetic': is_synthetic(meta), 'dnbr_source': source,
        'burned_px': int(burned.sum()), 'unburned_px': int((mask == 0).sum()),
        'unknown_px': int((mask == 255).sum()),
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
        'dnbr_stored_vs_recomputed_corr': None if corr is None else round(corr, 4),
        'dnbr_stored_vs_recomputed_slope': None if slope is None else round(slope, 4),
        'dnbr_stored_vs_recomputed_intercept': None if intercept is None else round(intercept, 4),
        'offset_in_meta': meta.get('dnbr_offset', ''),
        'manual_corrections': json.dumps(mc), 'auto_vs_manual_iou': avm.get('iou', ''),
    }
    return row, mask


def label_source_rows(event_dir, events, data_meta_dir=None):
    rows = []
    for ev in events:
        m = load_event_meta(event_dir, ev, data_meta_dir)
        mc = m.get('manual_correction', {}) or {}
        rows.append({
            'event': ev, 'synthetic': is_synthetic(m),
            'label_source': 'dNBR threshold (offset-corrected) - PROVISIONAL, not independent',
            'independence': 'NO - derived from the same index as the dNBR baseline (finding F1)',
            'production_rule': 'dNBR>=0.27 -> binary_opening(1) -> drop blobs<20px -> fill holes<50px -> water/cloud/shadow/nodata=255',
            'threshold': m.get('dnbr_threshold', DNBR_BURNED), 'offset': m.get('dnbr_offset', ''),
            'export_version': m.get('version', ''),
            'pre_window': ' .. '.join(m.get('pre', []) or ['', '']),
            'post_window': ' .. '.join(m.get('post', []) or ['', '']),
            'product': m.get('product', ''),
            'scl_codes_masked': '0,1,3,8,9,10 (+ water 6)',
            'manual_correction': 'some' if any(mc.get(k) for k in ('drop_ids', 'erase_boxes', 'add_boxes')) else 'none yet (record empty)',
            'independent_reference_available': 'NO - Copernicus EMS polygon named in source field not in the repo',
            'source_reference': str(m.get('source', ''))[:120]})
    return rows


def review_priority(event_dir, events, splits, top_n=45):
    """Rank tiles for hand correction: boundary-heavy, unknown-heavy, threshold-ambiguous tiles,
    low-severity-edge candidates, tiny blobs. Test event first, then val, then train."""
    rows = []
    for ev in events:
        split = next((s for s in ('train', 'val', 'test') if ev in splits.get(s, [])), 'train')
        try:
            z = dict(np.load(event_path(event_dir, ev)))
        except (FileNotFoundError, OSError):
            continue
        if 'mask' not in z:
            continue
        mask = z['mask']
        dnbr_rec = recompute_dnbr(z) if 'X_pre' in z else None
        valid = build_valid_masks(z).astype(bool)
        for i in range(len(mask)):
            m = mask[i]
            known = m != 255
            burned = m == 1
            er = valid[i] & known
            if er.sum() == 0:
                continue
            boundary = 0.0
            if burned.any():
                b = burned & ndi.binary_dilation(burned) & ~ndi.binary_erosion(burned)
                boundary = float((b & er).sum() / max(1, er.sum()))
            unknown = float((m == 255).mean())
            ambig = float((er & (np.abs(dnbr_rec[i] - 0.27) < 0.05)).sum() / max(1, er.sum())) if dnbr_rec is not None else 0.0
            low_edge = float((er & ~burned & (dnbr_rec[i] >= 0.10) & (dnbr_rec[i] < 0.27)).sum() / max(1, er.sum())) if dnbr_rec is not None else 0.0
            lab, nl = ndi.label(burned)
            tiny = 0.0
            if nl:
                sizes = ndi.sum(burned, lab, index=np.arange(1, nl + 1))
                tiny = float((sizes < 20).sum() / nl)
            score = 2.0 * boundary + 1.5 * unknown + 1.0 * ambig + 0.8 * low_edge + 0.5 * tiny
            rows.append({'event': ev, 'split': split, 'tile_index': i, 'priority': round(score, 4),
                         'boundary_frac': round(boundary, 4), 'unknown_frac': round(unknown, 4),
                         'ambiguous_frac': round(ambig, 4), 'low_severity_edge_frac': round(low_edge, 4),
                         'tiny_blob_frac': round(tiny, 4),
                         'drop_ids': '', 'erase_boxes': '', 'add_boxes': ''})
    rows.sort(key=lambda r: -r['priority'])
    test_rows = [r for r in rows if r['split'] == 'test'][:top_n]
    val_rows = [r for r in rows if r['split'] == 'val'][:15]
    return test_rows + val_rows


def _full_scene(event_dir, ev, z):
    """Return (post_full, dnbr_full, mask_full) at full-scene size, rebuilding when the archive is absent."""
    org = z.get('origins')
    full_path = Path(event_dir) / f'{ev}_full.npz'
    if full_path.exists():
        f = np.load(full_path)
        post = f['post'] if 'post' in f.files else None
        dn = f['dnbr'] if 'dnbr' in f.files else None
        m = f['mask'] if 'mask' in f.files else None
        if post is not None and dn is not None and m is not None:
            return post, dn, m
    if org is None:
        return None, None, None
    h, w = z['X'].shape[2:]
    H, W = int(org[:, 0].max()) + h, int(org[:, 1].max()) + w
    post = assemble_full(z['X'], org, H, W) if z['X'].ndim == 4 else None
    dn = assemble_full(z['dnbr'] if 'dnbr' in z else recompute_dnbr(z), org, H, W)
    m = assemble_full(z['mask'], org, H, W)
    return post, dn, m


def qc_montage(event_dir, events, path):
    """4 rows (events) x 4 panels: RGB post, mask overlay, stored dNBR, disagreement map."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    events = [e for e in events if event_path(event_dir, e).exists()]
    if not events:
        return False
    fig, axes = plt.subplots(len(events), 4, figsize=(16, 4 * len(events)), squeeze=False)
    for r, ev in enumerate(events):
        z = dict(np.load(event_path(event_dir, ev)))
        post, dn, mask = _full_scene(event_dir, ev, z)
        if post is None or mask is None:
            axes[r, 0].text(0.5, 0.5, f'{ev}\nno full scene', ha='center')
            axes[r, 0].axis('off')
            continue
        rgb = rgb_quicklook(post if np.nanmax(post) > 50 else post * 10000, gain=3.0)
        ds = max(1, max(rgb.shape[:2]) // 500)
        rgb_s, mask_s = rgb[::ds, ::ds], mask[::ds, ::ds]
        axes[r, 0].imshow(rgb_s); axes[r, 0].set_title(f'{ev}\npost-fire RGB', fontsize=9)
        axes[r, 1].imshow(mask_overlay(rgb_s, mask_s))
        axes[r, 1].set_title('mask overlay (red burned, grey unknown)', fontsize=9)
        if dn is not None:
            im = axes[r, 2].imshow(dn[::ds, ::ds], cmap='RdYlGn_r', vmin=-0.5, vmax=1.0)
            axes[r, 2].set_title('dNBR (offset-corrected)', fontsize=9)
            rule = np.where(mask != 255, (dn >= 0.27), 255).astype(np.uint8)
            dis = (mask != rule) & (mask != 255) & (rule != 255)
            axes[r, 3].imshow(np.where(dis[::ds, ::ds], 1, 0),
                              cmap=ListedColormap(['white', 'red']), interpolation='nearest')
            axes[r, 3].set_title(f'mask vs plain rule: {int(dis.sum())} px differ', fontsize=9)
        else:
            axes[r, 2].text(0.5, 0.5, 'dNBR unavailable', ha='center'); axes[r, 2].axis('off')
            axes[r, 3].axis('off')
        for c in range(4):
            axes[r, c].axis('off')
    fig.suptitle('Task 5 A3 - mask QC montage (red = rule/mask disagreement)', y=0.995)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=85)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles')
    ap.add_argument('--data_meta', default=None, help='folder with <event>.json (default: the event folder)')
    ap.add_argument('--splits', default=None, help='split file (default: task5_part1/splits/events_split.json)')
    ap.add_argument('--events', nargs='+', default=None, help='restrict to these events (default: the split)')
    ap.add_argument('--out', default=str(DEFAULT_ROOT / 'results'), help='output folder')
    ap.add_argument('--fig_dir', default=str(DEFAULT_ROOT / 'figures'), help='figure folder')
    ap.add_argument('--top_n', type=int, default=45)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    event_dir = Path(a.event_dir)
    if not event_dir.exists():
        raise SystemExit(f'event folder not found: {event_dir}\nProvide a local full event archive '
                         'folder with --event_dir. To generate an isolated synthetic fixture, run '
                         'python scripts/make_synthetic_event.py --all and pass its events folder.')
    data_meta = Path(a.data_meta) if a.data_meta else event_dir
    split_path = a.splits or str(DEFAULT_ROOT / 'splits' / 'events_split.json')
    splits = load_split(split_path) if Path(split_path).exists() else {}
    events = a.events or (all_events(splits) if splits else [])
    seed_everything(a.seed)
    out = Path(a.out)

    labels = label_source_rows(event_dir, events, data_meta)
    audits = []
    for ev in events:
        row, _ = audit_event(event_dir, ev, data_meta)
        audits.append(row)
        print(ev, '| agree_rule_on_recomputed:', row.get('agree_rule_on_recomputed'),
              '| corr:', row.get('dnbr_stored_vs_recomputed_corr'),
              '| slope:', row.get('dnbr_stored_vs_recomputed_slope'))
    prio = review_priority(event_dir, events, splits, a.top_n)
    write_csv(out / 'task5_label_sources.csv', labels)
    write_csv(out / 'task5_mask_audit.csv', audits)
    write_csv(out / 'task5_review_priority.csv', prio,
              fieldnames=['event', 'split', 'tile_index', 'priority', 'boundary_frac', 'unknown_frac',
                          'ambiguous_frac', 'low_severity_edge_frac', 'tiny_blob_frac',
                          'drop_ids', 'erase_boxes', 'add_boxes'])
    qc_montage(event_dir, events, Path(a.fig_dir) / 'task5_qc_montage.png')
    print(f'review priority: {len(prio)} tiles listed '
          f'({sum(1 for r in prio if r["split"] == "test")} test)')
    print(f'label sources, mask audit, review priority, QC montage -> {out} / {a.fig_dir}')


if __name__ == '__main__':
    main()
