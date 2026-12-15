"""A5 - dNBR baseline (Student 1).

Method (documented, pre-registered - never tuned on the test event):
    1. NBR = (B08 - B12) / (B08 + B12) per date; dNBR = NBR_pre - NBR_post (recomputed from the
       delivered tiles, so the baseline is exactly what inference will see).
    2. Seasonal offset correction (Key & Benson 2006): subtract the median dNBR of clearly
       unburned reference pixels (> 300 m from any 0.27 candidate) - the team's documented
       procedure, applied on the assembled full-scene dNBR, then re-tiled.
    3. Binary prediction: dNBR_corrected >= 0.27 (PRIMARY, literature threshold, no tuning).
       Evaluated through the shared evaluator exactly like every other method.
    4. Sensitivity variants (recorded per event in the threshold record; selection NEVER uses
       test labels - Otsu is label-free, the tuned variant is selected on the val event only):
       - per-event Otsu threshold on the dNBR histogram;
       - validation-tuned threshold (max IoU vs the provisional labels on event C; flagged as
         circular-leaning because the labels themselves are dNBR-derived).

Outputs:
    results/preds_dnbr/<event>.npz           binary (n, 64, 64) uint8 + 'threshold' scalar
    results/dnbr_maps/<event>_dnbr_full.npy  continuous full-scene corrected dNBR (float16)
    results/task5_dnbr_thresholds.json       threshold/config record (primary + variants + offsets)

Run:  python -m src.baselines.dnbr
"""
import argparse
import json

import numpy as np
from scipy import ndimage as ndi

from ..common import seed_everything,  load_config, load_event_meta, load_event_tiles, pkg_path
from ..evaluation.metrics import confusion_counts, metrics_from_counts
from ..preprocess import build_valid_masks, recompute_dnbr

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']
PRIMARY_THR = 0.27


def assemble_full(tiles, origins, p=64):
    H = int(origins[:, 0].max()) + p
    W = int(origins[:, 1].max()) + p
    out = np.zeros((H, W), tiles.dtype)
    for i, (r, c) in enumerate(origins):
        out[r:r + p, c:c + p] = tiles[i]
    return out


def offset_correct_fullscene(dnbr_rec, origins, valid, thr=PRIMARY_THR, buffer_px=30, min_ref_px=1000):
    """Team procedure on the assembled scene; returns (corrected tiled array, offset, full scene)."""
    d_full = assemble_full(dnbr_rec.astype(np.float32), origins)
    v_full = assemble_full(valid.astype(np.uint8), origins).view(bool)
    cand = (d_full >= thr) & v_full
    near = ndi.binary_dilation(cand, iterations=buffer_px) if cand.any() else cand
    ref = v_full & ~near & np.isfinite(d_full)
    offset = float(np.median(d_full[ref])) if ref.sum() >= min_ref_px else 0.0
    corrected_tiled = dnbr_rec - np.float32(offset)
    return corrected_tiled, offset, d_full


def otsu_threshold(values, hist_bins=256):
    """Otsu's inter-class variance method on a dNBR histogram restricted to [-1, 1]."""
    v = np.clip(values[np.isfinite(values)], -1.0, 1.0)
    hist, edges = np.histogram(v, bins=hist_bins, range=(-1, 1))
    hist = hist.astype(np.float64)
    total = hist.sum()
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = total - w0
    csum = np.cumsum(hist * centers)
    mu0 = csum / np.maximum(w0, 1e-12)
    mu_tot = csum[-1] / total
    mu1 = (csum[-1] - csum) / np.maximum(w1, 1e-12)
    between = w0 * w1 * (mu0 - mu1) ** 2
    k = int(np.nanargmax(between))
    return float(centers[k])


def metrics_at(pred, gt, valid):
    return metrics_from_counts(confusion_counts(pred, gt, valid))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = args.drive
    seed_everything(cfg['evaluation']['seed'])
    res = pkg_path(cfg, 'results')
    pdir = res / 'preds_dnbr'; pdir.mkdir(exist_ok=True)
    mdir = res / 'dnbr_maps'; mdir.mkdir(exist_ok=True)

    record = {'primary_threshold': PRIMARY_THR,
              'method': 'dNBR >= 0.27 on seasonal-offset-corrected dNBR (Key & Benson 2006)',
              'nbr_formula': 'NBR = (B08 - B12)/(B08 + B12); dNBR = NBR_pre - NBR_post',
              'offset_rule': 'median of valid pixels > 300 m from any 0.27 candidate (min 1000 px)',
              'note': 'dNBR output is a binary rule at the pre-registered threshold; sensitivity '
                      'variants below are reported per event but were never selected on test labels.',
              'events': {}}
    for ev in EVENTS:
        meta = load_event_meta(cfg, ev)
        z = load_event_tiles(cfg, ev)
        dnbr_rec = recompute_dnbr(z)                      # raw, from delivered tiles
        valid = build_valid_masks(z)
        corrected, offset, d_full = offset_correct_fullscene(dnbr_rec, z['origins'], valid)
        binary = (corrected >= PRIMARY_THR).astype(np.uint8)
        binary[valid == 0] = 255            # A5 step 4: invalid pixels are never predicted as
                                            # unburned (or burned); they carry the ignore value
        np.savez_compressed(pdir / f'{ev}.npz', binary=binary, threshold=np.float32(PRIMARY_THR))
        np.save(mdir / f'{ev}_dnbr_full.npy', d_full.astype(np.float16))

        rec = {'dnbr_offset_meta': meta['dnbr_offset'], 'dnbr_offset_recomputed': float(offset),
               'primary_binary_px': int(binary.sum()), 'predicted_unburned_px': int((binary == 0).sum())}

        # sensitivity variant 1: label-free per-event Otsu
        otsu_t = otsu_threshold(corrected)
        m_otsu = metrics_at((corrected >= otsu_t).astype(np.uint8), z['mask'], valid)
        rec['otsu_threshold_labelfree'] = round(otsu_t, 4)
        rec['otsu_iou'] = round(m_otsu['iou'], 4)

        # sensitivity variant 2: threshold tuned on the VALIDATION event only
        if ev in cfg['events']['val']:
            best_t, best_iou = PRIMARY_THR, -1.0
            for t in [round(float(x), 2) for x in np.arange(0.10, 0.61, 0.05)]:
                mi = metrics_at((corrected >= t).astype(np.uint8), z['mask'], valid)['iou']
                if mi > best_iou:
                    best_t, best_iou = t, mi
            rec['val_tuned_threshold'] = best_t
            rec['val_tuned_val_iou'] = round(best_iou, 4)
            rec['caveat'] = 'labels are dNBR-derived, so this variant leans circular (documented)'
        record['events'][ev] = rec
        print(ev, json.dumps(rec))

    (res / 'task5_dnbr_thresholds.json').write_text(json.dumps(record, indent=2))
    print('dNBR baseline written to', pdir)


if __name__ == '__main__':
    main()
