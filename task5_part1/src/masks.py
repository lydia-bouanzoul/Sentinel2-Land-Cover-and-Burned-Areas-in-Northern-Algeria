"""Burned-area mask functions for Task 5, reconstructed from the team's src/masks.py
(written by Task 1 in notebooks/Task1_complete.ipynb, `%%writefile /content/repo/src/masks.py`).

Task 5 Student 1 needs the same definitions so that baselines, audits and the U-Net labels all
share one rule set. Everything here is numpy/scipy only; no raster download code is included,
because the tiles already exist in the shared Drive folder.
"""
import numpy as np
from scipy import ndimage as ndi

from .bands import NBR_NIR, NBR_SWIR, REFLECTANCE_SCALE

DNBR_BURNED = 0.27      # Key & Benson (2006): lower bound of "moderate-low" severity


def nbr(b_nir, b_swir):
    """Normalized Burn Ratio = (NIR - SWIR2) / (NIR + SWIR2). Inputs in reflectance (or DN;
    the ratio is scale-invariant as long as both bands share the same scale)."""
    return (b_nir - b_swir) / (b_nir + b_swir + 1e-8)


def dnbr_from_tiles(x_pre, x_post, scale=REFLECTANCE_SCALE):
    """dNBR = NBR(pre) - NBR(post) from tiled arrays (n, 12, H, W). Positive = vegetation lost.

    Uses the documented band pair B08 / B12 (see src.bands.NBR_NIR / NBR_SWIR).
    Accepts DN (uint16, reflectance x scale) or float reflectance; the scale is detected so the
    demo API and the offline batch path share one code path bit for bit.
    """
    a = np.asarray(x_pre)
    if np.issubdtype(a.dtype, np.integer) or float(np.nanmax(a)) > 50:
        x_pre = a.astype(np.float32) / scale
        x_post = np.asarray(x_post).astype(np.float32) / scale
    else:
        x_pre = np.asarray(x_pre, dtype=np.float32)
        x_post = np.asarray(x_post, dtype=np.float32)
    pre = nbr(x_pre[:, NBR_NIR], x_pre[:, NBR_SWIR])
    post = nbr(x_post[:, NBR_NIR], x_post[:, NBR_SWIR])
    return pre - post


def dnbr_offset_corrected(d, valid, thr=DNBR_BURNED, buffer_px=30, min_ref_px=1000):
    """Subtract the median dNBR of clearly unburned pixels (summer-drying bias; Key & Benson 2006).

    Reference pixels = valid pixels farther than `buffer_px` (300 m at 10 m) from any pixel above
    `thr`. Returns (corrected dNBR, offset). If too few reference pixels exist, offset = 0.
    """
    cand = (d >= thr) & valid
    near = ndi.binary_dilation(cand, iterations=buffer_px) if cand.any() else cand
    ref = valid & ~near & np.isfinite(d)
    if ref.sum() < min_ref_px:
        return d, 0.0
    offset = float(np.median(d[ref]))
    return d - offset, offset


def _fill_small_holes(m, max_hole_px):
    """Fill only enclosed background regions smaller than max_hole_px."""
    holes = ndi.binary_fill_holes(m) & ~m
    lab, n = ndi.label(holes)
    if n == 0:
        return m
    sizes = ndi.sum(holes, lab, index=np.arange(1, n + 1))
    small = np.isin(lab, np.arange(1, n + 1)[sizes < max_hole_px])
    return m | small


def burned_mask(d, valid, thr=DNBR_BURNED, min_pixels=20, max_hole_px=50, water=None):
    """1 = burned, 0 = unburned, 255 = ignore (cloud, shadow, no data, water).

    d        dNBR (ideally offset-corrected)
    valid    bool array, True where both dates are clear
    water    optional bool array; water is set to 255 (dNBR is meaningless on water)
    """
    valid = valid & np.isfinite(d)
    if water is not None:
        valid = valid & ~water
    m = (np.nan_to_num(d) >= thr) & valid
    m = ndi.binary_opening(m, iterations=1)                 # remove salt-and-pepper
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
        m = np.isin(lab, np.arange(1, n + 1)[sizes >= min_pixels])   # drop blobs < 20 px (0.2 ha)
    m = _fill_small_holes(m, max_hole_px) & valid
    out = m.astype(np.uint8)
    out[~valid] = 255
    return out


def mask_agreement(auto, manual):
    """IoU, precision and recall of an automatic mask against a hand-corrected one (255 ignored).

    This is the 'how noisy are our training labels' number for the report.
    """
    ok = (auto != 255) & (manual != 255)
    a, m = (auto == 1) & ok, (manual == 1) & ok
    inter, union = (a & m).sum(), (a | m).sum()
    return {'iou': float(inter / union) if union else float('nan'),
            'precision': float(inter / a.sum()) if a.sum() else float('nan'),
            'recall': float(inter / m.sum()) if m.sum() else float('nan'),
            'pixels_compared': int(ok.sum())}


def mask_components(mask):
    """Number each burned blob so it can be kept or dropped by hand. Returns (labels, n, sizes)."""
    lab, n = ndi.label(mask == 1)
    sizes = ndi.sum(mask == 1, lab, index=np.arange(1, n + 1)).astype(int) if n else np.array([], int)
    return lab, n, sizes


def correct_mask(mask, drop_ids=(), erase_boxes=(), add_boxes=(), d=None, add_thr=0.1):
    """Hand correction of an automatic mask, written down as code so it is reproducible.

    drop_ids     blob numbers from show_components that are NOT fire (harvested fields, quarries...)
    erase_boxes  (r0, r1, c0, c1) rectangles set to unburned
    add_boxes    (r0, r1, c0, c1) rectangles where pixels with dNBR >= add_thr become burned
                 (low-severity edges the 0.27 threshold missed); needs d
    """
    out = mask.copy()
    lab, _, _ = mask_components(mask)
    out[np.isin(lab, list(drop_ids)) & (out == 1)] = 0
    for r0, r1, c0, c1 in erase_boxes:
        sub = out[r0:r1, c0:c1]; sub[sub == 1] = 0
    for r0, r1, c0, c1 in add_boxes:
        sub = out[r0:r1, c0:c1]
        sub[(np.nan_to_num(d[r0:r1, c0:c1]) >= add_thr) & (sub != 255)] = 1
    return out
