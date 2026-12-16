"""Burned-area masks from Sentinel-2: NBR, dNBR, seasonal offset, cleaning, quality checks.

Replaces the mask functions of Part1 section 2.2. Two changes:

1. `dnbr_offset_corrected`: summer drying lowers NBR even where nothing burned, so raw dNBR is
   biased upward between a July "pre" image and an August "post" image. Following Key & Benson
   (2006), we subtract the median dNBR of clearly unburned pixels (far from any candidate burn).
2. `burned_mask`: `binary_fill_holes` filled EVERY enclosed unburned area, however large (a
   1 km2 village or an unburned ridge inside a fire perimeter became "burned"). Now only holes
   smaller than `max_hole_px` are filled (default 50 px = 0.5 ha at 10 m).
"""
import numpy as np
from scipy import ndimage as ndi

DNBR_BURNED = 0.27      # Key & Benson (2006): lower bound of "moderate-low" severity
# Scene Classification Layer (L2A) codes treated as invalid:
# 0 no data, 1 saturated/defective, 3 cloud shadow, 8 cloud medium prob., 9 cloud high prob., 10 thin cirrus
SCL_BAD = (0, 1, 3, 8, 9, 10)
SCL_WATER = 6


def nbr(b08, b12):
    """Normalized Burn Ratio = (NIR - SWIR2) / (NIR + SWIR2). Inputs in reflectance or DN.

    The inputs are cast to float32 first: on integer arrays the subtraction can underflow when
    NIR < SWIR (a uint16 550 - 1900 wraps around and the ratio explodes).
    """
    b08 = np.asarray(b08, dtype=np.float32)
    b12 = np.asarray(b12, dtype=np.float32)
    return (b08 - b12) / (b08 + b12 + 1e-8)


def dnbr(pre8, pre12, post8, post12):
    """Positive = vegetation lost between the two dates."""
    return nbr(pre8, pre12) - nbr(post8, post12)


def dnbr_offset_corrected(d, valid, thr=DNBR_BURNED, buffer_px=30, min_ref_px=1000):
    """Subtract the median dNBR of clearly unburned pixels.

    Reference pixels = valid pixels farther than `buffer_px` (300 m) from any pixel above `thr`.
    Returns (corrected dNBR, offset). If too few reference pixels exist (box almost fully burned),
    the offset is 0 and the caller should report it.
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


def show_components(mask, rgb_post=None, min_px=200, ax=None):
    """Plot the mask with the number of every blob >= min_px written on it."""
    import matplotlib.pyplot as plt
    lab, n, sizes = mask_components(mask)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
    if rgb_post is not None:
        ax.imshow(rgb_post)
        ax.imshow(np.ma.masked_where(mask != 1, mask), cmap='autumn', alpha=0.45)
    else:
        ax.imshow(np.where(mask == 255, 0.5, mask), cmap='gray_r')
    for i in range(1, n + 1):
        if sizes[i - 1] >= min_px:
            r, c = np.argwhere(lab == i).mean(axis=0)
            ax.text(c, r, str(i), color='cyan', fontsize=9, ha='center', fontweight='bold')
    ax.axis('off')
    return lab


def correct_mask(mask, drop_ids=(), erase_boxes=(), add_boxes=(), d=None, add_thr=0.1):
    """Hand correction of an automatic mask, written down as code so it is reproducible.

    drop_ids     blob numbers from show_components that are NOT fire (harvested fields, quarries...)
    erase_boxes  (r0, r1, c0, c1) rectangles set to unburned
    add_boxes    (r0, r1, c0, c1) rectangles where pixels with dNBR >= add_thr become burned
                 (low-severity edges the 0.27 threshold missed); needs d
    """
    if add_boxes and d is None:
        raise ValueError('add_boxes needs the dNBR array d (the low-severity rule reads dNBR >= add_thr)')
    out = mask.copy()
    lab, _, _ = mask_components(mask)
    out[np.isin(lab, list(drop_ids)) & (out == 1)] = 0
    for r0, r1, c0, c1 in erase_boxes:
        sub = out[r0:r1, c0:c1]; sub[sub == 1] = 0
    for r0, r1, c0, c1 in add_boxes:
        sub = out[r0:r1, c0:c1]
        sub[(np.nan_to_num(d[r0:r1, c0:c1]) >= add_thr) & (sub != 255)] = 1
    return out


def threshold_sensitivity(d, valid, thresholds=(0.1, 0.27, 0.44, 0.66)):
    """Burned fraction for several dNBR thresholds (Key & Benson severity bounds)."""
    v = valid & np.isfinite(d)
    return {t: round(float(((d >= t) & v).sum() / max(1, v.sum())), 4) for t in thresholds}


def tile(arr, size=64, stride=None):
    """Cut (..., H, W) into (n, ..., size, size) tiles. Returns tiles and their (row, col) origins."""
    stride = stride or size
    H, W = arr.shape[-2:]
    P, O = [], []
    for r in range(0, H - size + 1, stride):
        for c in range(0, W - size + 1, stride):
            P.append(arr[..., r:r + size, c:c + size])
            O.append((r, c))
    return np.stack(P), np.array(O)


def clear_tiles(valid_tiles, min_clear=0.9):
    return valid_tiles.reshape(len(valid_tiles), -1).mean(axis=1) >= min_clear
