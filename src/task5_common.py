"""Shared helpers for the Task 5 part 1 pipeline (A1-A9).

These are the same conventions as the team's `src/bands.py` and `src/masks.py`; nothing here needs the
team Google Drive. Every function takes an explicit `event_dir` (a folder holding `<event>.npz` and
optionally `<event>.json`), so the pipeline runs on the bundled synthetic project, on a laptop copy of
the Drive folder, or on a synthetic project built by `src.evaluation.synthetic`.
"""
import csv
import json
import random
import subprocess
from pathlib import Path

import numpy as np

from .bands import BANDS_12
from .masks import DNBR_BURNED, dnbr

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']
SHORT = {'event_A_Tizi_Ouzou_2021': 'A Tizi Ouzou 21', 'event_B_Bejaia_2023': 'B Bejaia 23',
         'event_C_Eltarf_2022': 'C El Tarf 22', 'event_D_jijel_2026': 'D Jijel 26 (test)'}
SPLIT_ORDER = ('train', 'val', 'test')
RGB_BANDS = ('B04', 'B03', 'B02')
SWIR_FALSE_BANDS = ('B12', 'B08', 'B04')
REF_SCALE = 10000.0


def seed_everything(seed=0):
    """Seed python's random, numpy and torch (when installed), like the team's training code."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def load_split(path):
    """Read the frozen event split (train / val / test)."""
    return json.loads(Path(path).read_text())


def all_events(splits):
    return [e for s in SPLIT_ORDER for e in splits.get(s, [])]


def event_path(event_dir, event):
    return Path(event_dir) / f'{event}.npz'


def load_event_meta(event_dir, event, data_meta_dir=None):
    """Event metadata: `<event_dir>/<event>.json`, else `<data_meta_dir>/<event>.json`, else {}.

    Missing optional keys are the caller's problem; this function never raises on a missing file.
    """
    candidates = [Path(event_dir) / f'{event}.json']
    if data_meta_dir:
        candidates.append(Path(data_meta_dir) / f'{event}.json')
    for p in candidates:
        if p.exists():
            try:
                return json.loads(p.read_text())
            except (ValueError, OSError):
                return {}
    return {}


def load_event_tiles(event_dir, event, keys=('X', 'X_pre', 'mask', 'origins', 'dnbr')):
    """Load the tiled arrays of one event. Only the keys that exist are returned (no KeyError)."""
    z = np.load(event_path(event_dir, event))
    return {k: z[k] for k in keys if k in z.files}


def build_valid_masks(z):
    """Valid = every band > 0 in BOTH dates (when X_pre exists). 0 DN = no clear scene."""
    if 'X' not in z:
        raise ValueError('the event npz has no X (post-fire tiles)')
    zero = (z['X'] == 0).any(axis=1)
    if 'X_pre' in z and z['X_pre'].shape == z['X'].shape:
        zero = zero | (z['X_pre'] == 0).any(axis=1)
    return (~zero).astype(np.uint8)


def recompute_dnbr(z):
    """dNBR from the delivered pre/post tiles, float32 [n, H, W] (needs X_pre)."""
    if 'X_pre' not in z:
        raise ValueError('the event npz has no X_pre (pre-fire tiles): dNBR needs both dates')
    pre8 = z['X_pre'][:, 7].astype(np.float32)
    pre12 = z['X_pre'][:, 10].astype(np.float32)
    post8 = z['X'][:, 7].astype(np.float32)
    post12 = z['X'][:, 10].astype(np.float32)
    return dnbr(pre8, pre12, post8, post12)


def assemble_full(tiles, origins, H, W):
    """Assemble tiled [n, h, w] arrays back into a full scene at the tile origins."""
    out = np.zeros((H, W), tiles.dtype)
    h, w = tiles.shape[1:3]
    for i, (r, c) in enumerate(origins):
        out[r:r + h, c:c + w] = tiles[i]
    return out


def norm_stats(event_dir, events, bands=12):
    """Per-band mean/std over the given (train) events, computed on all post-fire pixels.

    Same recipe as the team's `event_norm_stats` (train events only). Returns two float64 arrays.
    """
    s1 = s2 = None
    n = 0
    for ev in events:
        z = np.load(event_path(event_dir, ev))
        x = z['X'].astype(np.float64)
        if x.shape[1] != bands:
            raise ValueError(f'{ev}: expected {bands} bands, got {x.shape[1]}')
        a, b = x.sum(axis=(0, 2, 3)), (x ** 2).sum(axis=(0, 2, 3))
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        n += x.shape[0] * x.shape[2] * x.shape[3]
    if not n:
        raise ValueError('no pixels to compute the normalisation statistics')
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-6
    return mean, std


def rgb_quicklook(x, scale=REF_SCALE, gain=3.5):
    """(12, H, W) reflectance DN -> true-colour RGB (H, W, 3) in 0..1."""
    idx = [BANDS_12.index(b) for b in RGB_BANDS]
    return np.clip(np.asarray(x)[idx].transpose(1, 2, 0) / scale * gain, 0, 1)


def swir_falsecolour(x, scale=REF_SCALE, gain=2.5):
    """(12, H, W) -> false-colour (B12, B08, B04): burn scars look dark red/maroon."""
    idx = [BANDS_12.index(b) for b in SWIR_FALSE_BANDS]
    return np.clip(np.asarray(x)[idx].transpose(1, 2, 0) / scale * gain, 0, 1)


def mask_overlay(rgb, mask, alpha=0.45):
    """Red tint where mask == 1, grey tint where mask == 255."""
    out = np.array(rgb, copy=True)
    m = np.asarray(mask)
    out[m == 1] = out[m == 1] * (1 - alpha) + np.array([1.0, 0.0, 0.0]) * alpha
    out[m == 255] = out[m == 255] * (1 - alpha) + np.array([0.5, 0.5, 0.5]) * alpha
    return np.clip(out, 0, 1)


def burned_area_ha(binary, res_m=10.0):
    """Hectares at a known pixel size in metres (255 never counts)."""
    return float((np.asarray(binary) == 1).sum()) * float(res_m) ** 2 / 1e4


def write_csv(path, rows, fieldnames=None):
    """Write a CSV with a stable header; an empty row list still writes the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or (list(rows[0].keys()) if rows else ['event'])
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def git_commit(repo='.'):
    try:
        return subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True).stdout.strip() or 'none'
    except Exception:
        return 'none'


def is_synthetic(meta):
    return bool(meta.get('synthetic')) or str(meta.get('product', '')).lower() == 'synthetic'


def event_summary(event, meta, n_tiles):
    return {'event': event, 'n_tiles': n_tiles, 'region': meta.get('region', ''),
            'fire_date': meta.get('fire_date', ''), 'crs': meta.get('georef', {}).get('crs', ''),
            'res_m': meta.get('georef', {}).get('res_m', 10),
            'dnbr_offset': meta.get('dnbr_offset', 0.0),
            'burned_fraction': meta.get('burned_fraction', ''),
            'synthetic': is_synthetic(meta)}
