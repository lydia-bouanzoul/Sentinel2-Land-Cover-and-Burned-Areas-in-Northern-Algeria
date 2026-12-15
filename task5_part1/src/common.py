"""Shared helpers: config loading, Drive path resolution, event loading, quick-look rendering.

Every script in this package gets the Drive folder through resolve_drive():
    1. explicit --drive argument, else
    2. T5_DRIVE environment variable, else
    3. ../pattern_recognition next to this package.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

from .bands import BANDS_12, I_BLUE, I_GREEN, I_RED, I_NIR, I_SWIR2, RGB_BANDS, SWIR_FALSE_BANDS, B12

REF_SCALE = 10000.0

PKG_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed=0):
    """Team-convention determinism helper (Proposal B step 1): seed python's random and numpy.
    Torch is seeded too when it is installed (Student 2's U-Net runs use the same helper)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def load_config(path=None):
    """Parse configs/task5.yaml and resolve the AUTO drive path."""
    path = Path(path) if path else PKG_ROOT / 'configs' / 'task5.yaml'
    cfg = yaml.safe_load(path.read_text())
    drive = cfg['paths']['drive']
    if drive == 'AUTO':
        drive = os.environ.get('T5_DRIVE') or (PKG_ROOT.parent / 'pattern_recognition')
    cfg['_drive'] = Path(drive).expanduser().resolve()
    cfg['_config_path'] = str(path)
    return cfg


def pkg_path(cfg, key):
    """Package-relative output directory from paths.<key>, created on demand."""
    p = PKG_ROOT / cfg['paths'][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def event_dir(cfg):
    return cfg['_drive'] / 'algeria_processed'


def repo_files_dir(cfg):
    return cfg['_drive'] / 'repo_files'


def load_event_meta(cfg, event):
    return json.loads((event_dir(cfg) / f'{event}.json').read_text())


def load_event_tiles(cfg, event, keys=('X', 'X_pre', 'mask', 'origins', 'dnbr')):
    """Load the tiled arrays of one event from the shared Drive (reflectance x 10000, uint16)."""
    z = np.load(event_dir(cfg) / f'{event}.npz')
    return {k: z[k] for k in keys if k in z.files}


def load_event_full(cfg, event):
    """Load the full-scene arrays (dnbr, mask, post) of one event."""
    return dict(np.load(event_dir(cfg) / f'{event}_full.npz'))


def rgb_quicklook(x, scale=REF_SCALE, gain=3.5):
    """(12, H, W) reflectance DN -> true-colour RGB (H, W, 3) in 0..1."""
    idx = [B12[b] for b in RGB_BANDS]
    rgb = np.clip(x[idx].transpose(1, 2, 0) / scale * gain, 0, 1)
    return rgb


def swir_falsecolour(x, scale=REF_SCALE, gain=2.5):
    """(12, H, W) -> false-colour (B12, B08, B04): burn scars look dark red/maroon."""
    idx = [B12[b] for b in SWIR_FALSE_BANDS]
    return np.clip(x[idx].transpose(1, 2, 0) / scale * gain, 0, 1)


def mask_overlay(rgb, mask, alpha=0.45):
    """Red tint where mask == 1, grey tint where mask == 255."""
    out = rgb.copy()
    out[mask == 1] = out[mask == 1] * (1 - alpha) + np.array([1.0, 0.0, 0.0]) * alpha
    out[mask == 255] = out[mask == 255] * (1 - alpha) + np.array([0.5, 0.5, 0.5]) * alpha
    return np.clip(out, 0, 1)

__all__ = ['load_config', 'pkg_path', 'event_dir', 'repo_files_dir', 'load_event_meta',
           'load_event_tiles', 'load_event_full', 'rgb_quicklook', 'swir_falsecolour',
           'mask_overlay', 'seed_everything', 'REF_SCALE', 'BANDS_12', 'I_BLUE', 'I_GREEN',
           'I_RED', 'I_NIR', 'I_SWIR2']
