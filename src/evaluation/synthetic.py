"""Synthetic fire events in the exact format of the real ones (Task 5 part 1).

The real event npz files live on the team Google Drive (several GB, not in git), so a fresh clone
cannot run the pipeline. This module builds four small SYNTHETIC events with the same keys and
conventions as the Drive files (X, X_pre, mask, mask_manual, origins, dnbr, the <event>_full.npz
full-scene archive and the <event>.json metadata), enough to exercise the whole stack on any PC:
A1 inventory, A2 preprocessing, A3 mask audit, A4 manifest, A5 dNBR, A6 pixel RF, A7 evaluator,
A8 comparison, A9 demo application, and training (src.segmentation.train).

    from src.evaluation.synthetic import write_synthetic_project
    info = write_synthetic_project('synthetic_data')     # events/, data_meta/, splits/

Built like a real event: a raster of the event box with vegetation-like reflectance, burned blobs
(NIR collapses, SWIR2 rises), summer drying between the two dates (a small positive dNBR
everywhere -> the offset to subtract), nodata pixels (DN 0 on one date only) and small cloud
rectangles. The automatic mask is produced by the REAL pipeline on the 2D raster:
masks.burned_mask(dNBR - offset, valid, 0.27), then masks.tile cuts everything into 64 px tiles.
Every number produced from these events is SYNTHETIC and must be labelled as such.
"""
import json
from pathlib import Path

import numpy as np

from ..bands import BANDS_12
from ..masks import DNBR_BURNED, burned_mask, dnbr, mask_agreement, tile
from .baselines import event_offset

# base reflectance (DN = reflectance x 10000) per band, in BANDS_12 order (B01..B09, B11, B12, B8A)
BASE = np.array([700., 800., 900., 1000., 1100., 1250., 1500., 2600., 900., 1400., 1200., 2400.],
                np.float32)
I02, I03, I04, I08, I12, I8A = (BANDS_12.index(b) for b in ('B02', 'B03', 'B04', 'B08', 'B12', 'B8A'))

SYNTHETIC_SPLIT = {
    'train': ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023'],
    'val': ['event_C_Eltarf_2022'],
    'test': ['event_D_jijel_2026'],
}
META = {
    'event_A_Tizi_Ouzou_2021': dict(region='Tizi Ouzou', fire_date='2021-08-09',
                                   pre=['2021-07-15', '2021-08-05'], post=['2021-08-20', '2021-09-15'],
                                   bbox=[4.1427, 36.4851, 4.2993, 36.6109], crs='EPSG:32631',
                                   source='SYNTHETIC event built by src.evaluation.synthetic'),
    'event_B_Bejaia_2023': dict(region='Bejaia', fire_date='2023-07-24',
                               pre=['2023-07-01', '2023-07-20'], post=['2023-08-01', '2023-08-25'],
                               bbox=[4.7112, 36.7488, 4.8682, 36.8746], crs='EPSG:32631',
                               source='SYNTHETIC event built by src.evaluation.synthetic'),
    'event_C_Eltarf_2022': dict(region='El Tarf', fire_date='2022-08-15',
                                pre=['2022-07-20', '2022-08-10'], post=['2022-08-22', '2022-09-15'],
                                bbox=[8.2358, 36.6862, 8.3928, 36.812], crs='EPSG:32632',
                                source='SYNTHETIC event built by src.evaluation.synthetic'),
    'event_D_jijel_2026': dict(region='Jijel', fire_date='2026-08-26',
                               pre=['2026-08-01', '2026-08-22'], post=['2026-09-05', '2026-09-30'],
                               bbox=[5.5637, 36.5421, 5.7203, 36.6679], crs='EPSG:32631',
                               source='SYNTHETIC event built by src.evaluation.synthetic'),
}


def build_synthetic_event(event_dir, data_meta_dir, event, n_tiles=12, seed=0, patch=64,
                          manual=False, nodata_frac=0.01, write_full=True):
    """Write <event_dir>/<event>.npz (+ its <event>_full.npz and data_meta json).

    `n_tiles` is rounded up to a full grid: the raster is cut in patch x patch tiles by masks.tile.
    Returns a small dict of what was built. Every value is synthetic.
    """
    rng = np.random.default_rng(seed)
    cols = int(np.ceil(np.sqrt(n_tiles)))
    rows = int(np.ceil(n_tiles / cols))
    H, W = rows * patch, cols * patch
    X_pre = BASE[:, None, None] + rng.normal(0, 60, (12, H, W)).astype(np.float32)
    X = BASE[:, None, None] + rng.normal(0, 60, (12, H, W)).astype(np.float32)
    # summer drying between the two dates: NBR(post) slightly lower everywhere -> small positive
    # dNBR on unburned pixels (the offset that burned_mask has to subtract)
    X[I12] += 160
    X[I08] -= 70

    burned = np.zeros((H, W), bool)
    for _ in range(max(1, n_tiles // 3)):
        r0 = int(rng.integers(patch // 2, H - patch // 2))
        c0 = int(rng.integers(patch // 2, W - patch // 2))
        rad = int(rng.integers(12, 24))
        rr, cc = np.mgrid[:H, :W]
        burned |= (rr - r0) ** 2 + (cc - c0) ** 2 <= rad ** 2
    for i, val in ((I08, 550), (I8A, 520), (I12, 1900)):       # burn signature: NIR collapses, SWIR2 rises
        X[i][burned] = val
    for i in (I02, I03, I04):                                   # charcoal: darker in the visible
        X[i][burned] *= 0.6

    # nodata pixels (DN 0) on a few pixels of each date -> excluded by the evaluator's valid mask
    post0 = rng.random((H, W)) < nodata_frac
    pre0 = rng.random((H, W)) < nodata_frac
    X[:, post0] = 0
    X_pre[:, pre0] = 0
    # small cloud rectangles -> ignored (255) in the reference mask
    cloud = np.zeros((H, W), bool)
    for _ in range(2):
        r0, c0 = int(rng.integers(0, H - 12)), int(rng.integers(0, W - 12))
        cloud[r0:r0 + 10, c0:c0 + 10] = True
    valid = ~(post0 | pre0 | cloud)

    d = dnbr(X_pre[I08].astype(np.float32), X_pre[I12].astype(np.float32),
             X[I08].astype(np.float32), X[I12].astype(np.float32))
    # 100 m reference buffer: a synthetic raster is ~2 km wide, the 300 m of masks.py would swallow it
    offset = event_offset(d, DNBR_BURNED, buffer_px=10)
    mask = burned_mask(d - offset, valid, thr=DNBR_BURNED)      # the real mask pipeline, on the raster
    mask_manual = mask.copy()
    if manual and (mask == 1).any():                            # hand correction: erase a low-severity patch
        idx = np.argwhere(mask == 1)
        r, c = idx[len(idx) // 2]
        sub = mask_manual[max(0, r - 4):r + 4, max(0, c - 4):c + 4]
        sub[sub == 1] = 0

    X_u16 = np.clip(np.rint(X), 0, 65535).astype(np.uint16)
    X_pre_u16 = np.clip(np.rint(X_pre), 0, 65535).astype(np.uint16)
    X_tiles, origins = tile(X_u16, patch)
    X_pre_tiles, _ = tile(X_pre_u16, patch)
    mask_tiles, _ = tile(mask, patch)
    n_tiles = len(mask_tiles)
    Path(event_dir).mkdir(parents=True, exist_ok=True)
    Path(data_meta_dir).mkdir(parents=True, exist_ok=True)
    out = {'X': X_tiles, 'X_pre': X_pre_tiles, 'mask': mask_tiles, 'origins': origins,
           'dnbr': np.stack([d[r:r + patch, c:c + patch] for r, c in origins]).astype(np.float16)}
    if manual:
        mask_manual_tiles, _ = tile(mask_manual, patch)
        out['mask_manual'] = mask_manual_tiles
    np.savez_compressed(Path(event_dir) / f'{event}.npz', **out)
    if write_full:
        post_full = np.zeros((12, H, W), np.uint16)
        for i, (r, c) in enumerate(origins):
            post_full[:, r:r + patch, c:c + patch] = X_tiles[i]
        mask_full = np.zeros((H, W), np.uint8)
        for i, (r, c) in enumerate(origins):
            mask_full[r:r + patch, c:c + patch] = mask_tiles[i]
        np.savez_compressed(Path(event_dir) / f'{event}_full.npz',
                            dnbr=d.astype(np.float32), mask=mask_full, post=post_full)
    meta = {'event': event, 'version': 2, 'region': META[event]['region'],
            'bbox': META[event]['bbox'], 'pre': META[event]['pre'], 'post': META[event]['post'],
            'fire_date': META[event]['fire_date'], 'source': META[event]['source'],
            'verified': False, 'product': 'synthetic', 'bands': BANDS_12,
            'dnbr_threshold': DNBR_BURNED, 'dnbr_offset': float(offset),
            'georef': {'crs': META[event]['crs'], 'transform': [10.0, 0.0, 0.0, 0.0, -10.0, 0.0],
                       'res_m': 10},
            'patch': patch, 'n_tiles': n_tiles,
            'burned_fraction': float((mask == 1).sum() / max(1, (mask != 255).sum())),
            'burned_area_ha_box': float((mask == 1).sum() * 0.01),
            'manual_correction': {'drop_ids': [], 'erase_boxes': [], 'add_boxes': []},
            'auto_vs_manual': {k: (None if isinstance(v, float) and np.isnan(v) else v)
                               for k, v in mask_agreement(mask, mask_manual).items()},
            'synthetic': True}
    (Path(data_meta_dir) / f'{event}.json').write_text(json.dumps(meta, indent=2))
    (Path(event_dir) / f'{event}.json').write_text(json.dumps(meta, indent=2))
    return {'event': event, 'npz': str(Path(event_dir) / f'{event}.npz'), 'offset': float(offset),
            'n_tiles': n_tiles, 'burned_tiles': int((mask_tiles == 1).any(axis=(1, 2)).sum()),
            'has_manual': manual, 'synthetic': True}


def write_synthetic_project(root, tiles=12, seed=0):
    """Four synthetic events (train A+B, val C, test D, same names as the real ones) + the frozen
    split json. Returns the paths: {'root', 'event_dir', 'splits', 'data_meta', 'events'}."""
    root = Path(root)
    ev_dir, dm_dir = root / 'events', root / 'data_meta'
    info, k = {}, 0
    for split, names in SYNTHETIC_SPLIT.items():
        for name in names:
            info[name] = build_synthetic_event(ev_dir, dm_dir, name, n_tiles=tiles, seed=seed + k,
                                               manual=(split != 'train'))
            k += 1
    sp = root / 'splits'
    sp.mkdir(parents=True, exist_ok=True)
    (sp / 'events_split.json').write_text(json.dumps(SYNTHETIC_SPLIT, indent=2))
    return {'root': str(root), 'event_dir': str(ev_dir), 'data_meta': str(dm_dir),
            'splits': str(sp / 'events_split.json'), 'events': SYNTHETIC_SPLIT, 'built': info}


def write_mini_config(path, epochs=2, patience=2, batch_size=8, seed=0):
    """Small training config for the synthetic events (same keys as configs/task5_unet.json)."""
    cfg = {'task': 'T5 mini config: quick training on the synthetic events (tests, demo)',
           'bands': BANDS_12, 'tile': 64, 'train_mask': 'mask', 'eval_mask': 'mask_manual',
           'seed': seed, 'train_fraction': 1.0, 'epochs': epochs, 'patience': patience,
           'batch_size': batch_size, 'lr': 0.001, 'weight_decay': 0.0001,
           'pos_weight': None, 'dice_weight': 1.0, 'threshold': 0.5, 'amp': False,
           'models': {'unet_scratch': {'init': 'random', 'encoder_lr_mult': 1.0},
                      'unet_imagenet': {'init': 'torchvision resnet18', 'encoder_lr_mult': 0.1},
                      'unet_simclr': {'init': 'Task 3 SimCLR', 'encoder_lr_mult': 0.1,
                                      'checkpoint': 'simclr_B_encoder_12bands.pt'}}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2))
    return str(path)
