"""A6 - Pixel-level Random Forest baseline (Student 1).

Per-pixel classification of burned / unburned on the POST-FIRE tiles only (the proposal's
circularity rule: a model given pre+post could relearn the dNBR formula that made the labels).

Features (16, post-fire only, per pixel):
    12 reflectance bands + NDVI + NDWI + NBR + NDBI computed from the post-fire bands.
    Feature list and formulas are frozen in results/task5_pixel_rf_params.json.

Protocol (same rules as every other method):
    * training pixels sampled ONLY from the train events (A Tizi Ouzou 2021, B Bejaia 2023),
      balanced 100k per class, seed 0, ignoring 255/invalid pixels;
    * hyperparameters {max_features, min_samples_leaf} selected on the VALIDATION event
      (C El Tarf 2022) by IoU - never on the test event;
    * final forest: n_estimators=300, seed 0, refit on the train sample with the chosen params;
    * probability maps predicted in batches for all events; the binary mask is produced by the
      shared evaluator, which freezes the probability threshold on the validation event.

Outputs:
    results/preds_pixel_rf/<event>.npz   prob (n, 64, 64) float16
    models/pixel_rf.joblib               fitted forest + feature spec inside
    results/task5_pixel_rf_params.json   grid scores, chosen params, seeds, timings, feature list

Run:  python -m src.baselines.pixel_rf
"""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ..common import seed_everything,  load_config, load_event_tiles, pkg_path
from ..evaluation.metrics import confusion_counts, metrics_from_counts
from ..preprocess import build_valid_masks

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']
BANDS_12 = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B11', 'B12', 'B8A']
I_NIR, I_RED, I_GREEN, I_SWIR1, I_SWIR2 = 7, 3, 2, 9, 10   # indices into BANDS_12

FEATURE_NAMES = ([f'post_{b}' for b in BANDS_12]
                 + ['post_NDVI', 'post_NDWI', 'post_NBR', 'post_NDBI'])
INDICES = {   # name: (a, b) -> (a - b) / (a + b), on reflectance
    'NDVI': (I_NIR, I_RED), 'NDWI': (I_GREEN, I_NIR), 'NBR': (I_NIR, I_SWIR2), 'NDBI': (I_SWIR1, I_NIR)}


def pixel_features(x):
    """(n, 12, H, W) reflectance (DN x10000 or float reflectance) -> (n, H, W, 16) float32 features."""
    a = np.asarray(x)
    scale = 10000.0 if (np.issubdtype(a.dtype, np.integer) or a.max() > 50) else 1.0
    x = a.astype(np.float32) / scale
    feats = [x[:, k] for k in range(12)]
    for a, b in INDICES.values():
        na, nb = x[:, a], x[:, b]
        feats.append((na - nb) / (na + nb + 1e-6))
    return np.stack(feats, axis=-1)


def sample_training_pixels(cfg, n_per_class, seed=0):
    """Balanced pixel sample (n_per_class per class, pooled over the train events);
    255/invalid pixels skipped."""
    rng = np.random.default_rng(seed)
    feats, labels = [], []
    for ev in cfg['events']['train']:
        z = load_event_tiles(cfg, ev)
        feats.append(pixel_features(z['X']).reshape(-1, len(FEATURE_NAMES)))
        valid = build_valid_masks(z).astype(bool)
        known = z['mask'] != 255
        lab = z['mask'].reshape(-1).copy()
        lab[~(valid.reshape(-1) & known.reshape(-1))] = 255
        labels.append(lab)
    F = np.concatenate(feats)
    m = np.concatenate(labels)
    idx = []
    for c in (0, 1):
        pool = np.flatnonzero(m == c)
        sel = rng.choice(pool, min(n_per_class, len(pool)), replace=False)
        idx.append(sel)
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    return F[idx], m[idx].astype(np.uint8)


def predict_proba_batches(model, feats, batch=150):
    n, H, W, k = feats.shape
    out = np.empty((n, H, W), np.float32)
    for s in range(0, n, batch):
        out[s:s + batch] = model.predict_proba(feats[s:s + batch].reshape(-1, k))[:, 1].reshape(-1, H, W)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = args.drive
    seed_everything(cfg['evaluation']['seed'])
    res = pkg_path(cfg, 'results')
    pdir = res / 'preds_pixel_rf'; pdir.mkdir(exist_ok=True)

    log = {'feature_names': FEATURE_NAMES, 'indices': {k: f'({a}-{b})/( {a}+{b})' for k, (a, b) in INDICES.items()},
           'n_bands': 12, 'input': 'post-fire tiles only (circularity rule)', 'seed': cfg['pixel_rf']['seed'],
           'n_per_class': cfg['pixel_rf']['n_per_class'], 'grid': {}, 'notes': []}

    t0 = time.time()
    Ftr, ytr = sample_training_pixels(cfg, cfg['pixel_rf']['n_per_class'], cfg['pixel_rf']['seed'])
    log['train_sample'] = {'n': int(len(ytr)), 'burned': int(ytr.sum()),
                           'events': cfg['events']['train'], 'seconds': round(time.time() - t0, 1)}
    print('train sample:', log['train_sample'])

    # ---- hyperparameter selection on the VALIDATION event ------------------------------------
    zv = load_event_tiles(cfg, cfg['events']['val'][0])
    Fv = pixel_features(zv['X'])
    gt_v, valid_v = zv['mask'], build_valid_masks(zv)
    best, best_iou, grid_rows = None, -1.0, []
    for mf in ('sqrt', 0.3):
        for msl in (1, 5):
            t = time.time()
            m = RandomForestClassifier(n_estimators=100, max_features=mf, min_samples_leaf=msl,
                                       n_jobs=-1, random_state=cfg['pixel_rf']['seed']).fit(Ftr, ytr)
            prob = predict_proba_batches(m, Fv)
            iou = metrics_from_counts(confusion_counts((prob >= 0.5).astype(np.uint8), gt_v, valid_v))['iou']
            grid_rows.append({'max_features': str(mf), 'min_samples_leaf': msl, 'val_iou@0.5': round(float(iou), 4),
                              'fit_seconds': round(time.time() - t, 1)})
            if iou > best_iou:
                best, best_iou = {'max_features': mf, 'min_samples_leaf': msl}, float(iou)
    log['grid'] = grid_rows
    log['chosen'] = {**best, 'val_iou@0.5': round(best_iou, 4)}
    log['logged_parameters'] = {          # A6 step 3: the plan's required parameter log fields
        'n_estimators': cfg['pixel_rf']['n_trees_final'], 'max_depth': None,
        'max_features': best['max_features'], 'min_samples_leaf': best['min_samples_leaf'],
        'class_weight': None, 'criterion': 'gini',
        'imbalance_handling': 'balanced pixel sampling (100k per class), no class weights',
        'random_state': cfg['pixel_rf']['seed']}
    print('grid:', json.dumps(grid_rows))

    # ---- final model on the train sample with the chosen params ------------------------------
    t = time.time()
    model = RandomForestClassifier(n_estimators=cfg['pixel_rf']['n_trees_final'],
                                   max_features=best['max_features'],
                                   min_samples_leaf=best['min_samples_leaf'],
                                   n_jobs=-1, random_state=cfg['pixel_rf']['seed']).fit(Ftr, ytr)
    log['fit_final_seconds'] = round(time.time() - t, 1)
    log['n_trees_final'] = cfg['pixel_rf']['n_trees_final']
    joblib.dump({'model': model, 'feature_names': FEATURE_NAMES, 'bands': BANDS_12,
                 'normalisation': 'reflectance x10000 -> /10000 inside pixel_features',
                 'chosen_params': best, 'seed': cfg['pixel_rf']['seed']},
                pkg_path(cfg, 'models') / 'pixel_rf.joblib')

    # ---- predict all events ------------------------------------------------------------------
    for ev in EVENTS:
        z = load_event_tiles(cfg, ev)
        prob = predict_proba_batches(model, pixel_features(z['X']))
        np.savez_compressed(pdir / f'{ev}.npz', prob=prob.astype(np.float16))
        print(f'{ev}: predicted ({prob.shape})')

    (res / 'task5_pixel_rf_params.json').write_text(json.dumps(log, indent=2))
    print('pixel RF baseline complete')


if __name__ == '__main__':
    main()
