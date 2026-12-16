"""Baselines of Task 5 part 1 (A5 dNBR, A6 pixel Random Forest).

Both write prediction folders in the shared evaluator format, so they are scored with exactly the same
rules as the U-Net runs of student 2 (python -m src.evaluation.run_evaluation):
    <out>/preds_dnbr/<event>.npz      'mask' uint8 [n, H, W] + 'threshold' (0.27): hard predictions
    <out>/preds_pixel_rf/<event>.npz  'prob' float16 [n, H, W]: probability of 'burned' per pixel

dNBR (Key & Benson, 2006) uses BOTH dates (pre + post): NBR(pre) - NBR(post), offset-corrected, burned
when dNBR >= 0.27. The pixel Random Forest uses the post-fire bands only (the circularity rule: a model
given pre + post could relearn the dNBR formula that made the labels): per pixel the 12 bands + NBR +
NDVI + NDWI + NDBI (16 features), trained on the automatic dNBR masks of the training events.

Command line (event npz on the team Drive):
    python -m src.evaluation.baselines --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
        --out /content/drive/MyDrive/task5/preds_baselines
writes preds_dnbr/ and preds_pixel_rf/ under --out (the RF model goes to <out>/models/pixel_rf.joblib),
then score them together with the U-Net folders:
    python -m src.evaluation.run_evaluation --pred_root /content/drive/MyDrive/task5/preds_baselines ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..bands import BANDS_12
from ..masks import DNBR_BURNED, nbr

B03, B04, B08, B11, B12 = (BANDS_12.index(b) for b in ('B03', 'B04', 'B08', 'B11', 'B12'))
FEATURE_NAMES = BANDS_12 + ['NBR', 'NDVI', 'NDWI', 'NDBI']


def dnbr_tiles(X_pre, X):
    """dNBR per tile pixel, [n, H, W]: NBR(pre) - NBR(post). Both dates in DN (reflectance x 10000).

    The bands are cast to float32 BEFORE the ratio: integer subtraction would underflow when
    NIR < SWIR (a public `nbr` call on uint16 arrays would return values around +-26).
    """
    pre8, pre12 = X_pre[:, B08].astype(np.float32), X_pre[:, B12].astype(np.float32)
    post8, post12 = X[:, B08].astype(np.float32), X[:, B12].astype(np.float32)
    return nbr(pre8, pre12) - nbr(post8, post12)


def event_offset(d, thr=DNBR_BURNED, buffer_px=30, min_ref_px=200):
    """Median dNBR of pixels far from any candidate burn (small-event version of
    masks.dnbr_offset_corrected, which needs 1000 reference pixels). 0.0 when the event is almost
    fully burned and too few reference pixels remain."""
    from scipy import ndimage as ndi
    cand = d >= thr
    near = ndi.binary_dilation(cand, iterations=buffer_px) if cand.any() else cand
    ref = ~near & np.isfinite(d)
    if ref.sum() < min_ref_px:
        return 0.0
    return float(np.median(d[ref]))


def stored_offset(data_meta_dir, event):
    """The dNBR offset recorded when the event was built (data_meta/<event>.json), if present."""
    f = Path(data_meta_dir) / f'{event}.json'
    if f.exists():
        try:
            return float(json.loads(f.read_text()).get('dnbr_offset', 0.0))
        except (ValueError, OSError):
            return None
    return None


def dnbr_event_mask(event_dir, event, data_meta_dir=None, thr=DNBR_BURNED):
    """Hard dNBR prediction of one event: (mask uint8 [n, H, W], offset used).

    Invalid pixels (any band 0 on either date) carry 255, exactly like the offline baseline, so they
    are never silently recoded as unburned or burned.
    """
    z = np.load(Path(event_dir) / f'{event}.npz')
    if 'X_pre' not in z.files:
        raise ValueError(f'{event}.npz has no X_pre (pre-fire bands): the dNBR baseline needs both dates')
    d = dnbr_tiles(z['X_pre'], z['X'])
    offset = stored_offset(data_meta_dir, event)
    if offset is None:
        offset = event_offset(d, thr)
    mask = ((d - offset) >= thr).astype(np.uint8)
    valid = ~((z['X'] == 0).any(axis=1) | (z['X_pre'] == 0).any(axis=1))
    mask[~valid] = 255
    return mask, offset


def write_dnbr_preds(event_dir, events, out_root, data_meta_dir=None, thr=DNBR_BURNED):
    """Write preds_dnbr/<event>.npz for every event (hard mask + the threshold it was built at)."""
    root = Path(out_root) / 'preds_dnbr'
    root.mkdir(parents=True, exist_ok=True)
    for e in events:
        mask, offset = dnbr_event_mask(event_dir, e, data_meta_dir, thr)
        np.savez_compressed(root / f'{e}.npz', mask=mask, threshold=np.float32(thr))
        print(f'dnbr {e}: offset {offset:.4f}, burned px {(mask == 1).sum()}, ignored px {(mask == 255).sum()}')
    return root


def pixel_features(X):
    """Per-pixel features from the POST-fire bands: 12 bands + NBR + NDVI + NDWI + NDBI (16 columns).

    X: uint16 [n, 12, H, W] -> float32 [n*H*W, 16] in the tile-row order of the event npz.
    """
    x = X.astype(np.float32)
    b03, b04, b08, b11, b12 = x[:, B03], x[:, B04], x[:, B08], x[:, B11], x[:, B12]
    nbr_ = (b08 - b12) / (b08 + b12 + 1e-6)
    ndvi = (b08 - b04) / (b08 + b04 + 1e-6)
    ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
    ndbi = (b11 - b08) / (b11 + b08 + 1e-6)
    H, W = x.shape[2], x.shape[3]
    bands = x.transpose(0, 2, 3, 1).reshape(-1, 12)
    extra = np.stack([nbr_, ndvi, ndwi, ndbi], 1).transpose(0, 2, 3, 1).reshape(-1, 4)
    return np.concatenate([bands, extra], 1)


def train_pixel_rf(event_dir, events, out_model, n_estimators=200, max_pixels=300_000, seed=0,
                   mask_key='mask', n_jobs=-1, balanced=True):
    """Train the pixel baseline on the automatic dNBR masks of the training events.

    Pixels are sampled balanced (half burned, half unburned) when `balanced` is True, up to
    `max_pixels` in total, so the rare burned class is not swamped. Returns the fitted model; it is
    also saved to `out_model` (joblib, a dict with the model and its feature spec) so the demo can
    reuse it.
    """
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    F, y = [], []
    for e in events:
        z = np.load(Path(event_dir) / f'{e}.npz')
        m = z[mask_key] if mask_key in z.files else z['mask']
        keep = (m != 255).reshape(-1)
        F.append(pixel_features(z['X'])[keep])
        y.append(m.reshape(-1)[keep])
    F, y = np.concatenate(F), np.concatenate(y)
    if balanced and (y == 1).any() and (y == 0).any():
        rng = np.random.default_rng(seed)
        per_class = min(max_pixels // 2, int(min((y == 0).sum(), (y == 1).sum())))
        if per_class > 0:
            idx = np.concatenate([rng.choice(np.flatnonzero(y == c), per_class, replace=False)
                                  for c in (0, 1)])
            rng.shuffle(idx)
            F, y = F[idx], y[idx]
    elif len(F) > max_pixels:
        i = np.random.default_rng(seed).choice(len(F), max_pixels, replace=False)
        F, y = F[i], y[i]
    rf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=seed)
    rf.fit(F, y)
    bundle = {'model': rf, 'feature_names': FEATURE_NAMES, 'bands': BANDS_12,
              'normalisation': 'reflectance x10000 (features computed on raw DN)',
              'n_estimators': n_estimators, 'seed': seed, 'max_pixels': max_pixels,
              'balanced': bool(balanced and (y == 1).any() and (y == 0).any())}
    Path(out_model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_model)
    print(f'pixel RF: {len(F)} training pixels ({int((y == 1).sum())} burned), '
          f'{n_estimators} trees -> {out_model}')
    return bundle


def write_rf_preds(model, event_dir, events, out_root, tile_batch=64):
    """Write preds_pixel_rf/<event>.npz for every event: 'prob' = P(burned) per pixel, float16.

    `model` may be the bundle written by train_pixel_rf (dict) or a bare sklearn forest.
    """
    root = Path(out_root) / 'preds_pixel_rf'
    root.mkdir(parents=True, exist_ok=True)
    forest = model['model'] if isinstance(model, dict) else model
    for e in events:
        X = np.load(Path(event_dir) / f'{e}.npz')['X']
        P = np.empty(X.shape[:1] + X.shape[2:], np.float16)
        for i in range(0, len(X), tile_batch):
            xb = X[i:i + tile_batch]
            F = pixel_features(xb)
            P[i:i + len(xb)] = forest.predict_proba(F)[:, 1].reshape(len(xb), xb.shape[2], xb.shape[3]).astype(np.float16)
        np.savez_compressed(root / f'{e}.npz', prob=P)
        print(f'pixel_rf {e}: mean probability {float(P.mean()):.3f}')
    return root


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', required=True, help='folder with the <event>.npz fire tiles (team Drive)')
    ap.add_argument('--splits', default='splits/events_split.json', help='frozen split (train/val/test events)')
    ap.add_argument('--out', required=True, help='prediction root: gets preds_dnbr/ and preds_pixel_rf/')
    ap.add_argument('--data_meta', default='data_meta', help='folder with <event>.json (stored dNBR offsets)')
    ap.add_argument('--model_out', default=None, help='RF model path (default: <out>/models/pixel_rf.joblib)')
    ap.add_argument('--n_estimators', type=int, default=200)
    ap.add_argument('--max_pixels', type=int, default=300_000, help='training pixels kept for the RF')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--skip_dnbr', action='store_true')
    ap.add_argument('--skip_rf', action='store_true')
    a = ap.parse_args(argv)

    splits = json.loads(Path(a.splits).read_text())
    events = [e for s in ('train', 'val', 'test') for e in splits.get(s, [])]
    if not events:
        raise SystemExit(f'no events in the split file {a.splits}')
    if not a.skip_dnbr:
        write_dnbr_preds(a.event_dir, events, a.out, a.data_meta)
    if not a.skip_rf:
        model_out = a.model_out or str(Path(a.out) / 'models' / 'pixel_rf.joblib')
        bundle = train_pixel_rf(a.event_dir, splits.get('train', []), model_out,
                               a.n_estimators, a.max_pixels, a.seed)
        write_rf_preds(bundle, a.event_dir, events, a.out)
    print('score these folders with: python -m src.evaluation.run_evaluation '
          f'--pred_root {a.out} --event_dir {a.event_dir} --splits {a.splits}')


if __name__ == '__main__':
    main()
