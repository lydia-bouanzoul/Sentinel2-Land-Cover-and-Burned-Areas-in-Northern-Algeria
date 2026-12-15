"""A9 - The single prediction interface used by the demo app (and by anyone testing models).

Contract (agreed with Student 2, G3 in the plan):
    input  : one post-fire tile x_post (12, H, W) reflectance DN (uint16 or float32, x10000),
             optional pre-fire tile x_pre for the dNBR method;
             float32 in [0, ~2] reflectance also accepted (scale is detected from dtype/range)
    output : {method: {'prob': array or None, 'binary': uint8 array,
                       'metadata': {threshold, model, warnings: [...]}}}

The app NEVER reimplements preprocessing - it calls the same functions the offline pipelines use
(src.masks, src.baselines.pixel_rf.pixel_features), so a clean run reproduces the offline masks
bit for bit (verified by the self-test at the bottom and by `python -m src.demo_predict`).

U-Net slot (Student 2): if models/unet_best.pt exists AND torch is available, the checkpoint is
loaded through the documented contract (float32 [1,12,H,W] standardised with the train-event
stats in data/processed/event_norm_stats.json; raw logits -> sigmoid; frozen threshold from
results/task5_thresholds.json). Until then the method reports 'checkpoint not supplied yet'.
"""
import json
from pathlib import Path

import numpy as np

from .bands import BANDS_12, DNBR_BURNED, REFLECTANCE_SCALE
from .common import PKG_ROOT
from .masks import dnbr_offset_corrected, dnbr_from_tiles

MODELS_DIR = PKG_ROOT / 'models'
RESULTS_DIR = PKG_ROOT / 'results'
PROCESSED_DIR = PKG_ROOT / 'data' / 'processed'


def _as_float_reflectance(x):
    """Accept DN uint16 / float DN / reflectance float and return reflectance float32."""
    a = np.asarray(x, dtype=np.float32)
    if np.issubdtype(np.asarray(x).dtype, np.integer):
        return a / REFLECTANCE_SCALE
    if a.max() > 50:          # clearly still DN
        return a / REFLECTANCE_SCALE
    return a


def _rf_model():
    import joblib
    p = MODELS_DIR / 'pixel_rf.joblib'
    if not p.exists():
        return None
    return joblib.load(p)


def predict_dnbr(x_post, x_pre, thr=DNBR_BURNED, offset=None, valid=None):
    """Offset-corrected dNBR on ONE tile; returns (binary, corrected dNBR, metadata).

    offset=None  -> estimate the seasonal offset from THIS tile with the documented rule
                    (single-tile demo mode; reported in metadata warnings).
    offset=float -> apply the given offset (used by the app for Drive-event tiles so the demo
                    mask matches the offline baseline bit for bit).
    valid        -> optional valid-pixel mask; invalid pixels get 255 in the binary output,
                    exactly like the offline baseline (A5 step 4).
    """
    d = dnbr_from_tiles(x_pre[None], x_post[None])[0]   # raw arrays; scale detected inside
    if offset is None:
        v = np.ones(d.shape, bool) if valid is None else np.asarray(valid).astype(bool)
        d_corr, est = dnbr_offset_corrected(d, v, thr=thr)
        warn = (f'offset {est:.4f} estimated from this tile alone (single-tile demo mode)'
                if est else 'no unburned reference pixels in this tile - offset skipped (offset=0)')
    else:
        d_corr = d - np.float32(offset)
        warn = f'offset {offset:.4f} from the event metadata (matches the offline baseline)'
    binary = (d_corr >= thr).astype(np.uint8)
    if valid is not None:
        binary[np.asarray(valid).astype(bool) == 0] = 255
        warn += '; invalid pixels -> 255 (valid-pixel mask applied)'
    return binary, d_corr.astype(np.float32), {'threshold': thr, 'warnings': [warn]}


def predict_pixel_rf(x_post):
    """Pixel RF probability + binary at the model's frozen threshold; returns (binary, prob, meta)."""
    bundle = _rf_model()
    if bundle is None:
        return None, None, {'warnings': ['models/pixel_rf.joblib not found - run src.baselines.pixel_rf']}
    from .baselines.pixel_rf import pixel_features
    f = pixel_features(np.asarray(x_post)[None])[0]
    prob = bundle['model'].predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].reshape(f.shape[:2]).astype(np.float32)
    thr = _frozen_threshold('pixel_rf')
    return (prob >= thr).astype(np.uint8), prob, {'threshold': thr, 'model': 'pixel_rf.joblib', 'warnings': []}


def _frozen_threshold(method):
    """The validation-frozen threshold recorded by the shared evaluator."""
    p = RESULTS_DIR / 'task5_thresholds.json'
    if p.exists():
        rec = json.loads(p.read_text())
        for ev_rec in rec.get(method, {}).values():
            if isinstance(ev_rec, dict) and ev_rec.get('threshold') is not None:
                return float(ev_rec['threshold'])
    return 0.5


def predict_unet(x_post):
    """Student 2's U-Net through the documented contract; honest 'not available' until delivered."""
    ckpt = MODELS_DIR / 'unet_best.pt'
    stats_p = PROCESSED_DIR / 'event_norm_stats.json'
    if not ckpt.exists():
        return None, None, {'threshold': None, 'warnings': [
            'U-Net checkpoint not supplied yet (Student 2, items B4-B8). The app calls this exact',
            'function once models/unet_best.pt is present - no UI change needed.']}
    try:
        import torch
    except ImportError:
        return None, None, {'threshold': None, 'warnings': ['torch not installed in this environment']}
    from resnet_stub import load_unet          # provided by Student 2 with the checkpoint
    model = load_unet(ckpt)
    mean, std = json.loads(stats_p.read_text())['mean'], json.loads(stats_p.read_text())['std']
    x = (_as_float_reflectance(x_post) * REFLECTANCE_SCALE - np.array(mean)[:, None, None]) / np.array(std)[:, None, None]
    with torch.no_grad():
        logits = model(torch.from_numpy(x[None].astype(np.float32)))
        prob = torch.sigmoid(logits)[0, 0].numpy().astype(np.float32)
    thr = _frozen_threshold('unet')
    return (prob >= thr).astype(np.uint8), prob, {'threshold': thr, 'model': ckpt.name, 'warnings': []}


def predict_tile(x_post, x_pre=None, methods=('dnbr', 'pixel_rf', 'unet'),
                 dnbr_threshold=DNBR_BURNED, dnbr_offset=None, valid=None):
    """THE prediction contract. Returns {method: {'prob', 'binary', 'metadata'}} (see module doc).

    dnbr_offset: pass the event's stored offset (algeria_processed/<event>.json -> 'dnbr_offset')
    when predicting a Drive-event tile so the demo mask equals the offline baseline exactly.
    valid: optional valid-pixel mask; when given, invalid pixels are 255 in every binary output
    (same rule as the offline pipelines).
    """
    out = {}
    if 'dnbr' in methods:
        if x_pre is None:
            out['dnbr'] = {'prob': None, 'binary': None, 'metadata': {
                'threshold': None, 'warnings': ['dNBR needs the pre-fire tile; it was not provided']}}
        else:
            b, p, meta = predict_dnbr(x_post, x_pre, dnbr_threshold, offset=dnbr_offset, valid=valid)
            out['dnbr'] = {'prob': p, 'binary': b, 'metadata': meta}
    if 'pixel_rf' in methods:
        b, p, meta = predict_pixel_rf(x_post)
        if b is not None and valid is not None:
            b = b.copy()
            b[np.asarray(valid).astype(bool) == 0] = 255
        out['pixel_rf'] = {'prob': p, 'binary': b, 'metadata': meta}
    if 'unet' in methods:
        b, p, meta = predict_unet(x_post)
        out['unet'] = {'prob': p, 'binary': b, 'metadata': meta}
    return out


def burned_area_ha(binary_or_mask, res_m=10.0, n_valid_px=None):
    """Hectares at 10 m pixels; only meaningful when the raster CRS/pixel area is known (the app
    passes res_m from the event metadata and omits the number for uploads without georef)."""
    px = int(np.asarray(binary_or_mask).sum())
    return px * (res_m ** 2) / 1e4


def _dnbr_offset_for(event):
    """The offset the offline baseline actually used (A5 recomputed it from the delivered tiles),
    falling back to the event metadata value. Guarantees demo == offline for Drive-event tiles."""
    p = RESULTS_DIR / 'task5_dnbr_thresholds.json'
    if p.exists():
        rec = json.loads(p.read_text()).get('events', {}).get(event, {})
        if 'dnbr_offset_recomputed' in rec:
            return float(rec['dnbr_offset_recomputed'])
    from .common import load_config, load_event_meta
    return load_event_meta(load_config(), event)['dnbr_offset']


def self_test(event='event_D_jijel_2026', tile=0):
    """Clean run == direct inference: predict through this API and compare with the offline runs."""
    from .common import load_config, load_event_tiles
    from .preprocess import build_valid_masks
    cfg = load_config()
    z = load_event_tiles(cfg, event)
    x_post, x_pre = z['X'][tile], z['X_pre'][tile]
    offset = _dnbr_offset_for(event)
    valid = build_valid_masks(z)[tile]
    out = predict_tile(x_post, x_pre, methods=('dnbr', 'pixel_rf', 'unet'), dnbr_offset=offset, valid=valid)
    dnz = np.load(RESULTS_DIR / 'preds_dnbr' / f'{event}.npz')
    same_dnbr = int((out['dnbr']['binary'] == dnz['binary'][tile]).sum()) / dnz['binary'][tile].size
    rfz = np.load(RESULTS_DIR / 'preds_pixel_rf' / f'{event}.npz')
    thr = _frozen_threshold('pixel_rf')
    rf_offline = (rfz['prob'][tile].astype(np.float32) >= thr).astype(np.uint8)
    rf_offline[np.asarray(valid) == 0] = 255
    same_rf = int((out['pixel_rf']['binary'] == rf_offline).sum()) / rf_offline.size
    return {'event': event, 'tile': tile,
            'dnbr_agreement_with_offline': round(float(same_dnbr), 4),
            'pixel_rf_agreement_with_offline': round(float(same_rf), 4),
            'unet_status': out['unet']['metadata']['warnings'][0][:70],
            'thresholds': {'dnbr': DNBR_BURNED, 'pixel_rf': thr}}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--event', default='event_D_jijel_2026')
    ap.add_argument('--tile', type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(self_test(a.event, a.tile), indent=2))
