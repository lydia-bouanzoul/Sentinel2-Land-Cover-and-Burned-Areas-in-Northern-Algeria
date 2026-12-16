"""Task 5 part 1 demo application (student 1): burned-area prediction on one fire event.

The entry point promised to the application is `predict_tile(x, methods=('unet',))`: post-fire tiles in,
the prediction of every requested method out. 'unet' goes through
`src.segmentation.predict.Segmenter`, the inference API written by student 2, so the demo and the
scored runs share exactly the same network path. `load_unet` (`src/resnet_stub.py`) stays for code
written against the hand-off zip.

Methods
    'unet'      U-Net through the Segmenter inference API. Needs a Task 5 checkpoint (best.pt of a
                run, models/unet_best.pt of the hand-off, or the bundled demo checkpoint).
    'dnbr'      offset-corrected dNBR >= 0.27 (Key & Benson, 2006). Needs the pre-fire tiles (x_pre=)
                and the event's dNBR offset (data_meta/<event>.json) for correct absolute values.
    'rf' / 'pixel_rf'   pixel Random Forest baseline, model written by python -m src.evaluation.baselines.

    out = predict_tile(z['X'][:4], methods=('unet',), checkpoint='models/unet_best.pt', threshold=0.55)
    out['unet']['proba'].shape, out['unet']['mask'].shape, out['unet']['threshold']

Returns {method: dict}: 'unet' and 'rf' give 'proba' in [0, 1], 'dnbr' gives the corrected dNBR
('score'); every method gives 'mask' (uint8, 1 = burned, 255 = invalid) and 'threshold'. One tile
[12, H, W] gives [H, W] maps, a batch [N, 12, H, W] gives [N, H, W]. Errors (missing checkpoint, missing
pre-fire tiles, unknown method) raise ValueError with the fix in the message.

Command line:
    python -m src.demo_predict --event_dir <event-folder> --event event_D_jijel_2026
    python -m src.demo_predict --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
        --event event_D_jijel_2026 --checkpoint models/unet_best.pt --methods unet dnbr --out figures/demo.png
    python -m src.demo_predict --selftest            # parity check against the offline prediction rasters

The U-Net slot reports its absence honestly instead of pretending; when a checkpoint is present it
activates automatically. This CLI expects full event archives or an explicitly generated synthetic
fixture. The desktop app has its own fallback to the real sample tiles in `task5_part1/app_samples/`.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .bands import BANDS_12
from .evaluation.baselines import dnbr_tiles, event_offset, pixel_features, stored_offset
from .evaluation.evaluator import Event
from .masks import DNBR_BURNED

METHODS = ('unet', 'dnbr', 'rf', 'pixel_rf')
# Layout-agnostic root: bundle layout = <root>/src + <root>/task5_part1; overlaid in the team
# repository the same package becomes task5_part1/src with data/ next to it.
_PARENT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = (_PARENT / 'task5_part1') if (_PARENT / 'task5_part1').is_dir() else _PARENT
# The bundled demo models (app_samples/demo_unet.pt, demo_pixel_rf.joblib) come last: a full local
# install keeps its fp32 checkpoint / 200-tree RF, a fresh clone falls back to the compact ones.
DEFAULT_CKPTS = (os.environ.get('AICHA_DEMO_CKPT'), 'models/unet_best.pt',
                 'task5_part1/models/unet_best.pt', 'demo_checkpoint.pt',
                 'task5_part1/runs/unet_scratch_seed0_frac1.0/best.pt',
                 'synthetic_data/runs/unet_scratch_seed0_frac1.0/best.pt',
                 str(DEFAULT_ROOT / 'app_samples' / 'demo_unet.pt'),
                 '/content/drive/MyDrive/task5/for_student1/models/unet_best.pt')
DEFAULT_RF = (os.environ.get('AICHA_DEMO_RF'), 'task5_part1/models/pixel_rf.joblib',
              'models/pixel_rf.joblib', 'task5_part1/results/preds/models/pixel_rf.joblib',
              'task5_part1/results/preds/rf_pixel.joblib', 'demo_rf.joblib',
              str(DEFAULT_ROOT / 'app_samples' / 'demo_pixel_rf.joblib'))


def _find(paths):
    for c in paths:
        if c and Path(c).exists():
            return c
    return None


def find_checkpoint(explicit=None):
    """The first existing Task 5 checkpoint among the documented locations."""
    return explicit if explicit and Path(explicit).exists() else _find(DEFAULT_CKPTS)


def find_rf_model(explicit=None):
    """The first existing pixel RF model among the documented locations."""
    return explicit if explicit and Path(explicit).exists() else _find(DEFAULT_RF)


def _as_uint16(x):
    """Accept integer DN (the documented contract) or float reflectance (compatibility with the old demo)."""
    a = np.asarray(x)
    if a.dtype.kind in 'ui':
        return a
    if a.dtype.kind != 'f':
        raise ValueError(f'tiles must be numeric, got {a.dtype}')
    if float(np.nanmax(a)) <= 50:                 # reflectance in [0, ~2]: back to DN
        return np.clip(np.rint(a * 10000.0), 0, 65535).astype(np.uint16)
    return np.clip(np.rint(a), 0, 65535).astype(np.uint16)


def _valid_mask(x, x_pre=None):
    """Valid pixels: every band > 0 on the post tile and (when given) the pre tile."""
    v = ~(x == 0).any(axis=1)
    if x_pre is not None:
        v &= ~(x_pre == 0).any(axis=1)
    return v


def _apply_valid(mask, valid):
    """Set invalid pixels to 255 (the team's ignore value) in a binary map."""
    out = np.asarray(mask, np.uint8).copy()
    if valid is not None:
        out[~valid] = 255
    return out


def _load_rf(path):
    import joblib
    bundle = joblib.load(path)
    return bundle['model'] if isinstance(bundle, dict) and 'model' in bundle else bundle


class BurnDemo:
    """Loads the models once, predicts tiles with any subset of the methods."""

    def __init__(self, checkpoint=None, rf_model=None, device='cpu'):
        self.segmenter = None
        if checkpoint:
            from .segmentation.predict import Segmenter
            self.segmenter = Segmenter(checkpoint, device)
        if rf_model is None or isinstance(rf_model, (str, os.PathLike)):
            self.rf = _load_rf(rf_model) if rf_model else None
        else:
            self.rf = rf_model                      # an already-loaded sklearn forest

    def predict_tile(self, x, methods=('unet',), x_pre=None, threshold=0.55, offset=None,
                     dnbr_threshold=DNBR_BURNED, valid=None, unet_threshold=None):
        """Predict one tile or a batch. See the module docstring for the contract."""
        xb = _as_uint16(x)
        single = xb.ndim == 3
        if single:
            xb = xb[None]
        if xb.ndim != 4 or xb.shape[1] != len(BANDS_12):
            raise ValueError(f'tiles must be [12, H, W] or [N, 12, H, W] with {len(BANDS_12)} bands, '
                             f'got shape {np.asarray(x).shape}')
        ps = None
        if x_pre is not None:
            ps = _as_uint16(x_pre)
            if ps.ndim == 3:
                ps = ps[None]
            if ps.shape != xb.shape:
                raise ValueError(f'x_pre shape {ps.shape} does not match x {xb.shape}')
        if valid is not None:
            valid = np.asarray(valid, bool)
            if valid.ndim == 2:
                valid = valid[None]
            if valid.shape != xb.shape[:1] + xb.shape[2:]:
                raise ValueError(f'valid shape {valid.shape} does not match the tiles')
        uthr = float(threshold) if unet_threshold is None else float(unet_threshold)
        out = {}
        for m in methods:
            name = 'rf' if m == 'pixel_rf' else m
            if name not in ('unet', 'dnbr', 'rf'):
                raise ValueError(f'unknown method {m!r}; choose from {METHODS}')
            if name == 'unet':
                if self.segmenter is None:
                    raise ValueError("method 'unet' needs a Task 5 checkpoint: pass checkpoint= "
                                     "(the best.pt of a run, models/unet_best.pt, or the bundled demo "
                                     "checkpoint; build one with python scripts/make_synthetic_event.py --all)")
                res = self.segmenter.predict(xb, threshold=uthr)
                proba = res['proba']
                out['unet'] = {'proba': proba[0] if single else proba,
                               'mask': _apply_valid(res['mask'], valid)[0] if single
                               else _apply_valid(res['mask'], valid),
                               'threshold': float(res['threshold']),
                               'metadata': {'model': res.get('model'), 'epoch': res.get('epoch'),
                                            'checkpoint': res.get('checkpoint'), 'warnings': []}}
            elif name == 'dnbr':
                if ps is None:
                    raise ValueError("method 'dnbr' needs the pre-fire tiles of the same grid: x_pre=")
                score = dnbr_tiles(ps, xb)
                off = offset
                if off is None:
                    off = float(np.median([event_offset(score[i], dnbr_threshold, buffer_px=5, min_ref_px=50)
                                           for i in range(len(score))])) if len(score) else 0.0
                score = score - np.float32(off)
                mask = (score >= dnbr_threshold).astype(np.uint8)
                mask = _apply_valid(mask, valid)
                out['dnbr'] = {'score': score[0] if single else score,
                               'mask': mask[0] if single else mask,
                               'threshold': float(dnbr_threshold),
                               'metadata': {'offset': float(off),
                                            'warnings': [] if offset is not None else
                                            ['offset estimated from this tile (single-tile demo mode)']}}
            else:
                if self.rf is None:
                    raise ValueError("method 'rf' needs the pixel RF model of src.evaluation.baselines: "
                                     'rf_model= or --rf_model (train it with python -m src.evaluation.baselines)')
                f = pixel_features(xb)
                proba = self.rf.predict_proba(f)[:, 1].reshape(len(xb), xb.shape[2], xb.shape[3]).astype(np.float32)
                mask = (proba >= threshold).astype(np.uint8)
                mask = _apply_valid(mask, valid)
                out['rf'] = {'proba': proba[0] if single else proba,
                             'mask': mask[0] if single else mask,
                             'threshold': float(threshold), 'metadata': {'warnings': []}}
        return out


def predict_tile(x, methods=('unet',), checkpoint=None, x_pre=None, threshold=0.55,
                 rf_model=None, offset=None, device='cpu', dnbr_threshold=DNBR_BURNED, valid=None,
                 unet_threshold=None):
    """One-shot call: builds a BurnDemo and predicts (see the class for the arguments)."""
    return BurnDemo(checkpoint, rf_model, device).predict_tile(
        x, methods, x_pre=x_pre, threshold=threshold, offset=offset,
        dnbr_threshold=dnbr_threshold, valid=valid, unet_threshold=unet_threshold)


# -------------------------------------------------------------------------------------------- command line
def _rgb(x, gain=3.5):
    """True-colour view of one tile [12, H, W]: B04, B03, B02."""
    i = [BANDS_12.index(b) for b in ('B04', 'B03', 'B02')]
    return np.clip(x[i].transpose(1, 2, 0) / 10000 * gain, 0, 1)


def _pyplot():
    import matplotlib
    if os.name != 'nt' and not os.environ.get('DISPLAY'):
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _pick_tiles(ref, k=3):
    """Informative tiles: the most burned, a median one and the least burned."""
    burned = (ref == 1).reshape(len(ref), -1).sum(1)
    if len(ref) >= 3:
        order = np.argsort(burned)[::-1]
        cand = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    else:
        cand = list(range(len(ref)))
    seen, tiles = set(), []
    for t in cand:
        if t not in seen:
            seen.add(t)
            tiles.append(t)
    return sorted(tiles)[:k] or [0]


def _tile_iou(valid, ref, pred, t):
    """IoU of one tile against the reference on its valid pixels; None when nothing to score."""
    v = valid[t]
    g, p = (ref[t] == 1) & v, pred[t].astype(bool) & v
    union = (p | g).sum()
    return float((p & g).sum() / union) if union else None


def demo_figure(ev, results, tiles, out_png, show=False):
    """One row per shown tile: post RGB, reference, then (score, mask overlay) for every method."""
    plt = _pyplot()
    methods = [m for m in ('unet', 'dnbr', 'rf') if m in results]
    ncol = 2 + 2 * len(methods)
    fig, ax = plt.subplots(len(tiles), ncol, figsize=(2.1 * ncol, 2.3 * len(tiles)),
                           squeeze=False, constrained_layout=True)
    for r, t in enumerate(tiles):
        rgb = _rgb(ev.X[t])
        ax[r][0].imshow(rgb)
        ax[r][0].set_title(f'tile {t}: post RGB', fontsize=8)
        ref = np.where(ev.ref[t] == 255, np.nan, ev.ref[t]).astype(float)
        ax[r][1].imshow(ref, cmap='gray_r', vmin=0, vmax=1)
        ax[r][1].set_title(f'reference ({ev.ref_key}, 255 ignored)', fontsize=8)
        for c, m in enumerate(methods):
            res = results[m]
            has_p = 'proba' in res
            score = res['proba'][t] if has_p else res['score'][t]
            a = ax[r][2 + 2 * c]
            if has_p:
                a.imshow(score, cmap='magma', vmin=0, vmax=1)
            else:
                a.imshow(score, cmap='RdBu_r', vmin=-0.4, vmax=0.9)
            a.set_title(f'{m}: ' + ('proba' if has_p else 'corrected dNBR'), fontsize=8)
            b = ax[r][3 + 2 * c]
            b.imshow(rgb)
            b.imshow(np.ma.masked_where(res['mask'][t] != 1, res['mask'][t]), cmap='autumn', alpha=0.45)
            iou = _tile_iou(ev.valid, ev.ref, res['mask'], t)
            b.set_title(f"{m} mask @{res['threshold']:.2f} "
                        f"(IoU {'n/a' if iou is None else f'{iou:.2f}'})", fontsize=8)
    for a in ax.ravel():
        a.axis('off')
    fig.suptitle(f"{ev.name} - {len(ev.X)} tiles, showing {tiles} - methods: {', '.join(methods)}",
                 fontsize=10)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    print(f'figure -> {out_png}')
    if show:
        plt.show()
    plt.close(fig)


def _offline_offset(event):
    """The offset the offline dNBR baseline actually used, from task5_dnbr_thresholds.json."""
    p = DEFAULT_ROOT / 'results' / 'task5_dnbr_thresholds.json'
    if p.exists():
        try:
            rec = json.loads(p.read_text()).get('events', {}).get(event, {})
            if 'dnbr_offset_recomputed' in rec:
                return float(rec['dnbr_offset_recomputed'])
        except (ValueError, OSError):
            pass
    return None


def self_test(event='event_D_jijel_2026', tile=0, event_dir=None, pred_root=None,
              checkpoint=None, rf_model=None):
    """Clean run == direct inference: predict through this API and compare with the offline rasters.

    Missing offline prediction folders are reported as 'not available' (the bundled project ships
    them; a fresh clone before `make_synthetic_event.py --all` does not), never as a crash.
    """
    event_dir = Path(event_dir or DEFAULT_ROOT / 'data' / 'processed' / 'events')
    pred_root = Path(pred_root or DEFAULT_ROOT / 'results' / 'preds')
    ev = Event(event_dir, event)
    z = np.load(event_dir / f'{event}.npz')
    x_post, x_pre = z['X'][tile], z['X_pre'][tile] if 'X_pre' in z.files else None
    offset = _offline_offset(event)
    if offset is None:
        offset = stored_offset(event_dir, event)
    valid = ev.valid[tile]
    ck, rf = find_checkpoint(checkpoint), find_rf_model(rf_model)
    methods = ['dnbr'] + (['rf'] if rf else []) + (['unet'] if ck else [])
    thr = _frozen_threshold('pixel_rf')
    uthr = _frozen_threshold('unet')
    out = predict_tile(x_post, x_pre=x_pre, methods=tuple(methods), offset=offset,
                       threshold=thr, unet_threshold=uthr, checkpoint=ck, rf_model=rf, valid=valid)
    res = {'event': event, 'tile': tile, 'offset': offset}
    dn = pred_root / 'preds_dnbr' / f'{event}.npz'
    if dn.exists():
        dnz = np.load(dn)
        same = float((out['dnbr']['mask'] == dnz['mask'][tile]).mean())
        res['dnbr_agreement_with_offline'] = round(same, 4)
    else:
        res['dnbr_agreement_with_offline'] = 'offline preds_dnbr not available'
    rfz = pred_root / 'preds_pixel_rf' / f'{event}.npz'
    if 'rf' in out and rfz.exists():
        rf = np.load(rfz)
        offline = (rf['prob'][tile].astype(np.float32) >= thr).astype(np.uint8)
        offline[~valid] = 255
        same = float((out['rf']['mask'] == offline).mean())
        res['pixel_rf_agreement_with_offline'] = round(same, 4)
    else:
        res['pixel_rf_agreement_with_offline'] = 'offline preds_pixel_rf not available'
    res['unet_status'] = ('checkpoint loaded' if 'unet' in out else 'checkpoint not supplied')
    res['thresholds'] = {m: out[m]['threshold'] for m in out}
    return res


def _frozen_threshold(method):
    """The validation-frozen threshold recorded by the shared evaluator (default 0.5)."""
    p = DEFAULT_ROOT / 'results' / 'task5_thresholds.json'
    if p.exists():
        try:
            rec = json.loads(p.read_text())
        except ValueError:
            return 0.5
        for ev_rec in rec.get(method, {}).values():
            if isinstance(ev_rec, dict) and ev_rec.get('threshold') is not None:
                return float(ev_rec['threshold'])
    return 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles (full Drive data or generated fixture)')
    ap.add_argument('--event', default='event_D_jijel_2026', help='e.g. event_D_jijel_2026')
    ap.add_argument('--checkpoint', help='Task 5 best.pt; default: auto-discovered (models/unet_best.pt, '
                                         'task5_part1/models/unet_best.pt, synthetic_data/runs/.../best.pt)')
    ap.add_argument('--rf_model', help='pixel RF model written by python -m src.evaluation.baselines')
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=['unet', 'dnbr', 'rf'],
                    help="methods to run; 'unet' is skipped with a message when no checkpoint is found")
    ap.add_argument('--tiles', nargs='+', type=int, help='tile rows to show; default: 3 informative tiles')
    ap.add_argument('--threshold', type=float, default=0.55, help="threshold for 'unet' and 'rf'")
    ap.add_argument('--dnbr_threshold', type=float, default=DNBR_BURNED, help="threshold for 'dnbr'")
    ap.add_argument('--data_meta', default=None, help='folder with <event>.json (dNBR offset)')
    ap.add_argument('--pred_root', default=str(DEFAULT_ROOT / 'results' / 'preds'),
                    help='offline prediction root for --selftest (default: task5_part1/results/preds)')
    ap.add_argument('--out', default=str(DEFAULT_ROOT / 'figures' / 'task5_demo.png'), help='figure file')
    ap.add_argument('--save', help='also save proba / mask of the shown tiles to this npz')
    ap.add_argument('--show', action='store_true', help='open the figure window (default: only save it)')
    ap.add_argument('--selftest', action='store_true', help='run the parity self-test and print JSON')
    ap.add_argument('--strict', action='store_true', help='fail instead of skipping unavailable methods')
    a = ap.parse_args(argv)

    event_dir = Path(a.event_dir)
    if not event_dir.exists():
        raise SystemExit(f'event folder not found: {event_dir}\nProvide a local event archive folder '
                         'with --event_dir. The app can use the real demo samples in '
                         'task5_part1/app_samples/.')
    if a.selftest:
        print(json.dumps(self_test(a.event, (a.tiles or [0])[0], event_dir, a.pred_root,
                                    a.checkpoint, a.rf_model), indent=2))
        return

    ck = find_checkpoint(a.checkpoint)
    rf = find_rf_model(a.rf_model)
    methods = []
    for m in a.methods:
        if m == 'unet' and ck is None:
            msg = ("method 'unet' skipped: no Task 5 checkpoint. Pass --checkpoint PATH, set "
                   "AICHA_DEMO_CKPT, or build one with python scripts/make_synthetic_event.py --all")
            if a.strict:
                raise SystemExit(msg)
            print(msg)
            continue
        if m in ('rf', 'pixel_rf') and rf is None:
            msg = "method 'rf' skipped: no pixel RF model. Pass --rf_model or run python -m src.evaluation.baselines"
            if a.strict:
                raise SystemExit(msg)
            print(msg)
            continue
        if m == 'pixel_rf':
            m = 'rf'
        if m not in methods:
            methods.append(m)
    if not methods:
        raise SystemExit('no method can run: no checkpoint and no RF model; run scripts/make_synthetic_event.py --all')

    ev = Event(event_dir, a.event)
    z = np.load(event_dir / f'{a.event}.npz')
    x_pre = z['X_pre'] if 'X_pre' in z.files else None
    offset = stored_offset(a.data_meta or event_dir, a.event)
    if offset is None and x_pre is not None:
        from .evaluation.baselines import dnbr_tiles as _dt
        offset = float(np.median([event_offset(d, a.dnbr_threshold, buffer_px=5, min_ref_px=50)
                                  for d in _dt(x_pre, z['X'])]))

    demo = BurnDemo(ck, rf)
    results = demo.predict_tile(ev.X, tuple(methods), x_pre=x_pre, threshold=a.threshold,
                                offset=offset, dnbr_threshold=a.dnbr_threshold, valid=ev.valid)

    v, g = ev.valid, (ev.ref == 1) & ev.valid
    for m, res in results.items():
        p = (res['mask'] == 1) & v
        tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
        print(f'{m:>5}: IoU {tp / max(1, tp + fp + fn):.3f}  dice {2 * tp / max(1, 2 * tp + fp + fn):.3f}'
              f'  precision {tp / max(1, tp + fp):.3f}  recall {tp / max(1, tp + fn):.3f}'
              f'  (valid px {int(v.sum())})')
        if 'metadata' in res and res['metadata'].get('warnings'):
            for w in res['metadata']['warnings']:
                print(f'      note: {w}')

    tiles = a.tiles or _pick_tiles(ev.ref)
    demo_figure(ev, results, tiles, a.out, a.show)
    if a.save:
        np.savez_compressed(a.save, tile=np.asarray(tiles),
                            **{f'{m}_{k}': results[m][k] for m in results for k in results[m]
                               if k != 'metadata'})
        print(f'predictions of the shown tiles -> {a.save}')


if __name__ == '__main__':
    main()
