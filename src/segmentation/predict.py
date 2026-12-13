"""Inference API for the Task 5 U-Net (student 2): the one entry point the app calls.

    import numpy as np
    from src.segmentation.predict import Segmenter
    seg = Segmenter('/content/drive/MyDrive/task5/runs/main/unet_simclr_seed0_frac1.0/best.pt')
    z = np.load('event_C_Eltarf_2022.npz')
    out = seg.predict(z['X'][:4])
    out['proba'].shape, out['mask'].shape      # (4, 64, 64) float32 in [0, 1], (4, 64, 64) uint8, 1 = burned

Input contract   tiles exactly as stored in <event>.npz['X']: integer DN (reflectance x 10000, uint16),
                 shape [12, H, W] or [N, 12, H, W], bands in src.bands.BANDS_12 order, H and W multiples of 16.
                 The caller does NOT normalise: the checkpoint holds the TRAIN-event mean / std and applies them.
Output           dict: proba [N, H, W] ([H, W] for one tile), mask = proba >= threshold, threshold (chosen on the
                 validation event when the run was trained, unless given), model, epoch, checkpoint, bands.
Errors           ValueError for a wrong shape, band count or dtype, or a file that is not a Task 5 U-Net checkpoint.
Deterministic    eval mode, float32, no augmentation: same checkpoint + input + threshold give the same output.

Command line: score finished runs on one event (the test event is scored once, after B7):
    python -m src.segmentation.predict --runs RUNS/main/unet_*_frac1.0 --event_dir EVENT_DIR \
        --event event_D_jijel_2026 --out RUNS/main/results_test_D.csv
Each run folder also gets pred_<event>.npz: proba (float16), mask, tile (row in the event npz) and origins
(tile origin in the event box, pixels; the event json holds the CRS and geotransform).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..bands import BANDS_12
from ..evaluate import segmentation_metrics
from .unet import MODEL_NAMES, UNet

REQUIRED_KEYS = ('model', 'model_name', 'bands', 'norm', 'threshold')


class Segmenter:
    """A trained U-Net run (its best.pt), ready to predict burned-area maps."""

    def __init__(self, checkpoint, device='cpu'):
        self.checkpoint = str(checkpoint)
        ck = torch.load(checkpoint, map_location='cpu')
        missing = [k for k in REQUIRED_KEYS if not isinstance(ck, dict) or k not in ck]
        if missing:
            raise ValueError(f'{checkpoint} is not a Task 5 U-Net checkpoint: missing {missing}')
        if ck['model_name'] not in MODEL_NAMES or list(ck['bands']) != BANDS_12:
            raise ValueError(f'{checkpoint}: model {ck["model_name"]!r} with bands {ck["bands"]} is not '
                             f'one of {MODEL_NAMES} on BANDS_12')
        self.mean = np.asarray(ck['norm'].get('mean', []), np.float32)[:, None, None]
        self.std = np.asarray(ck['norm'].get('std', []), np.float32)[:, None, None]
        if len(self.mean) != len(BANDS_12) or len(self.std) != len(BANDS_12):
            raise ValueError(f'{checkpoint}: normalisation needs {len(BANDS_12)} means and stds')
        self.model = UNet(len(BANDS_12))
        try:
            self.model.load_state_dict(ck['model'])
        except RuntimeError as e:
            raise ValueError(f'{checkpoint}: weights do not fit the U-Net ({e})') from None
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.model_name, self.bands, self.threshold = ck['model_name'], BANDS_12, float(ck['threshold'])
        self.epoch, self.config = ck.get('epoch'), ck.get('config', {})

    @torch.no_grad()
    def predict(self, tiles, threshold=None, batch_size=64):
        x = np.asarray(tiles)
        single = x.ndim == 3
        if single:
            x = x[None]
        if x.ndim != 4:
            raise ValueError(f'tiles must be [12, H, W] or [N, 12, H, W], got shape {x.shape}')
        if x.shape[1] != len(self.bands):
            raise ValueError(f'expected {len(self.bands)} bands in the order {self.bands}, got {x.shape[1]}')
        if x.dtype.kind not in 'ui':
            raise ValueError(f'tiles must be integer DN (uint16, reflectance x 10000) as in <event>.npz X, '
                             f'got {x.dtype}: do not normalise or rescale before calling')
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError(f'H and W must be multiples of 16, got {x.shape[-2:]}')
        thr = self.threshold if threshold is None else float(threshold)
        P = []
        for i in range(0, len(x), batch_size):
            b = torch.from_numpy((x[i:i + batch_size].astype(np.float32) - self.mean) / self.std)
            P.append(torch.sigmoid(self.model(b.to(self.device)))[:, 0].cpu().numpy())
        proba = np.concatenate(P)
        mask = (proba >= thr).astype(np.uint8)
        if single:
            proba, mask = proba[0], mask[0]
        return {'proba': proba, 'mask': mask, 'threshold': thr, 'model': self.model_name, 'epoch': self.epoch,
                'checkpoint': self.checkpoint, 'bands': self.bands}


def score_runs(run_dirs, event_dir, event, out_csv, device='cpu'):
    """Predict one event with every run, save pred_<event>.npz in each run folder, write one metrics row per run."""
    z = np.load(Path(event_dir) / f'{event}.npz')
    X, rows = z['X'], []
    for run in map(Path, run_dirs):
        seg = Segmenter(run / 'best.pt', device)
        key = seg.config.get('eval_mask', 'mask')
        ref = z[key] if key in z.files else z['mask']
        out = seg.predict(X)
        np.savez_compressed(run / f'pred_{event}.npz', proba=out['proba'].astype(np.float16), mask=out['mask'],
                            tile=np.arange(len(X)), origins=z['origins'])
        rows.append({'model': seg.model_name, 'seed': seg.config.get('seed'), 'event': event,
                     'threshold': out['threshold'], **segmentation_metrics(out['mask'], ref), 'run': run.name})
        print(rows[-1])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='run folders, each with a best.pt')
    ap.add_argument('--event_dir', required=True)
    ap.add_argument('--event', required=True, help='e.g. event_D_jijel_2026')
    ap.add_argument('--out', required=True, help='metrics CSV, one row per run')
    a = ap.parse_args()
    runs = sorted(r for r in a.runs if (Path(r) / 'best.pt').exists())
    score_runs(runs, a.event_dir, a.event, a.out, 'cuda' if torch.cuda.is_available() else 'cpu')


if __name__ == '__main__':
    main()
