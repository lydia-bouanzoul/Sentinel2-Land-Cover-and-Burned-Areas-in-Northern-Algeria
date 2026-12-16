"""Retrain the two learned baselines on the REAL Sentinel-2 fire events.

1. pixel RF   - the project's own `train_pixel_rf` on the two TRAIN events (A, B)
2. U-Net      - `src.segmentation.train` with task5_part1/configs/real_unet.json
               (train events A+B, validation event C - the frozen team split)

Outputs land in task5_part1/models/ so the app auto-discovers them:
    pixel_rf.joblib  (replaces the synthetic-trained one)
    unet_best.pt     (copied from the run's best.pt)
Run AFTER all four real events are downloaded into
task5_part1/data/processed/events/ (see download_real_events.py).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'work' / 't5app'
sys.path.insert(0, str(ROOT))
EV = ROOT / 'task5_part1' / 'data' / 'processed' / 'events'
MODELS = ROOT / 'task5_part1' / 'models'
SPLITS = ROOT / 'task5_part1' / 'splits' / 'events_split.json'
RUNS = ROOT / 'task5_part1' / 'runs'

from src.evaluation.baselines import train_pixel_rf  # noqa: E402


def main():
    splits = json.loads(SPLITS.read_text())
    train_events = splits['train']

    print('== pixel RF on real events', train_events, flush=True)
    rf_out = MODELS / 'pixel_rf.joblib'
    train_pixel_rf(str(EV), train_events, str(rf_out), n_estimators=300, max_pixels=300_000, seed=0)
    print('RF saved:', rf_out, flush=True)

    print('== U-Net (unet_scratch) on real events - this is the slow part', flush=True)
    cmd = [sys.executable, '-m', 'src.segmentation.train',
           '--config', 'task5_part1/configs/real_unet.json', '--model', 'unet_scratch',
           '--event_dir', str(EV), '--out', str(RUNS)]
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit('U-Net training failed')

    run_dir = RUNS / 'unet_scratch_seed0_frac1.0'
    summary = json.loads((run_dir / 'summary.json').read_text())
    print('U-Net summary:', {k: summary[k] for k in ('best_epoch', 'best_val', 'threshold')}, flush=True)
    shutil.copy2(run_dir / 'best.pt', MODELS / 'unet_best.pt')
    print('checkpoint copied to', MODELS / 'unet_best.pt', flush=True)


if __name__ == '__main__':
    main()
