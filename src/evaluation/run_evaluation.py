"""Command line of the shared burned-area evaluator (Task 5 part 1, A7).

    python -m src.evaluation.run_evaluation
    python -m src.evaluation.run_evaluation --pred_root RUNS/for_student1/results \
        --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
        --splits splits/events_split.json --out results/metrics.csv --thresholds results/thresholds.json

The default paths refer to the local full-data layout and prediction folders; those files are not
included in a fresh clone. Pass a local Drive event folder and the corresponding prediction root to
score real events. For an isolated synthetic run, generate `synthetic_data/` and pass its event,
split, prediction and output paths explicitly.

Scores every folder preds_<method> under --pred_root on every event of the frozen split with the same
rules (see src/evaluation/evaluator.py): reference mask_manual with fallback to mask, valid pixels
without DN 0 on either date, threshold chosen on the validation events, event / macro_avg / pooled
rows, tile-bootstrap confidence intervals. The CSV columns are exactly those of
results/task5_unet_shared_evaluator_metrics.csv, so new and old rows can be concatenated.
"""
import argparse
from pathlib import Path

import numpy as np

from .evaluator import DEFAULT_GRID, FIELDS, evaluate_methods

DEFAULT_ROOT = Path('task5_part1')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_root', default=str(DEFAULT_ROOT / 'results' / 'preds'),
                    help='folder that holds the preds_<method>/ prediction folders '
                         '(default: task5_part1/results/preds)')
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles '
                         '(default: task5_part1/data/processed/events)')
    ap.add_argument('--splits', default=str(DEFAULT_ROOT / 'splits' / 'events_split.json'),
                    help='frozen split (train/val/test events)')
    ap.add_argument('--out', default=str(DEFAULT_ROOT / 'results' / 'task5_metrics.csv'),
                    help='metrics CSV (one row per event/macro/pooled)')
    ap.add_argument('--thresholds', default=str(DEFAULT_ROOT / 'results' / 'task5_thresholds.json'),
                    help='chosen threshold and validation IoU of every method')
    ap.add_argument('--eval_mask', default='mask_manual',
                    help="reference key: 'mask_manual' with fallback to 'mask'")
    ap.add_argument('--grid', nargs=3, type=float, default=(0.10, 0.90, 0.05),
                    metavar=('MIN', 'MAX', 'STEP'),
                    help='threshold grid swept on the validation events (default 0.10 0.90 0.05)')
    ap.add_argument('--bootstrap', type=int, default=1000,
                    help='bootstrap resamples for the event CIs (0: none)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    grid = [round(float(t), 2) for t in np.arange(a.grid[0], a.grid[1] + 1e-9, a.grid[2])]
    try:
        rows, thresholds = evaluate_methods(a.pred_root, a.event_dir, a.splits, a.out, a.thresholds,
                                            eval_mask=a.eval_mask, grid=grid, bootstrap=a.bootstrap,
                                            seed=a.seed)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f'evaluation failed: {exc}\n'
                         'Provide local event archives and prediction folders; use explicit paths for '
                         'the synthetic fixture generated under synthetic_data/.')
    if not rows:
        raise SystemExit(f'nothing scored under {a.pred_root}: every folder lacks the event npz files')
    print(f'\n{len(rows)} rows for {len(thresholds)} methods -> {a.out} and {a.thresholds}')
    print('columns:', ','.join(FIELDS))


if __name__ == '__main__':
    main()
