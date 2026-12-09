"""Shared metrics and the team results log. Task 6 extends this module; every task already uses it,
so all numbers in the report are computed the same way.
"""
import csv
import datetime
import subprocess
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .bands import EUROSAT_CLASSES, EUROSAT_TO_SHARED, SHARED_CLASSES


def classification_metrics(y_true, y_pred, labels=None):
    return {'macro_f1': float(f1_score(y_true, y_pred, average='macro', labels=labels, zero_division=0)),
            'accuracy': float(accuracy_score(y_true, y_pred))}


def bootstrap_ci(y_true, y_pred, metric='macro_f1', n=1000, seed=0, labels=None):
    """95% confidence interval by resampling the test patches (use it on small test sets)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(classification_metrics(y_true[i], y_pred[i], labels)[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def eurosat_proba_to_shared(P10):
    """(n, 10) EuroSAT class probabilities -> (n, 5) shared-class probabilities (sum of merged classes)."""
    P = np.zeros((len(P10), 5), np.float64)
    for j, c in enumerate(EUROSAT_CLASSES):
        P[:, SHARED_CLASSES.index(EUROSAT_TO_SHARED[c])] += P10[:, j]
    return P


def transfer_metrics(P10, y_shared):
    """Scores on the Algerian test set.
    P10       (n, 10) probabilities from a EuroSAT-trained model
    y_shared  (n,) labels 0..5, where 5 = Other (no EuroSAT class)
    Returns macro-F1 / accuracy on the 5 shared classes (Other excluded), and the AUROC of
    'max probability' for separating Other from known classes (unknown-class rejection)."""
    y_shared = np.asarray(y_shared)
    known = y_shared < 5
    pred = eurosat_proba_to_shared(P10).argmax(1)
    out = classification_metrics(y_shared[known], pred[known], labels=list(range(5)))
    lo, hi = bootstrap_ci(y_shared[known], pred[known], labels=list(range(5)))
    out.update({'macro_f1_ci_low': lo, 'macro_f1_ci_high': hi, 'n_known': int(known.sum())})
    if (~known).any() and known.any():
        out['unknown_auroc'] = float(roc_auc_score((~known).astype(int), 1 - P10.max(1)))
    return out


def segmentation_metrics(pred, mask):
    """pred, mask: arrays of 0/1, mask may hold 255 = ignore."""
    ok = mask != 255
    p, m = (pred == 1) & ok, (mask == 1) & ok
    tp, fp, fn = (p & m).sum(), (p & ~m).sum(), (~p & m).sum()
    return {'iou': float(tp / max(1, tp + fp + fn)), 'dice': float(2 * tp / max(1, 2 * tp + fp + fn)),
            'precision': float(tp / max(1, tp + fp)), 'recall': float(tp / max(1, tp + fn)),
            'burned_px': int(m.sum())}


def git_commit(repo='.'):
    try:
        return subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True).stdout.strip() or 'none'
    except Exception:
        return 'none'


RESULT_FIELDS = ['date', 'task', 'method', 'budget', 'seed', 'split', 'macro_f1', 'accuracy', 'iou', 'dice',
                 'precision', 'recall', 'unknown_auroc', 'macro_f1_ci_low', 'macro_f1_ci_high', 'seconds', 'commit', 'note']


def log_result(path, **row):
    """Append one row to the team results log (results/results.csv on Drive)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row.setdefault('date', datetime.datetime.now().strftime('%Y-%m-%d %H:%M'))
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def save_predictions(path, proba, y_true, index, classes):
    """Shared prediction format: one row per patch, its row index, true label, one probability per class."""
    import pandas as pd
    df = pd.DataFrame(np.asarray(proba), columns=[f'p_{c}' for c in classes])
    df.insert(0, 'y_true', np.asarray(y_true)); df.insert(0, 'index', np.asarray(index))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format='%.5f')
