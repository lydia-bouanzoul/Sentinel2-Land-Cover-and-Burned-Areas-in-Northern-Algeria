"""A7 - Common evaluation and metrics framework (Student 1).

One evaluator that every method (dNBR, pixel Random Forest, and Student 2's U-Net) goes through,
so all numbers in the report are computed the same way:

  * reads the ground-truth mask (255 = unknown, excluded everywhere),
  * restricts every statistic to valid pixels (data/processed/valid_masks.npz),
  * accepts binary masks or probability maps; probabilities are thresholded ONCE on the
    validation event, the threshold is frozen and recorded, then applied to the test event
    (never selected on test data),
  * reports per-event rows, a macro average across events (so a large fire cannot hide the
    performance on a small one) and pooled pixel metrics,
  * adds tile-level bootstrap 95 % confidence intervals per event.

Metric conventions (documented as required by the plan):
    TP = pred1 & gt1, FP = pred1 & gt0, FN = pred0 & gt1, TN = pred0 & gt0  (valid, known pixels)
    IoU = TP/(TP+FP+FN); Dice = 2TP/(2TP+FP+FN); precision = TP/(TP+FP); recall = TP/(TP+FN)
    Empty denominators (possible only on per-tile rows): if pred and gt are both empty on a tile,
    IoU/Dice are recorded as 1.0 (perfect agreement on the empty set) and precision/recall as 1.0;
    `n_gt_burned_px` is reported next to every row so empty tiles are visible. At event/pool
    level every event has burned pixels, so this convention never kicks in there.

Shared results schema (results/task5_metrics.csv):
    method, split, level, event, threshold, n_tiles, n_valid_px, n_gt_burned_px,
    tp, fp, fn, tn, iou, dice, precision, recall,
    iou_ci_low, iou_ci_high, dice_ci_low, dice_ci_high, note
"""
import numpy as np


def confusion_counts(pred, gt, valid):
    """TP/FP/FN/TN over pixels that are valid AND known (gt != 255).

    pred, gt, valid: arrays of the same shape (any number of leading dims), pred/gt binary
    (0/1), valid bool/uint8. Returns a dict of ints.
    """
    ok = (valid != 0) & (gt != 255)
    p = (pred == 1) & ok
    g = (gt == 1) & ok
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((~p & ~g & ok).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n_gt_burned_px': int(g.sum()), 'n_valid_px': int(ok.sum())}


def metrics_from_counts(c):
    """IoU/Dice/precision/recall from a confusion_counts dict, with explicit conventions."""
    tp, fp, fn, tn = c['tp'], c['fp'], c['fn'], c['tn']
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    dice_den = 2 * tp + fp + fn
    dice = 2 * tp / dice_den if dice_den else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    return {'iou': float(iou), 'dice': float(dice), 'precision': float(precision), 'recall': float(recall)}


def segmentation_metrics(pred, gt, valid=None):
    """Convenience wrapper: counts + ratios in one dict (mirrors the team's evaluate.segmentation_metrics
    at event level: same formulas, plus the explicit zero-denominator convention)."""
    if valid is None:
        valid = np.ones_like(gt)
    return {**confusion_counts(pred, gt, valid), **metrics_from_counts(confusion_counts(pred, gt, valid))}


def per_tile_counts(pred, gt, valid):
    """Flatten leading dims: counts per tile. pred/gt (n, H, W), valid (n, H, W)."""
    n = pred.shape[0]
    out = []
    for i in range(n):
        out.append(confusion_counts(pred[i], gt[i], valid[i]))
    return out


def bootstrap_ci_counts(counts, metric='iou', reps=1000, seed=0):
    """95 % CI by resampling TILES (with replacement) and re-pooling their confusion counts.

    counts: list of per-tile count dicts (see per_tile_counts). Cheap: only the four integers
    per tile are resampled, not the pixels.
    """
    rng = np.random.default_rng(seed)
    tp = np.array([c['tp'] for c in counts], float)
    fp = np.array([c['fp'] for c in counts], float)
    fn = np.array([c['fn'] for c in counts], float)
    vals = []
    n = len(tp)
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        t, f, u = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
        if metric == 'iou':
            v = t / (t + f + u) if (t + f + u) else 1.0
        else:
            den = 2 * t + f + u
            v = 2 * t / den if den else 1.0
        vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def best_threshold_on_val(prob, gt, valid, grid):
    """Pick the probability threshold with the best validation IoU (the ONLY allowed use of
    validation labels for a probability method). Returns (threshold, val_iou)."""
    best_t, best_iou = 0.5, -1.0
    for t in grid:
        m = metrics_from_counts(confusion_counts((prob >= t).astype(np.uint8), gt, valid))
        if m['iou'] > best_iou:
            best_t, best_iou = float(t), m['iou']
    return best_t, best_iou


def metric_row(**kw):
    return kw
