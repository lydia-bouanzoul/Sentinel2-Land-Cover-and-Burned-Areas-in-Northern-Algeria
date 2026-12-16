"""Shared burned-area metrics (Task 5 part 1, A7).

The same counting rules are used by the evaluator, the comparison tables, the demo application and the
tests, so every number in the project is computed the same way:

    valid, known pixel : reference != 255 AND no band with DN 0 on either date
    TP = pred 1 and gt 1, FP = pred 1 and gt 0, FN = pred 0 and gt 1, TN = pred 0 and gt 0
    IoU = TP / (TP + FP + FN), Dice = 2 TP / (2 TP + FP + FN),
    precision = TP / (TP + FP), recall = TP / (TP + FN)

Zero-denominator convention (only possible on per-tile rows or an event with no burned pixel):
when prediction and reference are both empty the tile is a perfect agreement, so IoU, Dice,
precision and recall are 1.0. `n_gt_burned_px` is reported next to every row so empty tiles are
visible; at event / split level every real event has burned pixels, so the convention does not
change any reported number.
"""
import numpy as np

METRICS = ('iou', 'dice', 'precision', 'recall')
IGNORE = 255


def confusion_counts(pred, gt, valid=None):
    """TP/FP/FN/TN over pixels that are valid AND known (gt != 255).

    pred, gt, valid: arrays of the same shape (any leading dims); pred/gt binary (0/1), valid
    bool/uint8 (None: every pixel valid). Returns a dict of Python ints.
    """
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    ok = (gt != IGNORE) if valid is None else ((np.asarray(valid) != 0) & (gt != IGNORE))
    p = (pred == 1) & ok
    g = (gt == 1) & ok
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((~p & ~g & ok).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'n_gt_burned_px': int(g.sum()), 'n_valid_px': int(ok.sum())}


def metrics_from_counts(c):
    """IoU / Dice / precision / recall from a confusion_counts dict, with the documented convention."""
    tp, fp, fn = float(c['tp']), float(c['fp']), float(c['fn'])
    union = tp + fp + fn
    dice_den = 2 * tp + fp + fn
    return {'iou': tp / union if union else 1.0,
            'dice': 2 * tp / dice_den if dice_den else 1.0,
            'precision': tp / (tp + fp) if (tp + fp) else 1.0,
            'recall': tp / (tp + fn) if (tp + fn) else 1.0}


def segmentation_metrics(pred, gt, valid=None):
    """Counts + ratios in one dict (same formulas as src.evaluate.segmentation_metrics, plus valid)."""
    c = confusion_counts(pred, gt, valid)
    return {**c, **metrics_from_counts(c)}


def per_tile_counts(pred, gt, valid):
    """Confusion counts per tile. pred/gt (n, H, W), valid (n, H, W) or None."""
    n = len(pred)
    if valid is None:
        return [confusion_counts(pred[i], gt[i]) for i in range(n)]
    return [confusion_counts(pred[i], gt[i], valid[i]) for i in range(n)]


def bootstrap_ci_counts(counts, metric='iou', reps=1000, seed=0):
    """95 % confidence interval by resampling TILES with replacement and re-pooling the counts.

    Only the four integers per tile are resampled, so this is cheap even with thousands of tiles.
    """
    if not counts or reps <= 0:
        return {}
    rng = np.random.default_rng(seed)
    tp = np.array([c['tp'] for c in counts], float)
    fp = np.array([c['fp'] for c in counts], float)
    fn = np.array([c['fn'] for c in counts], float)
    if len(tp) < 2:
        return {}
    idx = rng.integers(0, len(tp), size=(reps, len(tp)))
    T, F, N = tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)
    if metric == 'iou':
        den = T + F + N
        vals = np.where(den > 0, T / np.maximum(den, 1e-12), 1.0)
    else:
        den = 2 * T + F + N
        vals = np.where(den > 0, 2 * T / np.maximum(den, 1e-12), 1.0)
    return {'ci_low': float(np.percentile(vals, 2.5)), 'ci_high': float(np.percentile(vals, 97.5))}


def best_threshold_on_val(prob, gt, valid, grid):
    """Probability threshold with the best pooled validation IoU (the only allowed use of val labels).

    Returns (threshold, val_iou).
    """
    best_t, best = 0.5, -1.0
    for t in grid:
        m = metrics_from_counts(confusion_counts((np.asarray(prob) >= t).astype(np.uint8), gt, valid))
        if m['iou'] > best:
            best_t, best = float(t), m['iou']
    return best_t, best


def summarize(counts):
    """Pool a list of per-tile confusion counts and compute the four metrics."""
    tot = {k: int(sum(c[k] for c in counts)) for k in ('tp', 'fp', 'fn', 'tn', 'n_gt_burned_px', 'n_valid_px')}
    return tot, metrics_from_counts(tot)


def burned_area_ha(binary, res_m=10.0):
    """Hectares of the pixels labelled 1 at a known pixel size in metres (255 never counts)."""
    b = np.asarray(binary)
    return float((b == 1).sum()) * float(res_m) ** 2 / 1e4
