"""Significance tests and confidence intervals for Task 6.

Classification (same test patches, two models):
  mcnemar            exact McNemar test on the patches where exactly one model is right
  paired_bootstrap   95% interval of the macro-F1 difference, resampling the test patches
  holm               Holm correction when several pairs are tested together
Segmentation (same tiles, two models):
  tile_counts        per-tile true positives / false positives / false negatives
  seg_bootstrap      95% interval of IoU, or of an IoU difference, resampling tiles
Domain gap:
  domain_classifier  how well a classifier tells EuroSAT patches from Algerian ones (0.5 = same domain)
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test. Returns b (A right, B wrong), c (A wrong, B right) and the two-sided p-value."""
    y, pa, pb = map(np.asarray, (y, pred_a, pred_b))
    ra, rb = pa == y, pb == y
    b, c = int((ra & ~rb).sum()), int((~ra & rb).sum())
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {'a_only_right': b, 'b_only_right': c, 'p_value': p}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_bootstrap(y, pred_a, pred_b, n=2000, seed=0, labels=None):
    """Macro-F1(A) - macro-F1(B): observed value and 95% interval over resampled test patches."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pred_a, pred_b))
    f = lambda t, p: f1_score(t, p, average='macro', labels=labels, zero_division=0)
    obs = f(y, pa) - f(y, pb)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(f(y[i], pa[i]) - f(y[i], pb[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {'diff': float(obs), 'ci_low': float(lo), 'ci_high': float(hi)}


def tile_counts(pred, mask):
    """pred, mask: (n, H, W); mask 255 = ignore. Returns (n, 3) array of tp, fp, fn per tile."""
    ok = mask != 255
    p, m = (pred == 1) & ok, (mask == 1) & ok
    return np.stack([(p & m).sum((1, 2)), (p & ~m).sum((1, 2)), (~p & m).sum((1, 2))], 1).astype(np.int64)


def _iou(c):
    tp, fp, fn = c.sum(0)
    return tp / max(1, tp + fp + fn)


def seg_bootstrap(counts_a, counts_b=None, n=2000, seed=0):
    """95% interval of IoU (one model) or of IoU(A) - IoU(B) (same tiles), resampling tiles."""
    rng = np.random.default_rng(seed)
    obs = _iou(counts_a) - (_iou(counts_b) if counts_b is not None else 0)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(counts_a), len(counts_a))
        vals.append(_iou(counts_a[i]) - (_iou(counts_b[i]) if counts_b is not None else 0))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    out = {'value': float(obs), 'ci_low': float(lo), 'ci_high': float(hi)}
    if counts_b is not None:
        out['share_below_zero'] = float(np.mean(np.asarray(vals) <= 0))
    return out


def domain_classifier(F_eu, F_dz, seed=0, folds=5):
    """Balanced accuracy of telling EuroSAT from Algeria (logistic regression, cross-validated).
    Uses as many EuroSAT patches as Algerian ones. 0.5 = the two domains look identical in this
    feature space; 1.0 = they are fully separable."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    n = min(len(F_eu), len(F_dz))
    X = np.vstack([F_eu[rng.choice(len(F_eu), n, replace=False)], F_dz[rng.choice(len(F_dz), n, replace=False)]])
    y = np.r_[np.zeros(n), np.ones(n)]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    s = cross_val_score(m, np.nan_to_num(X), y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
                        scoring='balanced_accuracy')
    return float(s.mean()), float(s.std())
