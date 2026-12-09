"""Classical baseline models (Task 2): SVM and Random Forest on hand-made features, and the
pixel-wise Random Forest for burned areas.

Tuning rule (fair to the label budgets): each budget is tuned with only the labels it has.
  1% and 10%: 3-fold cross-validation INSIDE the training subset (the validation set's 2,700 labels
              would be more labels than the budget itself).
  100%:       the validation split, as usual.
The test split is never used for any choice.
"""
import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SVM_GRID = [{'C': C, 'gamma': g} for C in (1, 10, 100) for g in (0.003, 0.01, 0.03)]
RF_GRID = [{'max_features': m, 'min_samples_leaf': l} for m in ('sqrt', 0.3) for l in (1, 2)]


def make_model(kind, params, seed=0, proba=True, n_trees=500):
    if kind == 'svm':
        svc = SVC(kernel='rbf', C=params['C'], gamma=params['gamma'], random_state=seed)
        clf = CalibratedClassifierCV(svc, method='sigmoid', cv=5, ensemble=False) if proba else svc
        return make_pipeline(StandardScaler(), clf)
    if kind == 'rf':
        return RandomForestClassifier(n_estimators=n_trees, max_features=params['max_features'],
                                      min_samples_leaf=params['min_samples_leaf'], n_jobs=-1, random_state=seed)
    raise ValueError(kind)


def _score(kind, p, Ftr, ytr, Fev, yev, seed):
    m = make_model(kind, p, seed, proba=False, n_trees=200)       # cheaper models while tuning
    m.fit(Ftr, ytr)
    return f1_score(yev, m.predict(Fev), average='macro')


def tune(kind, Ftr, ytr, Fva=None, yva=None, seed=0, log=print):
    """Grid search. With Fva/yva: score on validation. Without: 3-fold CV inside the training set."""
    grid = SVM_GRID if kind == 'svm' else RF_GRID
    rows = []
    for p in grid:
        if Fva is not None:
            s = _score(kind, p, Ftr, ytr, Fva, yva, seed)
        else:
            cv = StratifiedKFold(3, shuffle=True, random_state=seed)
            s = np.mean([_score(kind, p, Ftr[a], ytr[a], Ftr[b], ytr[b], seed) for a, b in cv.split(Ftr, ytr)])
        rows.append({**p, 'macro_f1': round(float(s), 4)})
    best = max(rows, key=lambda r: r['macro_f1'])
    log(f'  {kind} best {best}')
    return {k: v for k, v in best.items() if k != 'macro_f1'}, rows


def fit_predict(kind, params, Ftr, ytr, eval_sets, seed):
    """Fit one model; return {name: probabilities} for each (name, F) in eval_sets, and fit seconds."""
    t = time.time()
    m = make_model(kind, params, seed).fit(Ftr, ytr)
    sec = time.time() - t
    return m, {name: m.predict_proba(F) for name, F in eval_sets.items()}, sec


def grouped_permutation_importance(model, F, y, groups, n_repeats=5, seed=0):
    """Drop in validation macro-F1 when ALL columns of a feature group are shuffled together."""
    rng = np.random.default_rng(seed)
    base = f1_score(y, model.predict(F), average='macro')
    out = {}
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Fp = F.copy()
            perm = rng.permutation(len(F))
            Fp[:, cols] = F[perm][:, cols]
            drops.append(base - f1_score(y, model.predict(Fp), average='macro'))
        out[g] = (float(np.mean(drops)), float(np.std(drops)))
    return base, out


# ---------------- pixel-wise Random Forest for burned areas ----------------

def sample_pixels(feats, mask, n_per_class=100_000, seed=0):
    """Balanced sample of burned / unburned pixels (ignore = 255 skipped).
    feats (n, H, W, k), mask (n, H, W) -> (m, k), (m,)"""
    rng = np.random.default_rng(seed)
    f, m = feats.reshape(-1, feats.shape[-1]), mask.ravel()
    idx = []
    for c in (0, 1):
        pool = np.flatnonzero(m == c)
        if len(pool):
            idx.append(rng.choice(pool, min(n_per_class, len(pool)), replace=False))
    idx = np.concatenate(idx)
    return f[idx], m[idx]


def pixel_rf(Xtr, ytr, seed=0, n_trees=200):
    return RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=5, max_features='sqrt',
                                  n_jobs=-1, random_state=seed).fit(Xtr, ytr)


def predict_tiles(model, feats, batch=200):
    """Burn probability per pixel: feats (n, H, W, k) -> (n, H, W) float32."""
    n, H, W, k = feats.shape
    out = np.empty((n, H, W), np.float32)
    for s in range(0, n, batch):
        f = feats[s:s + batch].reshape(-1, k)
        out[s:s + batch] = model.predict_proba(f)[:, 1].reshape(-1, H, W)
    return out
