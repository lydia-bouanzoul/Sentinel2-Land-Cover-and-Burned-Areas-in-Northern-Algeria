"""Hand-made features for the classical baseline (Task 2).

Per 13-band patch (EuroSAT or Algerian Level-1C), 106 features in 4 groups:
  spectral  26  mean and std of each band
  indices   20  NDVI, NDWI, NBR, NDBI: mean, std, 10th / 50th / 90th percentile
  lbp       30  uniform LBP histogram (P=8, R=1, 10 bins) on B04, B08, B11
  glcm      30  GLCM contrast, dissimilarity, homogeneity, energy, correlation,
                at distances 1 and 2 (averaged over 4 directions), on B04, B08, B11

Per pixel of a 12-band Level-2A fire tile: 12 bands + 5 indices (for the pixel-wise Random Forest).

All band positions come from src/bands.py (B8A is LAST in EuroSAT files).
"""
import numpy as np

from .bands import BANDS_12, BANDS_13

B13 = {b: i for i, b in enumerate(BANDS_13)}
B12 = {b: i for i, b in enumerate(BANDS_12)}
TEXTURE_BANDS = ('B04', 'B08', 'B11')            # red, near-infrared, SWIR: colour, vegetation, soil
INDICES = {                                       # name: (a, b) -> (a - b) / (a + b)
    'NDVI': ('B08', 'B04'),                       # vegetation
    'NDWI': ('B03', 'B08'),                       # open water (McFeeters 1996)
    'NBR':  ('B08', 'B12'),                       # burn / moisture
    'NDBI': ('B11', 'B08'),                       # built-up
}
GLCM_PROPS = ('contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation')
GLCM_LEVELS = 32


def feature_names():
    names = [f'{s}_{b}' for b in BANDS_13 for s in ('mean', 'std')]
    names += [f'{i}_{s}' for i in INDICES for s in ('mean', 'std', 'p10', 'p50', 'p90')]
    names += [f'lbp_{b}_{k}' for b in TEXTURE_BANDS for k in range(10)]
    names += [f'glcm_{b}_{p}_d{d}' for b in TEXTURE_BANDS for p in GLCM_PROPS for d in (1, 2)]
    return names


def feature_groups():
    """Column indices of each group, for grouped permutation importance."""
    n = feature_names()
    return {g: [i for i, s in enumerate(n) if test(s)] for g, test in (
        ('spectral', lambda s: s.startswith(('mean_', 'std_'))),
        ('indices', lambda s: s.split('_')[0] in INDICES),
        ('lbp', lambda s: s.startswith('lbp_')),
        ('glcm', lambda s: s.startswith('glcm_')))}


def quant_ranges(norm_mean, norm_std):
    """Fixed grey-level ranges for GLCM, from the TRAIN normalisation stats (mean +- 2.5 std),
    so the same DN maps to the same grey level in every split and in Algeria."""
    lo = {b: max(0.0, norm_mean[B13[b]] - 2.5 * norm_std[B13[b]]) for b in TEXTURE_BANDS}
    hi = {b: norm_mean[B13[b]] + 2.5 * norm_std[B13[b]] for b in TEXTURE_BANDS}
    return lo, hi


def _nd(a, b):
    return (a - b) / (a + b + 1e-6)


def patch_features(x, lo, hi):
    """x: (13, H, W) DN patch -> 1-D float32 vector of 106 features."""
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    x = x.astype(np.float32)
    f = []
    for i in range(13):
        f += [x[i].mean(), x[i].std()]
    for a, b in INDICES.values():
        v = _nd(x[B13[a]], x[B13[b]])
        f += [v.mean(), v.std(), *np.percentile(v, (10, 50, 90))]
    for b in TEXTURE_BANDS:
        g = np.clip((x[B13[b]] - lo[b]) / (hi[b] - lo[b] + 1e-6), 0, 0.9999)
        lbp = local_binary_pattern((g * 255).astype(np.uint8), 8, 1, 'uniform')
        f += list(np.bincount(lbp.astype(int).ravel(), minlength=10)[:10] / lbp.size)
    for b in TEXTURE_BANDS:
        q = (np.clip((x[B13[b]] - lo[b]) / (hi[b] - lo[b] + 1e-6), 0, 0.9999) * GLCM_LEVELS).astype(np.uint8)
        m = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                         levels=GLCM_LEVELS, symmetric=True, normed=True)
        for p in GLCM_PROPS:
            v = graycoprops(m, p)                     # (2 distances, 4 angles)
            v = np.nan_to_num(v, nan=1.0 if p == 'correlation' else 0.0)   # flat patch: correlation undefined
            f += list(v.mean(axis=1))
    return np.asarray(f, np.float32)


def extract(X, norm_mean, norm_std, n_jobs=-1, chunk=500, log=print):
    """Features for an array of patches X (n, 13, H, W). Runs in parallel, in chunks."""
    from joblib import Parallel, delayed
    lo, hi = quant_ranges(np.asarray(norm_mean), np.asarray(norm_std))

    def run(sl):
        return np.stack([patch_features(X[i], lo, hi) for i in range(sl.start, sl.stop)])

    chunks = [slice(s, min(s + chunk, len(X))) for s in range(0, len(X), chunk)]
    out = []
    for k in range(0, len(chunks), 8):                # report progress every 8 chunks
        out += Parallel(n_jobs=n_jobs)(delayed(run)(c) for c in chunks[k:k + 8])
        log(f'  features: {min(len(X), chunks[min(k + 8, len(chunks)) - 1].stop)} / {len(X)}')
    F = np.concatenate(out)
    assert F.shape[1] == len(feature_names())
    return F


# ---------------- pixel features for burned-area segmentation (Level-2A, 12 bands) ----------------

PIXEL_INDICES = {'NDVI': ('B08', 'B04'), 'NDWI': ('B03', 'B08'), 'NBR': ('B08', 'B12'),
                 'NDBI': ('B11', 'B08'), 'NBR2': ('B11', 'B12')}


def pixel_feature_names():
    return list(BANDS_12) + list(PIXEL_INDICES)


def pixel_features(X):
    """X: (n, 12, H, W) DN post-fire tiles -> (n, H, W, 17) float32 (bands as reflectance + indices).
    Post-fire only: the dNBR used to build the masks needs the pre-fire image, so the model cannot
    simply recompute the label (see the circularity note in the plan)."""
    r = X.astype(np.float32) / 10000.0
    idx = [_nd(r[:, B12[a]], r[:, B12[b]]) for a, b in PIXEL_INDICES.values()]
    return np.concatenate([r, np.stack(idx, axis=1)], axis=1).transpose(0, 2, 3, 1)
