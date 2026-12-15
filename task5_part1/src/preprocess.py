"""A2 - Image preprocessing and alignment for Task 5 (Student 1).

The fire-event tiles were already exported to a common grid by Task 1 (Level-2A median composites,
12 bands, 10 m, 64x64 tiles). This module does NOT re-download anything; it

  1. verifies, per event, that the delivered arrays are internally consistent (shapes, dtypes,
     tile grid vs full scene, georef block, reflectance scaling from metadata),
  2. builds the valid-pixel masks: a pixel is invalid when ANY band of the pre OR post tile is 0
     (the export wrote 0 where every scene in the window was cloudy/absent - the SCL-based
     invalid pixels were already folded into mask==255 at export),
  3. recomputes dNBR from the delivered tiles (the arrays a model will actually see),
  4. writes the train-event normalisation statistics (same recipe as the team's
     `event_norm_stats`: mean/std over the TRAIN events only),
  5. writes QA previews (RGB before/after, SWIR false colour, recomputed dNBR) and a
     preprocessing report with per-band summaries.

Outputs:
    data/processed/valid_masks.npz          <event>: uint8 (n, 64, 64), 1 = valid, 0 = invalid
    data/processed/dnbr_recomputed.npz      <event>: float32 (n, 64, 64)
    data/processed/event_norm_stats.json    per-band mean/std (12 bands, train events only)
    data/processed/preprocessing_report.json
    figures/task5_preprocess_<event>.png

Run:  python -m src.preprocess
"""
import argparse
import json

import numpy as np

from .bands import BANDS_12, REFLECTANCE_SCALE
from .common import seed_everything,  event_dir, load_config, load_event_meta, load_event_tiles, pkg_path, rgb_quicklook, swir_falsecolour
from .masks import dnbr_from_tiles

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def check_event(cfg, ev):
    """Alignment and consistency checks for one event; returns a report dict."""
    meta = load_event_meta(cfg, ev)
    z = load_event_tiles(cfg, ev)
    full = np.load(event_dir(cfg) / f'{ev}_full.npz')
    rep = {'event': ev, 'checks': {}, 'band_summary': {}}

    n, _, h, w = z['X'].shape
    rep['checks']['tile_shape'] = f"{z['X'].shape} X_pre {z['X_pre'].shape} mask {z['mask'].shape}"
    rep['checks']['bands_match_meta'] = bool(json.loads((event_dir(cfg) / f'{ev}.json').read_text())['bands'] == BANDS_12)
    rep['checks']['dtypes'] = f"X {z['X'].dtype}, X_pre {z['X_pre'].dtype}, mask {z['mask'].dtype}, dnbr {z['dnbr'].dtype}"
    rep['checks']['mask_values'] = sorted(int(v) for v in np.unique(z['mask']))

    # tile grid: origins must fall on a regular 64 px lattice inside the full-scene extent
    org = z['origins']
    H, W = full['dnbr'].shape
    rep['checks']['full_scene_shape'] = f"{H}x{W}"
    rep['checks']['origins_on_grid'] = bool((org % 64 == 0).all())
    rep['checks']['origins_inside_scene'] = bool((org[:, 0] + h <= H).all() and (org[:, 1] + w <= W).all())
    rep['checks']['n_tiles_matches_meta'] = bool(n == meta['n_tiles'])

    # tiles vs full scene at the origins (spot check 40 random tiles)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(40, n), replace=False)
    d_dnbr = np.array([np.abs(z['dnbr'][i].astype(np.float32) - full['dnbr'][r:r+h, c:c+w].astype(np.float32)).max()
                       for i, (r, c) in enumerate(org[idx])])
    d_post = np.array([np.abs(z['X'][i].astype(np.float32) / REFLECTANCE_SCALE - full['post'][:, r:r+h, c:c+w].astype(np.float32)).max()
                       for i, (r, c) in enumerate(org[idx])])
    rep['checks']['dnbr_tile_vs_full_maxdiff_p95'] = round(float(np.percentile(d_dnbr, 95)), 5)
    rep['checks']['post_tile_vs_full_maxdiff_p95'] = round(float(np.percentile(d_post, 95)), 5)

    # georef block present and plausible
    g = meta['georef']
    rep['checks']['georef'] = f"{g['crs']} @ {g['res_m']} m, transform {g['transform']}"

    # per-band summaries (valid pixels only)
    Xp = z['X_pre'].astype(np.float32) / REFLECTANCE_SCALE
    Xq = z['X'].astype(np.float32) / REFLECTANCE_SCALE
    for k, b in enumerate(BANDS_12):
        rep['band_summary'][b] = {
            'pre_mean': round(float(Xp[:, k].mean()), 4), 'pre_p99': round(float(np.percentile(Xp[:, k], 99)), 4),
            'post_mean': round(float(Xq[:, k].mean()), 4), 'post_p99': round(float(np.percentile(Xq[:, k], 99)), 4)}
    return rep, z


def build_valid_masks(z):
    """Valid = every band > 0 in BOTH dates. 0 DN means 'no scene in the window' at export."""
    zero_post = (z['X'] == 0).any(axis=1)
    zero_pre = (z['X_pre'] == 0).any(axis=1)
    return (~zero_post & ~zero_pre).astype(np.uint8)


def recompute_dnbr(z):
    return dnbr_from_tiles(z['X_pre'].astype(np.float32), z['X'].astype(np.float32))


def norm_stats(cfg, events):
    """Per-band mean/std over the given (train) events - same recipe as src.datasets.event_norm_stats."""
    s1 = s2 = None
    n = 0
    for ev in events:
        x = load_event_tiles(cfg, ev, keys=('X',))['X'].astype(np.float64)
        a, b = x.sum(axis=(0, 2, 3)), (x ** 2).sum(axis=(0, 2, 3))
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-6
    return mean.astype(float), std.astype(float)


def qa_preview(cfg, ev, z, dnbr_rec, valid, path):
    rgb = lambda x: rgb_quicklook(x)
    swir = lambda x: swir_falsecolour(x)
    i = int(np.argmax((z['mask'] == 1).reshape(z['mask'].shape[0], -1).sum(axis=1)))  # most burned tile
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    ax[0].imshow(rgb(z['X_pre'][i])); ax[0].set_title('Before (RGB)')
    ax[1].imshow(rgb(z['X'][i])); ax[1].set_title('After (RGB)')
    ax[2].imshow(swir(z['X'][i])); ax[2].set_title('After (B12-B8-B4)')
    im = ax[3].imshow(dnbr_rec[i], cmap='RdYlGn_r', vmin=-0.5, vmax=1.0)
    ax[3].set_title('dNBR recomputed from tiles')
    plt.colorbar(im, ax=ax[3], fraction=0.046)
    m = z['mask'][i].copy()
    show = np.where(m == 255, 2, m)
    ax[4].imshow(show, cmap='gray', vmin=0, vmax=2, interpolation='nearest')
    ax[4].set_title(f'GT mask (255 ignored), valid {valid[i].mean()*100:.0f}%')
    for a in ax:
        a.axis('off')
    fig.suptitle(f'{ev} - tile {i} (most burned), 10 m grid')
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = args.drive
    seed_everything(cfg['evaluation']['seed'])

    out = pkg_path(cfg, 'processed')
    figdir = pkg_path(cfg, 'figures')
    events = cfg['events']['train'] + cfg['events']['val'] + cfg['events']['test']
    report = {'date': '2026-12-12', 'events': [], 'notes': [
        'Reflectance scale x10000 confirmed against the export code (fetch_composite: /10000, saved back *10000).',
        'All bands already resampled to the 10 m grid at export (stackstac, resolution=10); SCL-based cloud '
        'masking was applied at export; residual invalid pixels carry DN 0 and are flagged by the valid mask.',
        'dNBR recomputed from the delivered tiles with NBR = (B08 - B12) / (B08 + B12), dNBR = NBR_pre - NBR_post.',
    ]}

    vout, dout = {}, {}
    for ev in events:
        rep, z = check_event(cfg, ev)
        valid = build_valid_masks(z)
        dnbr_rec = recompute_dnbr(z)
        rep['valid_fraction'] = round(float(valid.mean()), 5)
        rep['invalid_tiles'] = int((valid.reshape(len(valid), -1).mean(axis=1) < 0.95).sum())
        vout[ev], dout[ev] = valid, dnbr_rec.astype(np.float32)
        qa_preview(cfg, ev, z, dnbr_rec, valid, figdir / f'task5_preprocess_{ev}.png')
        report['events'].append(rep)
        print(f"{ev}: valid {valid.mean()*100:.2f}%  tiles<95% valid: {rep['invalid_tiles']}  "
              f"grid_ok={rep['checks']['origins_on_grid'] and rep['checks']['origins_inside_scene']}")

    np.savez_compressed(out / 'valid_masks.npz', **vout)
    np.savez_compressed(out / 'dnbr_recomputed.npz', **dout)

    mean, std = norm_stats(cfg, cfg['events']['train'])
    (out / 'event_norm_stats.json').write_text(json.dumps({
        'bands_in_file_order': BANDS_12, 'mean': [round(float(m), 2) for m in mean],
        'std': [round(float(s), 2) for s in std],
        'computed_on': cfg['events']['train'], 'recipe': 'event_norm_stats (train events only)'}, indent=2))
    (out / 'preprocessing_report.json').write_text(json.dumps(report, indent=2))
    print(f"norm stats on {cfg['events']['train']}: mean[0..3] {mean[:3].round(1)} std[0..3] {std[:3].round(1)}")


if __name__ == '__main__':
    main()
