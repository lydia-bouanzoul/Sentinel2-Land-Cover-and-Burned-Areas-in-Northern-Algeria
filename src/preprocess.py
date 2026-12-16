"""A2 - Image preprocessing and alignment for Task 5 (student 1).

The fire-event tiles were already exported to a common grid by Task 1 (Level-2A median composites,
12 bands, 10 m, 64x64 tiles). This module does NOT re-download anything; it

  1. verifies, per event, that the delivered arrays are internally consistent (shapes, dtypes,
     tile grid vs full scene when the full-scene archive is present, georef block, reflectance
     scaling from metadata),
  2. builds the valid-pixel masks: a pixel is invalid when ANY band of the pre OR post tile is 0
     (the export wrote 0 where every scene in the window was cloudy/absent),
  3. recomputes dNBR from the delivered tiles (the arrays a model will actually see),
  4. writes the train-event normalisation statistics (same recipe as the team's `event_norm_stats`),
  5. writes QA previews (RGB before/after, SWIR false colour, recomputed dNBR) and a preprocessing
     report with per-band summaries.

It works on a synthetic project built by `src.evaluation.synthetic` or a local copy of the Drive
`algeria_processed` folder. A missing full-scene archive, missing
stored dNBR or missing pre-fire bands are reported and handled (recomputed / skipped), never a crash.

Outputs:
    data/processed/valid_masks.npz          <event>: uint8 (n, 64, 64), 1 = valid, 0 = invalid
    data/processed/dnbr_recomputed.npz      <event>: float32 (n, 64, 64)
    data/processed/event_norm_stats.json    per-band mean/std (12 bands, train events only)
    data/processed/preprocessing_report.json
    figures/task5_preprocess_<event>.png

Run:  python -m src.preprocess
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from .bands import BANDS_12
from .masks import DNBR_BURNED
from .task5_common import (REF_SCALE, all_events, assemble_full, build_valid_masks, event_path,
                            is_synthetic, load_event_meta, load_split, norm_stats, recompute_dnbr,
                            rgb_quicklook, seed_everything, swir_falsecolour)

DEFAULT_ROOT = Path('task5_part1')


def check_event(event_dir, ev, data_meta_dir=None):
    """Alignment and consistency checks for one event; returns (report dict, loaded arrays)."""
    path = event_path(event_dir, ev)
    if not path.exists():
        raise FileNotFoundError(f'event file not found: {path}')
    z = dict(np.load(path))
    meta = load_event_meta(event_dir, ev, data_meta_dir)
    rep = {'event': ev, 'synthetic': is_synthetic(meta), 'checks': {}, 'band_summary': {},
           'notes': []}

    if 'X' not in z:
        raise ValueError(f'{path}: no X (post-fire tiles)')
    n, bands, h, w = z['X'].shape
    pre_shape = z['X_pre'].shape if 'X_pre' in z else None
    mask_shape = z['mask'].shape if 'mask' in z else None
    rep['checks']['tile_shape'] = f'X {z["X"].shape} X_pre {pre_shape} mask {mask_shape}'
    rep['checks']['bands'] = f'{bands} in X; metadata {len(meta.get("bands", []))}; order matches BANDS_12: ' \
                             f'{list(meta.get("bands", BANDS_12)) == BANDS_12}'
    rep['checks']['dtypes'] = (f'X {z["X"].dtype}, X_pre {z["X_pre"].dtype if "X_pre" in z else "absent"}, '
                              f'mask {z["mask"].dtype if "mask" in z else "absent"}, '
                              f'dnbr {z["dnbr"].dtype if "dnbr" in z else "absent"}')
    rep['checks']['mask_values'] = sorted(int(v) for v in np.unique(z['mask'])) if 'mask' in z else []
    rep['checks']['mask_values_ok'] = set(rep['checks']['mask_values']).issubset({0, 1, 255})
    rep['checks']['n_tiles'] = n
    rep['checks']['n_tiles_matches_meta'] = bool(meta.get('n_tiles', n) == n)

    if 'origins' in z:
        org = z['origins']
        rep['checks']['origins_on_grid'] = bool((org % h == 0).all())
        rep['checks']['origins_unique'] = bool(len({(int(a), int(b)) for a, b in org}) == len(org))
    else:
        org = None
        rep['notes'].append('no origins array: full-scene comparisons and manifest refs use the tile index')

    full_path = Path(event_dir) / f'{ev}_full.npz'
    if full_path.exists():
        full = np.load(full_path)
        if 'post' in full.files and org is not None:
            post = full['post']
            post_is_dn = float(np.nanmax(post)) > 50
            H, W = post.shape[-2:]
            rep['checks']['full_scene_shape'] = f'{H}x{W}'
            idx = np.arange(len(org))
            rng = np.random.default_rng(0)
            idx = rng.choice(len(org), min(40, len(org)), replace=False)
            d_post = []
            for i in idx:
                r, c = int(org[i, 0]), int(org[i, 1])
                x = z['X'][i].astype(np.float32)
                if not post_is_dn:
                    x = x / REF_SCALE
                d_post.append(np.abs(x - post[:, r:r + h, c:c + w]).max())
            rep['checks']['post_tile_vs_full_maxdiff_p95'] = round(float(np.percentile(d_post, 95)), 5)
        if 'dnbr' in full.files and org is not None:
            full_d = full['dnbr']
            H, W = full_d.shape[-2:]
            if 'dnbr' in z:
                d_dnbr = [np.abs(z['dnbr'][i].astype(np.float32) -
                                 full_d[int(org[i, 0]):int(org[i, 0]) + h,
                                         int(org[i, 1]):int(org[i, 1]) + w].astype(np.float32)).max()
                          for i in range(len(org))]
                rep['checks']['dnbr_tile_vs_full_maxdiff_p95'] = round(float(np.percentile(d_dnbr, 95)), 5)
    else:
        rep['notes'].append('no <event>_full.npz: full-scene comparisons skipped (not an error)')

    g = meta.get('georef', {}) or {}
    rep['checks']['georef'] = f'{g.get("crs", "?")} @ {g.get("res_m", "?")} m, transform {g.get("transform", "?")}'

    Xp = z['X_pre'].astype(np.float32) / REF_SCALE if 'X_pre' in z else None
    Xq = z['X'].astype(np.float32) / REF_SCALE
    for k, b in enumerate(BANDS_12[:bands]):
        rep['band_summary'][b] = {
            'pre_mean': round(float(Xp[:, k].mean()), 4) if Xp is not None else None,
            'pre_p99': round(float(np.percentile(Xp[:, k], 99)), 4) if Xp is not None else None,
            'post_mean': round(float(Xq[:, k].mean()), 4),
            'post_p99': round(float(np.percentile(Xq[:, k], 99)), 4)}
    rep['valid_fraction'] = round(float(build_valid_masks(z).mean()), 5)
    rep['invalid_tiles'] = int((build_valid_masks(z).reshape(len(z['X']), -1).mean(axis=1) < 0.95).sum())
    return rep, z


def qa_preview(ev, z, dnbr_rec, valid, path):
    """Five panels for the most burned tile: before/after RGB, SWIR false colour, dNBR, GT."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if 'mask' not in z:
        return False
    burned = (z['mask'] == 1).reshape(len(z['mask']), -1).sum(axis=1)
    i = int(np.argmax(burned))
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    ax[0].imshow(rgb_quicklook(z['X_pre'][i]) if 'X_pre' in z else rgb_quicklook(z['X'][i]))
    ax[0].set_title('Before (RGB)' if 'X_pre' in z else 'Post (RGB; no pre)')
    ax[1].imshow(rgb_quicklook(z['X'][i])); ax[1].set_title('After (RGB)')
    ax[2].imshow(swir_falsecolour(z['X'][i])); ax[2].set_title('After (B12-B8-B4)')
    im = ax[3].imshow(dnbr_rec[i] if dnbr_rec is not None else np.zeros_like(z['X'][i, 0]),
                      cmap='RdYlGn_r', vmin=-0.5, vmax=1.0)
    ax[3].set_title('dNBR recomputed from tiles' if dnbr_rec is not None else 'dNBR unavailable')
    plt.colorbar(im, ax=ax[3], fraction=0.046)
    show = np.where(z['mask'][i] == 255, 2, z['mask'][i])
    ax[4].imshow(show, cmap='gray', vmin=0, vmax=2, interpolation='nearest')
    ax[4].set_title(f'GT mask (255 ignored), valid {valid[i].mean() * 100:.0f}%')
    for a in ax:
        a.axis('off')
    fig.suptitle(f'{ev} - tile {i} (most burned), 10 m grid')
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles')
    ap.add_argument('--data_meta', default=None, help='folder with <event>.json (default: the event folder)')
    ap.add_argument('--splits', default=None, help='split file (default: task5_part1/splits/events_split.json)')
    ap.add_argument('--events', nargs='+', default=None, help='restrict to these events (default: the split)')
    ap.add_argument('--out', default=str(DEFAULT_ROOT / 'data' / 'processed'), help='output folder')
    ap.add_argument('--fig_dir', default=str(DEFAULT_ROOT / 'figures'), help='QA preview folder')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    event_dir = Path(a.event_dir)
    if not event_dir.exists():
        raise SystemExit(f'event folder not found: {event_dir}\nProvide a local full event archive '
                         'folder with --event_dir. To generate an isolated synthetic fixture, run '
                         'python scripts/make_synthetic_event.py --all and pass its events folder.')
    data_meta = Path(a.data_meta) if a.data_meta else event_dir
    split_path = a.splits or str(DEFAULT_ROOT / 'splits' / 'events_split.json')
    splits = load_split(split_path) if Path(split_path).exists() else {}
    events = a.events or (all_events(splits) if splits else None)
    seed_everything(a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {'date': datetime.date.today().isoformat(), 'events': [], 'notes': [
        'Reflectance scale x10000; all bands on the 10 m grid; SCL masking applied at export.',
        'dNBR recomputed with NBR = (B08 - B12) / (B08 + B12), dNBR = NBR_pre - NBR_post.',
        'A missing <event>_full.npz or stored dnbr is handled by re-computing / skipping the check.']}
    vout, dout = {}, {}
    for ev in events:
        rep, z = check_event(event_dir, ev, data_meta)
        valid = build_valid_masks(z)
        dnbr_rec = recompute_dnbr(z) if 'X_pre' in z else None
        if dnbr_rec is None:
            rep['notes'].append('no X_pre: dNBR not recomputed (the dNBR baseline needs both dates)')
        rep['valid_fraction'] = round(float(valid.mean()), 5)
        rep['invalid_tiles'] = int((valid.reshape(len(valid), -1).mean(axis=1) < 0.95).sum())
        vout[ev] = valid
        if dnbr_rec is not None:
            dout[ev] = dnbr_rec.astype(np.float32)
        qa_preview(ev, z, dnbr_rec, valid, Path(a.fig_dir) / f'task5_preprocess_{ev}.png')
        report['events'].append(rep)
        print(f'{ev}: valid {valid.mean() * 100:.2f}%  tiles<95% valid: {rep["invalid_tiles"]}  '
              f'dnbr={"yes" if dnbr_rec is not None else "no"}')

    np.savez_compressed(out / 'valid_masks.npz', **vout)
    if dout:
        np.savez_compressed(out / 'dnbr_recomputed.npz', **dout)
    train = [e for e in splits.get('train', []) if event_path(event_dir, e).exists()]
    if not train:
        train = list(vout)
        report['notes'].append('no train split found: normalisation statistics computed on all events')
    mean, std = norm_stats(event_dir, train)
    (out / 'event_norm_stats.json').write_text(json.dumps({
        'bands_in_file_order': BANDS_12, 'mean': [round(float(m), 2) for m in mean],
        'std': [round(float(s), 2) for s in std], 'computed_on': train,
        'recipe': 'event_norm_stats (train events only)'}, indent=2))
    (out / 'preprocessing_report.json').write_text(json.dumps(report, indent=2))
    print(f'norm stats on {train}: mean[0..3] {mean[:3].round(1)} std[0..3] {std[:3].round(1)}')
    print(f'valid_masks.npz, dnbr_recomputed.npz, event_norm_stats.json, preprocessing_report.json -> {out}')


if __name__ == '__main__':
    main()
