"""B9: where the U-Net makes its errors on one event (task 5, student 2).

Reads <event>.npz (post and pre tiles, reference mask, dNBR, tile origins) and the pred_<event>.npz that
src.segmentation.predict wrote in each run folder. The event is NOT predicted again and nothing is tuned here.

    python -m src.segmentation.errors --runs RUNS/main/unet_* --event_dir EVENT_DIR \
        --event event_D_jijel_2026 --out RUNS/main/error_analysis_D

Writes in --out:
  error_stats_<event>.csv        one row per run: TP / FP / FN pixels, recall by dNBR class and by burned-patch
                                 size, share of misses and false alarms on the burn edge, false alarms by dNBR,
                                 median NBR before and after the fire for each outcome
  error_agreement_<event>.json   how many of the main runs (100 % of the training tiles) make the same error
  results_t5_unet.csv            one validation row and one <event> row per run, in the team results schema
                                 (src.evaluate.RESULT_FIELDS, the schema of the task 2 dNBR and Random Forest rows)
  fig_error_map_<event>.png      whole event: errors of the median main run, and how many main runs err per pixel
  fig_tiles_<event>.png          three tiles of the median main run (typical, most missed, most false alarms)
  fig_learning_curves.png        validation Dice per epoch of the main runs

The stitched maps put each tile back at its origin in the event box; boxes not kept as tiles stay unscored.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from ..bands import BANDS_12
from ..evaluate import git_commit, log_result, segmentation_metrics

TN, TP, FP, FN, IGNORE = 0, 1, 2, 3, 255
I8, I12, I4 = BANDS_12.index('B08'), BANDS_12.index('B12'), BANDS_12.index('B04')
DNBR_EDGES, DNBR_NAMES = [0.27, 0.44, 0.66], ['lt0.27', '0.27-0.44', '0.44-0.66', 'ge0.66']    # USGS classes
FP_EDGES, FP_NAMES = [0.10, 0.27], ['lt0.10', '0.10-0.27', 'ge0.27']
SIZE_EDGES, SIZE_NAMES = [100, 1000, 10000], ['lt100px', '100-1000px', '1000-10000px', 'ge10000px']
METHOD = {'unet_scratch': 'U-Net scratch (post only)', 'unet_imagenet': 'U-Net ImageNet (post only)',
          'unet_simclr': 'U-Net SimCLR (post only)'}
NOTE = 'fixed event split; threshold chosen on val; scored on hand-checked mask; T5 code not in git yet'
VARIANT_COLOR = {'unet_scratch': '#257de0', 'unet_imagenet': '#f47230', 'unet_simclr': '#00b894'}
ERROR_COLORS = [('true negative', '#ffffff'), ('true positive', '#5c5c5c'), ('false alarm (FP)', '#f2a600'),
                ('missed burn (FN)', '#6a4ce2'), ('not scored', '#e3e3e3')]


def error_map(pred, ref):
    """TN / TP / FP / FN per pixel; IGNORE where the reference is 255."""
    e = np.full(ref.shape, IGNORE, np.uint8)
    ok, p, m = ref != 255, pred == 1, ref == 1
    e[ok & ~p & ~m], e[ok & p & m], e[ok & p & ~m], e[ok & ~p & m] = TN, TP, FP, FN
    return e


def stitch(tiles, origins, fill):
    """Tiles (n, s, s) back into the event box at their (row, col) origins; the rest is `fill`."""
    s = tiles.shape[-1]
    out = np.full((origins[:, 0].max() + s, origins[:, 1].max() + s), fill, tiles.dtype)
    for t, (r, c) in zip(tiles, origins):
        out[r:r + s, c:c + s] = t
    return out


def nbr(x):
    """Normalised burn ratio (B08 - B12) / (B08 + B12) of DN tiles (..., 12, H, W)."""
    b8, b12 = x[..., I8, :, :].astype(np.float32), x[..., I12, :, :].astype(np.float32)
    return (b8 - b12) / np.maximum(b8 + b12, 1)


def edge_distance(ref):
    """Distance in pixels to the nearest pixel of the other class (burned vs not); 1 = on the burn edge."""
    burned = ref == 1
    return np.where(burned, ndi.distance_transform_edt(burned), ndi.distance_transform_edt(~burned))


def patch_size(ref):
    """Size in pixels of the burned patch (4-connected) each burned pixel belongs to; 0 elsewhere."""
    lab, _ = ndi.label(ref == 1)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return sizes[lab]


def _rate(num, den):
    return float(num) / float(den) if den else float('nan')


def run_stats(err, dnbr, edge, psize, nbr_post, nbr_pre, edge_px=2):
    """Error figures of one run; every input is a map of the same event box."""
    tp, fp, fn, tn = err == TP, err == FP, err == FN, err == TN
    burned, near = tp | fn, edge <= edge_px
    s = {'tp': int(tp.sum()), 'fp': int(fp.sum()), 'fn': int(fn.sum()),
         'burned_on_edge': _rate((burned & near).sum(), burned.sum()),
         'fn_on_edge': _rate((fn & near).sum(), fn.sum()),
         'unburned_on_edge': _rate((tn | fp)[near].sum(), (tn | fp).sum()),
         'fp_on_edge': _rate((fp & near).sum(), fp.sum())}
    for prefix, cls, names in (('dnbr', np.digitize(dnbr, DNBR_EDGES), DNBR_NAMES),
                               ('patch', np.digitize(psize, SIZE_EDGES), SIZE_NAMES)):
        for k, name in enumerate(names):
            b = burned & (cls == k)
            s[f'burned_share_{prefix}_{name}'] = _rate(b.sum(), burned.sum())
            s[f'recall_{prefix}_{name}'] = _rate((tp & b).sum(), b.sum())
    cls = np.digitize(dnbr, FP_EDGES)
    for k, name in enumerate(FP_NAMES):
        s[f'fp_share_dnbr_{name}'] = _rate((fp & (cls == k)).sum(), fp.sum())
    for name, m in (('tp', tp), ('fn', fn), ('fp', fp), ('tn', tn)):
        for when, v in (('post', nbr_post), ('pre', nbr_pre)):
            s[f'nbr_{when}_median_{name}'] = float(np.nanmedian(v[m])) if m.any() else float('nan')
    return s


def agreement(errs):
    """Stitched error maps of several runs -> how often their errors coincide, and the per-pixel error count."""
    n = len(errs)
    out, count = {'runs': n}, np.zeros(errs[0].shape, np.int16)
    for name, code in (('fn', FN), ('fp', FP)):
        k = sum((e == code).astype(np.int16) for e in errs)
        count += k
        out[f'{name}_pixels_any_run'] = int((k > 0).sum())
        out[f'{name}_made_by_all_runs'] = _rate((k == n).sum(), (k > 0).sum())
        out[f'{name}_made_by_most_runs'] = _rate((k > n / 2).sum(), (k > 0).sum())
        out[f'{name}_made_by_one_run'] = _rate((k == 1).sum(), (k > 0).sum())
    return out, count


def _load_run(run, event):
    s = json.loads((run / 'summary.json').read_text())
    return {'name': run.name, 'dir': run, 'model': s['model'], 'seed': s['seed'], 'frac': float(s['train_fraction']),
            'threshold': s['threshold'], 'summary': s, 'config': json.loads((run / 'config.json').read_text()),
            'pred_path': run / f'pred_{event}.npz'}


def analyse(run_dirs, event_dir, event, out, split_json=None, edge_px=2):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(event_dir) / f'{event}.npz')
    org = z['origins']
    runs = [_load_run(Path(r), event) for r in run_dirs]
    key = runs[0]['config'].get('eval_mask', 'mask')
    ref_t = z[key] if key in z.files else z['mask']
    ref = stitch(ref_t, org, IGNORE)
    dnbr = stitch(z['dnbr'].astype(np.float32), org, np.float32(np.nan))
    nbr_post, nbr_pre = stitch(nbr(z['X']), org, np.float32(np.nan)), stitch(nbr(z['X_pre']), org, np.float32(np.nan))
    edge, psize = edge_distance(ref), patch_size(ref)

    rows, err_tiles = [], {}
    for r in runs:
        p = np.load(r['pred_path'])
        if not np.array_equal(p['origins'], org):
            raise ValueError(f"{r['pred_path']} does not hold the tiles of {event}")
        r['metrics'] = segmentation_metrics(p['mask'], ref_t)
        e = error_map(p['mask'], ref_t)
        if r['frac'] == 1.0:
            err_tiles[r['name']] = e
        rows.append({'run': r['name'], 'model': r['model'], 'train_fraction': r['frac'], 'seed': r['seed'],
                     'threshold': r['threshold'], **r['metrics'],
                     **run_stats(stitch(e, org, IGNORE), dnbr, edge, psize, nbr_post, nbr_pre, edge_px)})
    with open(out / f'error_stats_{event}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    main = [r for r in runs if r['name'] in err_tiles] or runs
    for r in main:
        err_tiles.setdefault(r['name'], error_map(np.load(r['pred_path'])['mask'], ref_t))
    agree, count = agreement([stitch(err_tiles[r['name']], org, IGNORE) for r in main])
    meta = Path(event_dir) / f'{event}.json'
    agree.update({'event': event, 'main_runs': [r['name'] for r in main], 'edge_px': edge_px,
                  'res_m': json.loads(meta.read_text())['georef']['res_m'] if meta.exists() else None})
    (out / f'error_agreement_{event}.json').write_text(json.dumps(agree, indent=2))

    split = json.loads(Path(split_json).read_text()) if split_json and Path(split_json).exists() else {}
    role = next((k for k in ('test', 'val', 'train') if event in split.get(k, [])), 'event')
    log = out / 'results_t5_unet.csv'
    log.unlink(missing_ok=True)
    for r in runs:
        base = {'task': 'T5', 'method': METHOD.get(r['model'], r['model']), 'budget': r['frac'], 'seed': r['seed'],
                'commit': git_commit(), 'note': NOTE}
        if split.get('val'):
            log_result(log, **base, split=f"{split['val'][0]} (val)", **r['summary']['val_at_threshold'])
        log_result(log, **base, split=f'{event} ({role})', **r['metrics'])

    median = sorted(main, key=lambda r: r['metrics']['iou'])[len(main) // 2]
    figures(out, event, z, org, ref, median, err_tiles[median['name']], count, len(main), main)
    return rows, agree


def _false_colour(x):
    """SWIR false colour (B12, B08, B04) of one DN tile, 2-98 % stretch: burn scars look dark brown."""
    rgb = np.stack([x[I12], x[I8], x[I4]], -1).astype(np.float32)
    lo, hi = np.percentile(rgb, [2, 98], axis=(0, 1))
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1), 0, 1)


def _error_rgb(e):
    lut = np.zeros((256, 3))
    for code, (_, hexc) in zip((TN, TP, FP, FN, IGNORE), ERROR_COLORS):
        lut[code] = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return lut[e]


def _error_legend(fig):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=c, edgecolor='#999999', label=l) for l, c in ERROR_COLORS],
               loc='lower center', ncol=5, frameon=False, fontsize=9)


def figures(out, event, z, org, ref, median, e_tiles, count, n_main, main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tag = f"{median['name']} (median test IoU {median['metrics']['iou']:.3f} of {n_main} main runs)"
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
    ax[0].imshow(_error_rgb(stitch(e_tiles, org, IGNORE)), interpolation='nearest')
    ax[0].set_title(f'{event}: errors of {tag}', fontsize=9)
    c = np.ma.masked_where(ref == IGNORE, count)
    im = ax[1].imshow(c, cmap='Reds', vmin=0, vmax=n_main, interpolation='nearest')
    ax[1].set_title(f'number of main runs (of {n_main}) wrong at each pixel', fontsize=9)
    fig.colorbar(im, ax=ax[1], shrink=0.7)
    for a in ax:
        a.set_xticks([]), a.set_yticks([])
    _error_legend(fig)
    fig.savefig(out / f'fig_error_map_{event}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    proba = np.load(median['pred_path'])['proba'].astype(np.float32)
    tp, fp, fn = [(e_tiles == k).sum((1, 2)) for k in (TP, FP, FN)]
    iou = tp / np.maximum(tp + fp + fn, 1)
    cand = np.where(tp + fn >= 200)[0]
    cand = cand if len(cand) else np.arange(len(e_tiles))
    picks = [int(cand[np.argmin(abs(iou[cand] - median['metrics']['iou']))])]
    for score in (fn, fp):
        order = [int(i) for i in np.argsort(-score) if int(i) not in picks]
        picks.append(order[0] if order else picks[0])
    labels = ['typical tile', 'most missed burn', 'most false alarms']
    cols = ['post-fire SWIR false colour', 'pre-fire SWIR false colour', 'dNBR (reference)', 'U-Net probability',
            'errors']
    fig, ax = plt.subplots(3, 5, figsize=(14, 9))
    for i, (t, lab) in enumerate(zip(picks, labels)):
        ax[i, 0].imshow(_false_colour(z['X'][t]))
        ax[i, 1].imshow(_false_colour(z['X_pre'][t]))
        ax[i, 2].imshow(z['dnbr'][t].astype(np.float32), cmap='RdYlGn_r', vmin=-0.5, vmax=1.0)
        ax[i, 3].imshow(proba[t], cmap='Greys', vmin=0, vmax=1)
        ax[i, 4].imshow(_error_rgb(e_tiles[t]), interpolation='nearest')
        ax[i, 0].set_ylabel(f'{lab}\ntile {t} at {tuple(int(v) for v in org[t])}', fontsize=9)
        ax[i, 4].set_title(f'errors: TP {tp[t]}  FP {fp[t]}  FN {fn[t]}  IoU {iou[t]:.2f}', fontsize=8)
        for j in range(5):
            ax[i, j].set_xticks([]), ax[i, j].set_yticks([])
            if i == 0 and j < 4:
                ax[i, j].set_title(cols[j], fontsize=9)
    fig.suptitle(f'{event}, {tag}, threshold {median["threshold"]}', fontsize=10)
    _error_legend(fig)
    fig.savefig(out / f'fig_tiles_{event}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, a = plt.subplots(figsize=(8, 4.5))
    for r in main:
        h = list(csv.DictReader((r['dir'] / 'history.csv').read_text().splitlines()))
        ep, d = [int(x['epoch']) for x in h], [float(x['val_dice']) for x in h]
        col = VARIANT_COLOR.get(r['model'], '#666666')
        a.plot(ep, d, color=col, lw=1.2, alpha=0.9)
        b = r['summary']['best_epoch']
        a.plot([b], [d[ep.index(b)]], 'o', color=col, ms=5, mec='white', mew=1)
    for m, col in VARIANT_COLOR.items():
        a.plot([], [], color=col, lw=2, label=m)
    a.legend(frameon=False, fontsize=9, loc='lower right')
    a.set_xlabel('epoch')
    a.set_ylabel('validation Dice at 0.5')
    a.set_title('Main runs (100 % of the training tiles): validation Dice per epoch; dot = best epoch kept', fontsize=9)
    a.spines[['top', 'right']].set_visible(False)
    a.grid(axis='y', color='#e6e6e6', lw=0.8)
    a.set_axisbelow(True)
    fig.savefig(out / 'fig_learning_curves.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='run folders with summary.json and pred_<event>.npz')
    ap.add_argument('--event_dir', required=True)
    ap.add_argument('--event', required=True, help='e.g. event_D_jijel_2026')
    ap.add_argument('--out', required=True, help='folder for the tables and figures')
    ap.add_argument('--split_json', default='splits/events_split.json')
    a = ap.parse_args()
    runs = sorted(r for r in a.runs if (Path(r) / f'pred_{a.event}.npz').exists())
    rows, agree = analyse(runs, a.event_dir, a.event, a.out, a.split_json)
    print(len(rows), 'runs analysed;', json.dumps(agree))


if __name__ == '__main__':
    main()
