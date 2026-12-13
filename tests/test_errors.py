"""B9 error analysis (task 5, student 2) on tiny synthetic events: no real data needed.

    python -m pytest tests/test_errors.py -q
"""
import csv
import json

import numpy as np

from src.evaluate import RESULT_FIELDS, segmentation_metrics
from src.segmentation.errors import (FN, FP, IGNORE, TN, TP, agreement, analyse, edge_distance, error_map,
                                     patch_size, run_stats, stitch)


def test_error_map_codes():
    ref = np.array([[0, 0, 1, 1, 255]])
    pred = np.array([[0, 1, 1, 0, 1]])
    assert error_map(pred, ref).tolist() == [[TN, FP, TP, FN, IGNORE]]


def test_stitch_places_tiles_and_fills_gaps():
    t = np.stack([np.full((2, 2), 1), np.full((2, 2), 2)])
    m = stitch(t, np.array([[0, 0], [2, 4]]), 9)
    assert m.shape == (4, 6)
    assert m[0, 0] == 1 and m[3, 5] == 2 and m[0, 5] == 9 and m[3, 0] == 9


def test_edge_distance_and_patch_size():
    ref = np.zeros((7, 7), np.uint8)
    ref[1:6, 1:6] = 1
    ref[0, 6] = 1                               # touches the block only diagonally: its own patch
    d = edge_distance(ref)
    assert d[1, 1] == 1 and d[3, 3] == 3 and d[0, 1] == 1
    s = patch_size(ref)
    assert s[3, 3] == 25 and s[0, 6] == 1 and s[0, 0] == 0


def test_run_stats_on_a_known_case():
    ref = np.zeros((4, 4), np.uint8)
    ref[:2, :2] = 1                             # one burned patch of 4 pixels
    pred = np.zeros_like(ref)
    pred[0, :2] = 1                             # 2 TP (high dNBR row), 2 FN (low dNBR row)
    pred[3, 3] = 1                              # 1 FP far from the burn, unchanged surface
    dnbr = np.zeros((4, 4), np.float32)
    dnbr[0, :2], dnbr[1, :2], dnbr[3, 3] = 0.8, 0.3, 0.05
    zero = np.zeros_like(dnbr)
    s = run_stats(error_map(pred, ref), dnbr, edge_distance(ref), patch_size(ref), zero, zero)
    assert (s['tp'], s['fp'], s['fn']) == (2, 1, 2)
    assert s['recall_dnbr_ge0.66'] == 1.0 and s['recall_dnbr_0.27-0.44'] == 0.0
    assert np.isnan(s['recall_dnbr_lt0.27'])
    assert s['fp_share_dnbr_lt0.10'] == 1.0 and s['recall_patch_lt100px'] == 0.5
    assert s['fn_on_edge'] == 1.0 and s['fp_on_edge'] == 0.0


def test_agreement_counts_shared_errors():
    a = np.array([[FN, FN, FP, TN]])
    b = np.array([[FN, TP, TN, TN]])
    out, count = agreement([a, b])
    assert out['fn_made_by_all_runs'] == 0.5 and out['fp_made_by_one_run'] == 1.0
    assert count.tolist() == [[2, 1, 1, 0]]


def test_analyse_writes_tables_and_figures(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4000, (4, 12, 64, 64), dtype=np.uint16)
    mask = np.zeros((4, 64, 64), np.uint8)
    mask[:, 10:40, 10:40] = 1
    mask[:, 0, :] = 255
    origins = np.array([[0, 0], [0, 128], [64, 0], [64, 128]])          # a gap of one tile in each row
    np.savez(tmp_path / 'ev.npz', X=X, X_pre=X[::-1].copy(), mask=mask, origins=origins,
             dnbr=(mask == 1).astype(np.float16) * 0.5)
    runs = []
    for model, seed in (('unet_scratch', 0), ('unet_simclr', 1)):
        d = tmp_path / f'{model}_seed{seed}_frac1.0'
        d.mkdir()
        pred = np.where(mask == 1, 1, 0).astype(np.uint8)
        pred[:, 30:40, :] = 1 - seed                                    # run 0: false alarms, run 1: misses
        (d / 'summary.json').write_text(json.dumps({
            'model': model, 'seed': seed, 'train_fraction': 1.0, 'threshold': 0.5, 'best_epoch': 2,
            'val_at_threshold': {'iou': 0.9, 'dice': 0.95, 'precision': 0.9, 'recall': 0.9}}))
        (d / 'config.json').write_text(json.dumps({'eval_mask': 'mask_manual'}))
        (d / 'history.csv').write_text('epoch,val_dice\n1,0.5\n2,0.7\n3,0.6\n')
        np.savez(d / 'pred_ev.npz', proba=pred.astype(np.float16), mask=pred, tile=np.arange(4), origins=origins)
        runs.append(d)
    (tmp_path / 'split.json').write_text(json.dumps({'train': ['a'], 'val': ['valev'], 'test': ['ev']}))

    rows, agree = analyse(runs, tmp_path, 'ev', tmp_path / 'out', tmp_path / 'split.json')
    out = tmp_path / 'out'
    for f in ('error_stats_ev.csv', 'error_agreement_ev.json', 'results_t5_unet.csv', 'fig_error_map_ev.png',
              'fig_tiles_ev.png', 'fig_learning_curves.png'):
        assert (out / f).stat().st_size > 0, f
    log = list(csv.DictReader((out / 'results_t5_unet.csv').read_text().splitlines()))
    assert list(log[0]) == RESULT_FIELDS and len(log) == 4
    assert {r['split'] for r in log} == {'valev (val)', 'ev (test)'}
    test_rows = [r for r in log if r['split'] == 'ev (test)']
    pred0 = np.load(runs[0] / 'pred_ev.npz')['mask']
    assert float(test_rows[0]['iou']) == round(segmentation_metrics(pred0, mask)['iou'], 4)
    assert len(rows) == 2 and agree['runs'] == 2
    assert rows[0]['fn'] == 0 and rows[1]['fp'] == 0
