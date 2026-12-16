"""Task 5 part 1 checks on synthetic events: no real data, no Drive, no internet.

    python -m pytest tests/test_task5_part1.py -q

Covers every Part 1 component: A1 inventory, A2 preprocessing, A3 mask audit, A4 manifest, A5 dNBR,
A6 pixel RF, A7 evaluator (library and command line), A8 comparison, A9 demo application and Tkinter
GUI, plus the shared mask/metric helpers and the regression fixes of the faulty branch.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.bands import BANDS_12
from src.demo_predict import BurnDemo, find_checkpoint, find_rf_model, predict_tile, self_test
from src.evaluation.baselines import (dnbr_tiles, event_offset, pixel_features, stored_offset,
                                      train_pixel_rf, write_dnbr_preds, write_rf_preds)
from src.evaluation.evaluator import (Event, choose_threshold, evaluate_methods, tile_bootstrap_ci,
                                      counts_to_metrics, FIELDS, _pred_at)
from src.evaluation.metrics import (burned_area_ha, confusion_counts, metrics_from_counts,
                                    segmentation_metrics)
from src.evaluation.synthetic import build_synthetic_event, write_mini_config, write_synthetic_project
from src.masks import correct_mask, nbr
from src.resnet_stub import load_unet
from src.segmentation.predict import Segmenter
from src.segmentation.train import train as train_unet
from src.task5_common import build_valid_masks, burned_area_ha as _ha_common, recompute_dnbr

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


@pytest.fixture(scope='module')
def proj(tmp_path_factory):
    """A whole synthetic project: 4 events, A1-A4 artifacts, one trained checkpoint, one RF model."""
    root = tmp_path_factory.mktemp('t5part1')
    processed = root / 'data' / 'processed'
    info = write_synthetic_project(processed, tiles=8, seed=0)
    info['root'] = str(root)
    info['processed'] = str(processed)
    info['figures'] = str(root / 'figures')
    info['results'] = str(root / 'results')
    # A1-A4 on the synthetic events, through the real command-line entry points.
    from src import inventory, preprocess, mask_audit, make_manifest
    inventory.main(['--event_dir', info['event_dir'], '--data_meta', info['data_meta'],
                    '--splits', info['splits'], '--out', str(root), '--repo_files', str(processed)])
    preprocess.main(['--event_dir', info['event_dir'], '--data_meta', info['data_meta'],
                     '--splits', info['splits'], '--out', str(processed),
                     '--fig_dir', info['figures']])
    mask_audit.main(['--event_dir', info['event_dir'], '--data_meta', info['data_meta'],
                     '--splits', info['splits'], '--out', info['results'], '--fig_dir', info['figures']])
    make_manifest.main(['--event_dir', info['event_dir'], '--data_meta', info['data_meta'],
                        '--splits', info['splits'], '--out', str(processed)])
    # A small U-Net checkpoint and a pixel RF model.
    cfg = json.loads(Path(write_mini_config(root / 'configs' / 'mini_unet.json', epochs=1)).read_text())
    from src.datasets import BurnedAreaDataset
    train_ds = BurnedAreaDataset(info['event_dir'], info['splits'], 'train', augment=True)
    val_ds = BurnedAreaDataset(info['event_dir'], info['splits'], 'val',
                               norm=(train_ds.mean, train_ds.std))
    info['run_dir'] = str(root / 'runs' / 'unet_scratch_seed0_frac1.0')
    train_unet(cfg, 'unet_scratch', train_ds, val_ds, info['run_dir'])
    info['checkpoint'] = str(Path(info['run_dir']) / 'best.pt')
    info['rf_model'] = str(root / 'models' / 'pixel_rf.joblib')
    train_pixel_rf(info['event_dir'], json.loads(Path(info['splits']).read_text())['train'],
                   info['rf_model'], n_estimators=10, max_pixels=50_000)
    return info


# ------------------------------------------------------------------ A1 inventory
def test_inventory_cli_writes_every_output(proj):
    for name in ('data_inventory.csv', 'event_list.csv', 'DATA_GAPS.md'):
        assert (Path(proj['root']) / name).exists(), name
    rows = list(csv.DictReader(open(Path(proj['root']) / 'data_inventory.csv')))
    assert rows and all('status' in r for r in rows)
    assert any(r['event'] == 'event_D_jijel_2026' for r in rows)
    evs = list(csv.DictReader(open(Path(proj['root']) / 'event_list.csv')))
    assert len(evs) == 4 and evs[0]['synthetic'] in ('True', 'False', 'true', 'false', '')


def test_inventory_survives_missing_optional_metadata(tmp_path):
    """The faulty branch crashed with KeyError: 'burned_area_ha_box' when a field was absent."""
    from src.evaluation.synthetic import build_synthetic_event
    from src.inventory import event_rows, inventory_rows
    ev = tmp_path / 'events'
    dm = tmp_path / 'meta'
    build_synthetic_event(ev, dm, 'event_A_Tizi_Ouzou_2021', n_tiles=4, seed=1)
    (dm / 'event_A_Tizi_Ouzou_2021.json').unlink()
    (ev / 'event_A_Tizi_Ouzou_2021.json').unlink()
    rows = event_rows(ev, dm, ['event_A_Tizi_Ouzou_2021'])
    assert rows[0]['burned_area_ha_box'] == '' and rows[0]['n_tiles'] == ''
    inv = inventory_rows(ev, dm, ['event_A_Tizi_Ouzou_2021'], None)
    assert inv and all(r['status'] for r in inv)


# ------------------------------------------------------------------ A2 preprocess
def test_preprocess_outputs_and_consistency(proj):
    processed = Path(proj['processed'])
    for name in ('valid_masks.npz', 'dnbr_recomputed.npz', 'event_norm_stats.json',
                 'preprocessing_report.json', 'manifest.csv'):
        assert (processed / name).exists(), name
    v = np.load(processed / 'valid_masks.npz')
    assert set(v.files) == {'event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023',
                            'event_C_Eltarf_2022', 'event_D_jijel_2026'}
    stats = json.loads((processed / 'event_norm_stats.json').read_text())
    assert len(stats['mean']) == len(stats['std']) == 12
    report = json.loads((processed / 'preprocessing_report.json').read_text())
    assert len(report['events']) == 4
    assert (Path(proj['figures']) / 'task5_preprocess_event_D_jijel_2026.png').exists()


def test_preprocess_handles_missing_full_archive(tmp_path):
    """A missing <event>_full.npz is reported, not a crash (the faulty branch required the Drive)."""
    from src.evaluation.synthetic import build_synthetic_event
    from src.preprocess import check_event
    ev, dm = tmp_path / 'events', tmp_path / 'meta'
    build_synthetic_event(ev, dm, 'event_C_Eltarf_2022', n_tiles=4, seed=2)
    (ev / 'event_C_Eltarf_2022_full.npz').unlink()
    rep, z = check_event(ev, 'event_C_Eltarf_2022', dm)
    assert rep['valid_fraction'] > 0.9
    assert any('full' in n for n in rep['notes'])


# ------------------------------------------------------------------ A3 mask audit
def test_mask_audit_outputs_and_provenance(proj):
    res = Path(proj['results'])
    for name in ('task5_label_sources.csv', 'task5_mask_audit.csv', 'task5_review_priority.csv'):
        assert (res / name).exists(), name
    audits = list(csv.DictReader(open(res / 'task5_mask_audit.csv')))
    assert len(audits) == 4
    for r in audits:
        assert r['synthetic']
        assert float(r['dnbr_stored_vs_recomputed_corr']) > 0.99
        assert abs(float(r['dnbr_stored_vs_recomputed_slope']) - 1.0) < 0.05
    prio = list(csv.DictReader(open(res / 'task5_review_priority.csv')))
    assert prio and all(r['split'] in ('test', 'val') for r in prio)
    assert (Path(proj['figures']) / 'task5_qc_montage.png').exists()


def test_mask_audit_regression_ignores_underflowed_uint16():
    """`nbr` on uint16 arrays used to underflow and give ratios around +-26."""
    b08 = np.array([550], np.uint16)
    b12 = np.array([1900], np.uint16)
    assert -0.56 < float(nbr(b08, b12)[0]) < -0.54


# ------------------------------------------------------------------ A4 manifest
def test_manifest_and_leakage_check(proj):
    from src.make_manifest import build_manifest
    processed = Path(proj['processed'])
    checks = json.loads((processed.parent.parent / 'results' / 'task5_leakage_check.json').read_text())
    assert checks['PASS'] is True
    assert checks['unique_tile_ids'] is True
    assert checks['overlapping_tiles_within_event'] == 0
    rows = list(csv.DictReader(open(processed / 'manifest.csv')))
    assert len(rows) == 36
    assert {r['split'] for r in rows} == {'train', 'val', 'test'}
    assert (processed / 'manifest.sha256').exists()
    # the function also works with a split dict and a custom results dir
    splits = json.loads(Path(proj['splits']).read_text())
    rows2, checks2 = build_manifest(proj['event_dir'], proj['data_meta'], splits,
                                    processed, split_path=proj['splits'],
                                    results_dir=processed / 'res2')
    assert checks2['PASS'] and len(rows2) == 36


# ------------------------------------------------------------------ A5/A6 baselines
def test_dnbr_baseline(proj):
    out = Path(proj['root']) / 'baseline_check'
    events = [e for s in ('train', 'val', 'test') for e in json.loads(Path(proj['splits']).read_text())[s]]
    write_dnbr_preds(proj['event_dir'], events, out, proj['data_meta'])
    z = np.load(out / 'preds_dnbr' / 'event_C_Eltarf_2022.npz')
    assert float(z['threshold']) == pytest.approx(0.27)
    assert set(np.unique(z['mask'])).issubset({0, 1, 255})
    rows, _ = evaluate_methods(out, proj['event_dir'], proj['splits'], out / 'metrics.csv', None, bootstrap=0)
    dnbr = [r for r in rows if r['method'] == 'dnbr' and r['level'] == 'event']
    assert dnbr and all(r['threshold'] == 0.27 for r in dnbr)
    assert all(r['iou'] > 0.8 for r in dnbr)


def test_pixel_rf_baseline(proj):
    out = Path(proj['root']) / 'rf_check'
    events = [e for s in ('train', 'val', 'test') for e in json.loads(Path(proj['splits']).read_text())[s]]
    model = train_pixel_rf(proj['event_dir'], json.loads(Path(proj['splits']).read_text())['train'],
                            out / 'rf.joblib', n_estimators=10, max_pixels=50_000)
    assert model['balanced'] is True
    assert len(model['feature_names']) == 16
    write_rf_preds(model, proj['event_dir'], events, out)
    z = np.load(out / 'preds_pixel_rf' / 'event_D_jijel_2026.npz')
    assert z['prob'].dtype == np.float16 and z['prob'].shape == (9, 64, 64)
    rows, _ = evaluate_methods(out, proj['event_dir'], proj['splits'], out / 'metrics.csv', None, bootstrap=0)
    rf = [r for r in rows if r['method'] == 'pixel_rf' and r['level'] == 'pooled' and r['split'] == 'test']
    assert rf and rf[0]['iou'] > 0.6


def test_pixel_feature_count_and_order():
    X = np.arange(2 * 12 * 8 * 8, dtype=np.uint16).reshape(2, 12, 8, 8) * 10
    F = pixel_features(X)
    assert F.shape == (2 * 64, len(BANDS_12) + 4)       # 12 bands + NBR + NDVI + NDWI + NDBI
    assert np.allclose(F[:, 0], X[:, 0].reshape(-1).astype(np.float32))


def test_correct_mask_needs_d_for_add_boxes():
    m = np.zeros((8, 8), np.uint8)
    with pytest.raises(ValueError, match='add_boxes needs'):
        correct_mask(m, add_boxes=[(0, 2, 0, 2)])


# ------------------------------------------------------------------ A7 evaluator
def test_fields_match_the_reference_csv():
    reference = (REPO / 'results' / 'task5_unet_shared_evaluator_metrics.csv').read_text().splitlines()[0]
    assert reference == ','.join(FIELDS)


def test_valid_mask_excludes_255_and_dn0(proj):
    ev = Event(proj['event_dir'], 'event_C_Eltarf_2022')
    zero_post = (ev.X == 0).any(axis=1)
    assert not (ev.valid & zero_post).any()
    zero_pre = (ev.X_pre == 0).any(axis=1)
    assert not (ev.valid & zero_pre).any()
    assert not (ev.valid & (ev.ref == 255)).any()
    assert ev.ref_key == 'mask_manual'


def test_train_event_falls_back_to_the_automatic_mask(proj):
    ev = Event(proj['event_dir'], 'event_A_Tizi_Ouzou_2021')
    assert ev.ref_key == 'mask'


def test_choose_threshold_picks_the_best_grid_value(proj):
    ev = Event(proj['event_dir'], 'event_C_Eltarf_2022')
    z = np.load(Path(proj['event_dir']) / 'event_C_Eltarf_2022.npz')
    pr = [{'kind': 'prob', 'arr': z['mask_manual'].astype(np.float32)}]
    thr, per_event = choose_threshold([ev], pr, [round(t, 2) for t in np.arange(0.10, 0.91, 0.05)])
    assert 0.10 <= thr <= 0.90
    assert per_event[ev.name] >= 0.99


def test_bootstrap_ci_brackets_the_point_estimate(proj):
    ev = Event(proj['event_dir'], 'event_D_jijel_2026')
    z = np.load(Path(proj['event_dir']) / 'event_D_jijel_2026.npz')
    pr = {'kind': 'mask', 'arr': z['mask_manual'], 'fixed_threshold': 0.27}
    c = ev.tile_counts(_pred_at(pr, 0.27))
    ci = tile_bootstrap_ci(c, B=200, seed=0)
    m = counts_to_metrics(c[0].sum(), c[1].sum(), c[2].sum(), c[3].sum())
    assert ci['iou_ci_low'] <= m['iou'] <= ci['iou_ci_high']
    assert ci['dice_ci_low'] <= m['dice'] <= ci['dice_ci_high']


def test_metrics_zero_denominator_convention():
    assert metrics_from_counts(confusion_counts(np.zeros((2, 2)), np.zeros((2, 2))))['iou'] == 1.0
    assert segmentation_metrics(np.ones((2, 2)), np.ones((2, 2)))['dice'] == 1.0


def test_burned_area_counts_only_labelled_pixels():
    m = np.zeros((10, 10), np.uint8)
    m[0:10, 0:5] = 1
    m[0:10, 5:8] = 255
    assert burned_area_ha(m, 10) == pytest.approx(50 * 100 / 1e4)
    assert _ha_common(m, 10) == pytest.approx(50 * 100 / 1e4)


def test_run_evaluation_cli_end_to_end(proj, tmp_path):
    """The full hand-off flow: prediction folder -> python -m src.evaluation.run_evaluation."""
    pred_root, out_csv, out_json = tmp_path / 'preds', tmp_path / 'm.csv', tmp_path / 't.json'
    seg = Segmenter(proj['checkpoint'])
    for e in ('event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022',
              'event_D_jijel_2026'):
        X = np.load(Path(proj['event_dir']) / f'{e}.npz')['X']
        (pred_root / 'preds_unet').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_root / 'preds_unet' / f'{e}.npz',
                            prob=seg.predict(X)['proba'].astype(np.float16))
    write_dnbr_preds(proj['event_dir'], ['event_C_Eltarf_2022', 'event_D_jijel_2026'],
                     pred_root, proj['data_meta'])
    from src.evaluation.run_evaluation import main as run_eval
    run_eval(['--pred_root', str(pred_root), '--event_dir', proj['event_dir'],
              '--splits', proj['splits'], '--out', str(out_csv), '--thresholds', str(out_json),
              '--bootstrap', '50'])
    lines = out_csv.read_text().splitlines()
    assert lines[0] == ','.join(FIELDS)
    body = [l.split(',') for l in lines[1:]]
    unet = [b for b in body if b[0] == 'unet']
    assert {b[1] for b in unet} == {'train', 'val', 'test'}
    assert {b[2] for b in unet} == {'event', 'macro_avg', 'pooled'}
    for b in (x for x in body if x[2] == 'event'):
        assert b[17] and b[18]
    for b in (x for x in body if x[2] != 'event'):
        assert not b[17] and not b[18]
    th = json.loads(out_json.read_text())
    assert 0.10 <= th['unet']['event_C_Eltarf_2022']['threshold'] <= 0.90
    assert th['dnbr']['event_C_Eltarf_2022']['threshold'] == 0.27


def test_evaluator_reports_missing_predictions(proj, tmp_path, capsys):
    from src.evaluation.run_evaluation import main as run_eval
    empty = tmp_path / 'preds'
    empty.mkdir()
    with pytest.raises(SystemExit, match='evaluation failed'):
        run_eval(['--pred_root', str(empty), '--event_dir', proj['event_dir'],
                 '--splits', proj['splits'], '--out', str(tmp_path / 'm.csv'),
                 '--thresholds', str(tmp_path / 't.json')])


def test_evaluator_scores_u_net_folders_only(proj, tmp_path):
    """A fresh clone with only preds_unet_* still produces the shared metrics table."""
    pred_root = tmp_path / 'preds'
    (pred_root / 'preds_unet_scratch_seed0_frac1.0').mkdir(parents=True)
    seg = Segmenter(proj['checkpoint'])
    for e in ('event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022',
              'event_D_jijel_2026'):
        X = np.load(Path(proj['event_dir']) / f'{e}.npz')['X']
        np.savez_compressed(pred_root / 'preds_unet_scratch_seed0_frac1.0' / f'{e}.npz',
                            prob=seg.predict(X)['proba'].astype(np.float16))
    rows, th = evaluate_methods(pred_root, proj['event_dir'], proj['splits'],
                                tmp_path / 'm.csv', tmp_path / 't.json', bootstrap=0)
    assert rows and 'unet_scratch_seed0_frac1.0' in th


# ------------------------------------------------------------------ stub loader and demo
def test_load_unet_matches_segmenter(proj):
    seg = Segmenter(proj['checkpoint'])
    model = load_unet(proj['checkpoint'])
    assert isinstance(model, torch.nn.Module) and not model.training
    z = np.load(Path(proj['event_dir']) / 'event_C_Eltarf_2022.npz')
    x = z['X'][:4]
    x_std = torch.tensor((x.astype(np.float32) - seg.mean[:, 0, 0][:, None, None]) / seg.std[:, 0, 0][:, None, None])
    with torch.no_grad():
        logits = model(x_std)
    assert logits.shape == (4, 1, 64, 64)
    assert np.allclose(torch.sigmoid(logits)[:, 0].numpy(), seg.predict(x)['proba'], atol=1e-4)


def test_load_unet_refuses_a_foreign_file(tmp_path):
    f = tmp_path / 'not_a_checkpoint.pt'
    torch.save({'model': {}}, f)
    with pytest.raises(ValueError):
        load_unet(f)


def test_predict_tile_the_documented_call(proj):
    z = np.load(Path(proj['event_dir']) / 'event_D_jijel_2026.npz')
    out = predict_tile(z['X'][:2], methods=('unet',), checkpoint=proj['checkpoint'], threshold=0.55)
    assert set(out) == {'unet'}
    assert out['unet']['proba'].shape == (2, 64, 64) and out['unet']['mask'].dtype == np.uint8
    assert out['unet']['threshold'] == 0.55


def test_predict_tile_dnbr_and_rf(proj):
    z = np.load(Path(proj['event_dir']) / 'event_D_jijel_2026.npz')
    res = predict_tile(z['X'][0], methods=('dnbr', 'rf'), x_pre=z['X_pre'][0],
                       rf_model=proj['rf_model'], threshold=0.55, offset=0.05)
    assert res['dnbr']['mask'].shape == (64, 64) and res['dnbr']['threshold'] == 0.27
    assert res['rf']['proba'].shape == (64, 64) and res['rf']['mask'].dtype == np.uint8


def test_predict_tile_clear_errors(proj):
    with pytest.raises(ValueError, match='checkpoint'):
        predict_tile(np.zeros((12, 64, 64), np.uint16), methods=('unet',))
    with pytest.raises(ValueError, match='pre-fire'):
        predict_tile(np.zeros((12, 64, 64), np.uint16), methods=('dnbr',), x_pre=None)
    with pytest.raises(ValueError, match='unknown method'):
        predict_tile(np.zeros((12, 64, 64), np.uint16), methods=('magic',))


def test_predict_tile_single_and_batch_shapes_match(proj):
    z = np.load(Path(proj['event_dir']) / 'event_C_Eltarf_2022.npz')
    single = predict_tile(z['X'][0], methods=('unet', 'dnbr', 'rf'), x_pre=z['X_pre'][0],
                          checkpoint=proj['checkpoint'], rf_model=proj['rf_model'], offset=0.05)
    batch = predict_tile(z['X'][:3], methods=('unet', 'dnbr', 'rf'), x_pre=z['X_pre'][:3],
                         checkpoint=proj['checkpoint'], rf_model=proj['rf_model'], offset=0.05)
    for m in ('unet', 'dnbr', 'rf'):
        key = 'score' if m == 'dnbr' else 'proba'
        assert single[m][key].shape == (64, 64)
        assert batch[m][key].shape == (3, 64, 64)
        assert single[m]['mask'].shape == (64, 64)
        assert batch[m]['mask'].shape == (3, 64, 64)


def test_predict_tile_sets_invalid_pixels_to_255(proj):
    z = np.load(Path(proj['event_dir']) / 'event_D_jijel_2026.npz')
    x = z['X'][0].copy()
    x[:, 0, :] = 0
    valid = ~(x == 0).any(axis=0)
    res = predict_tile(x, methods=('dnbr',), x_pre=z['X_pre'][0], offset=0.05, valid=valid)
    assert (res['dnbr']['mask'][0] == 255).all()


def test_self_test_reports_offline_parity(proj):
    out = Path(proj['root']) / 'selftest_preds'
    events = [e for s in ('train', 'val', 'test') for e in json.loads(Path(proj['splits']).read_text())[s]]
    write_dnbr_preds(proj['event_dir'], events, out, proj['data_meta'])
    model = train_pixel_rf(proj['event_dir'], json.loads(Path(proj['splits']).read_text())['train'],
                            out / 'rf.joblib', n_estimators=10, max_pixels=50_000)
    write_rf_preds(model, proj['event_dir'], events, out)
    res = self_test('event_D_jijel_2026', 0, proj['event_dir'], out,
                    proj['checkpoint'], proj['rf_model'])
    assert res['dnbr_agreement_with_offline'] == 1.0
    assert res['pixel_rf_agreement_with_offline'] == 1.0
    assert res['unet_status'] == 'checkpoint loaded'


def test_self_test_without_checkpoint_or_offline_preds(proj, tmp_path):
    """The faulty branch crashed with warnings[0] once a checkpoint was present; this must not."""
    res = self_test('event_D_jijel_2026', 0, proj['event_dir'], tmp_path)
    assert res['dnbr_agreement_with_offline'] == 'offline preds_dnbr not available'
    assert res['unet_status'] in ('checkpoint not supplied', 'checkpoint loaded')


def test_demo_figure_runs(proj, tmp_path):
    out = tmp_path / 'demo.png'
    cmd = [PY, '-m', 'src.demo_predict', '--event_dir', proj['event_dir'],
           '--event', 'event_D_jijel_2026', '--checkpoint', proj['checkpoint'],
           '--rf_model', proj['rf_model'], '--methods', 'unet', 'dnbr', 'rf',
           '--data_meta', proj['data_meta'], '--out', str(out)]
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    assert out.exists() and out.stat().st_size > 20_000


def test_demo_selftest_cli(proj, tmp_path):
    cmd = [PY, '-m', 'src.demo_predict', '--selftest', '--event_dir', proj['event_dir'],
           '--event', 'event_C_Eltarf_2022', '--checkpoint', proj['checkpoint'],
           '--rf_model', proj['rf_model'], '--pred_root', tmp_path]
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    report = json.loads(r.stdout)
    assert report['event'] == 'event_C_Eltarf_2022'
    assert report['unet_status'] == 'checkpoint loaded'


def test_find_checkpoint_and_rf_discovery(proj, tmp_path, monkeypatch):
    assert find_checkpoint() is None or Path(find_checkpoint()).exists()
    assert find_checkpoint(proj['checkpoint']) == proj['checkpoint']
    assert find_rf_model(proj['rf_model']) == proj['rf_model']


# ------------------------------------------------------------------ A8 comparison
def test_compare_runs(proj, tmp_path):
    from src.compare import main as compare_main
    pred_root = tmp_path / 'preds'
    events = [e for s in ('train', 'val', 'test') for e in json.loads(Path(proj['splits']).read_text())[s]]
    write_dnbr_preds(proj['event_dir'], events, pred_root, proj['data_meta'])
    model = train_pixel_rf(proj['event_dir'], json.loads(Path(proj['splits']).read_text())['train'],
                            pred_root / 'models' / 'rf.joblib', n_estimators=10, max_pixels=50_000)
    write_rf_preds(model, proj['event_dir'], events, pred_root)
    rows, _ = evaluate_methods(pred_root, proj['event_dir'], proj['splits'], pred_root / 'metrics.csv',
                               pred_root / 'thresholds.json', bootstrap=0)
    compare_main(['--metrics', str(pred_root / 'metrics.csv'), '--event_dir', proj['event_dir'],
                  '--pred_root', str(pred_root), '--splits', proj['splits'],
                  '--out', str(tmp_path / 'res'), '--fig_dir', str(tmp_path / 'fig')])
    for name in ('task5_baseline_comparison.csv', 'task5_tableC.csv', 'task5_interpretation.md'):
        assert (tmp_path / 'res' / name).exists(), name
    for name in ('task5_comparison_bars.png', 'task5_overlay_montage.png', 'task5_failure_cases.png'):
        assert (tmp_path / 'fig' / name).exists(), name


def test_compare_skips_missing_predictions(proj, tmp_path):
    """The faulty branch crashed in overlay_montage/failure_cases when a method was absent."""
    from src.compare import main as compare_main
    pred_root = tmp_path / 'preds'
    events = ['event_C_Eltarf_2022', 'event_D_jijel_2026']
    write_dnbr_preds(proj['event_dir'], events, pred_root, proj['data_meta'])
    evaluate_methods(pred_root, proj['event_dir'], proj['splits'], pred_root / 'metrics.csv',
                     pred_root / 'thresholds.json', bootstrap=0)
    compare_main(['--metrics', str(pred_root / 'metrics.csv'), '--event_dir', proj['event_dir'],
                  '--pred_root', str(pred_root), '--splits', proj['splits'],
                  '--out', str(tmp_path / 'res'), '--fig_dir', str(tmp_path / 'fig')])
    assert (tmp_path / 'res' / 'task5_baseline_comparison.csv').exists()


# ------------------------------------------------------------------ A9 GUI
def test_app_selftest(proj, tmp_path):
    from src.task5_app import _run_headless
    out = tmp_path / 'app.png'
    args = type('A', (), {'event_dir': proj['event_dir'], 'event': 'event_D_jijel_2026', 'tile': 0,
                          'checkpoint': proj['checkpoint'], 'rf_model': proj['rf_model'],
                          'threshold': 0.55, 'dnbr_threshold': 0.27, 'figure': str(out)})()
    report = _run_headless(args)
    assert {'unet', 'dnbr', 'rf'} <= set(report['methods'])
    assert out.exists() and out.stat().st_size > 10_000
    assert report['unet']['burned_area_ha'] is not None


# ------------------------------------------------------------------ A9 fresh-clone fallback
def test_app_falls_back_to_bundled_samples(monkeypatch, tmp_path):
    """A fresh clone (no data/processed/events, no models/) resolves the committed app_samples tiles."""
    import src.task5_app as t5app
    root = tmp_path / 'clone'                       # a clone: only app_samples is on disk
    (root / 'app_samples').mkdir(parents=True)
    for p in sorted((REPO / 'task5_part1' / 'app_samples').glob('sample_event_D_jijel_2026*.npz')):
        shutil.copy(p, root / 'app_samples' / p.name)
    monkeypatch.setattr(t5app, 'DEFAULT_ROOT', root)
    source = t5app.resolve_data_source(None)
    assert source is not None and source.kind == 'samples'
    assert 'event_D_jijel_2026' in source.events
    assert source.n_tiles('event_D_jijel_2026') == 3
    st = source.load('event_D_jijel_2026', 0)
    assert st['x'].shape == (12, 64, 64) and st['x_pre'].shape == (12, 64, 64)
    assert st['ref'].shape == (64, 64)
    assert st['meta']['region'] == 'Jijel' and st['meta']['fire_date'] == '2026-08-26'
    assert not st['meta']['synthetic']              # the bundled tiles carry a real product string
    assert st['meta']['dnbr_offset'] is not None and st['meta']['res_m'] == 10
    fig = t5app.build_gallery_figure(source)
    assert len(fig.axes) == 1                        # one quicklook per event, no crash


def test_bundled_demo_models_predict():
    """The committed app_samples demo models load through the demo contract and predict all 3 methods."""
    import joblib
    ck = REPO / 'task5_part1' / 'app_samples' / 'demo_unet.pt'
    rf = REPO / 'task5_part1' / 'app_samples' / 'demo_pixel_rf.joblib'
    if not (ck.exists() and rf.exists()):
        pytest.skip('bundled demo assets not built yet')
    z = np.load(REPO / 'task5_part1' / 'app_samples' / 'sample_event_D_jijel_2026.npz')
    out = predict_tile(z['X'], methods=('unet', 'dnbr', 'rf'), x_pre=z['X_pre'],
                       threshold=0.55, dnbr_threshold=0.27, checkpoint=str(ck), rf_model=str(rf))
    assert set(out) == {'unet', 'dnbr', 'rf'}
    assert out['unet']['proba'].shape == (64, 64) and out['dnbr']['score'].shape == (64, 64)
    assert out['unet']['mask'].shape == (64, 64) and out['rf']['mask'].shape == (64, 64)
    bundle = joblib.load(rf)
    assert bundle['model'].n_estimators == 40       # the compact 40-tree demo forest


@pytest.mark.skipif(not shutil.which('Xvfb'), reason='Xvfb not installed')
def test_app_gui_constructs_under_xvfb(proj):
    xvfb = subprocess.Popen([shutil.which('Xvfb'), ':99', '-screen', '0', '1280x1024x24'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = dict(os.environ, DISPLAY=':99')
    try:
        cmd = [PY, '-m', 'src.task5_app', '--gui-test',
               '--event_dir', proj['event_dir'], '--event', 'event_D_jijel_2026',
               '--checkpoint', proj['checkpoint'], '--rf_model', proj['rf_model']]
        r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120)
    finally:
        xvfb.terminate()
        try:
            xvfb.wait(timeout=5)
        except subprocess.TimeoutExpired:
            xvfb.kill()
    assert r.returncode == 0, r.stderr + r.stdout
    assert 'GUI constructed' in r.stdout


def test_burn_demo_rf_bundle_or_forest(proj):
    """The demo accepts the bundle written by train_pixel_rf or a bare sklearn forest."""
    import joblib
    z = np.load(Path(proj['event_dir']) / 'event_D_jijel_2026.npz')
    out = predict_tile(z['X'][0], methods=('rf',), rf_model=proj['rf_model'], threshold=0.55)
    assert out['rf']['proba'].shape == (64, 64)
    bundle = joblib.load(proj['rf_model'])
    forest = bundle['model']
    demo = BurnDemo(None, forest)
    out2 = demo.predict_tile(z['X'][0], methods=('rf',), threshold=0.55)
    assert np.allclose(out['rf']['proba'], out2['rf']['proba'])


# ------------------------------------------------------------------ the one-command project
def test_make_synthetic_event_data_stage(tmp_path):
    """The whole A1-A4 pipeline through scripts/make_synthetic_event.py, on a clean clone."""
    out = tmp_path / 'proj'
    r = subprocess.run([PY, 'scripts/make_synthetic_event.py', '--data', '--out', str(out),
                        '--tiles', '4'], cwd=str(REPO), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr + r.stdout
    assert (out / 'VERIFICATION.md').exists()
    assert (out / 'data' / 'processed' / 'manifest.csv').exists()
    assert (out / 'results' / 'task5_mask_audit.csv').exists()
    assert (out / 'figures' / 'task5_qc_montage.png').exists()
