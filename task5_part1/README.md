# Task 5 - Burned-Area Segmentation (Student 1 part)

Data foundation, provisional-label audit, dNBR + pixel Random Forest baselines, the shared
evaluation framework for ALL Task 5 methods (including Student 2's U-Net), comparison figures,
and the Streamlit demo - for the Sentinel-2 burned-area segmentation of four Algerian fire
events (Tizi Ouzou 2021, El Tarf 2022, Bejaia 2023, Jijel 2026).

**Read `REPORT.md` for the full story; this README is the operating manual.**

## Quick start

```bash
# 1. Point at the shared Drive folder (the one with algeria_processed/ and repo_files/)
export T5_DRIVE=/path/to/pattern_recognition     # or pass --drive to each command

# 2. Install (numpy/pandas/scipy/scikit-learn/matplotlib/pyyaml/joblib/streamlit)
pip install -r requirements.txt

# 3. Reproduce everything, in order (~15 min total, all deterministic, seeds in configs/task5.yaml)
python -m src.inventory                    # A1: data inventory + event list + DATA_GAPS.md
python -m src.preprocess                   # A2: alignment checks, valid masks, QA previews, norm stats
python -m src.mask_audit                   # A3: label-source table, mask audit, QC montage, review list
python -m src.make_manifest                # A4: frozen split + 1,914-tile manifest + leakage check
python -m src.baselines.dnbr               # A5: dNBR baseline (pre-registered 0.27 + variants)
python -m src.baselines.pixel_rf           # A6: pixel RF (trains ~7 min, predicts all tiles)
python -m src.evaluation.run_evaluation    # A7: shared evaluator -> results/task5_metrics.csv
python -m src.compare                      # A8: comparison tables, figures, interpretation notes
python -m src.demo_predict                 # A9: parity self-test (expect 1.0 / 1.0)
streamlit run app/streamlit_app.py         # A9: the demo for the defense
```

## Package layout

```
task5_student1/
├── REPORT.md                  Student 1 part of the Task 5 report (numbers, figures, caveats)
├── VERIFICATION.md            independent re-verification log + conformance matrix vs the plan PDFs
├── README.md                  this file
├── requirements.txt
├── configs/task5.yaml         ONE config: paths, frozen split, thresholds, RF grid, seeds
├── data_inventory.csv         A1: every Task-5 asset with size/format/fingerprint
├── event_list.csv             A1: the four fire events (dates, georef, tile counts)
├── DATA_GAPS.md               A1: missing assets + findings F1-F5
├── src/
│   ├── bands.py               band order (B8A last), SCL codes, NBR band pair
│   ├── masks.py               NBR/dNBR, offset correction, burned_mask, correct_mask, agreement
│   ├── common.py              config loading, Drive paths, event loading, quick-looks
│   ├── inventory.py           A1
│   ├── preprocess.py          A2
│   ├── mask_audit.py          A3
│   ├── make_manifest.py       A4
│   ├── compare.py             A8
│   ├── demo_predict.py        A9 prediction contract (used by the app AND the self-test)
│   ├── baselines/dnbr.py      A5
│   ├── baselines/pixel_rf.py  A6
│   └── evaluation/            A7 metrics.py + run_evaluation.py (shared with Student 2)
├── app/streamlit_app.py       A9 demo UI
├── app_samples/               one bundled .npz tile per event (offline demo input)
├── data/processed/            valid_masks.npz, dnbr_recomputed.npz, manifest.csv (frozen),
│                              manifest.sha256, event_norm_stats.json, preprocessing_report.json
├── results/                   task5_metrics.csv (shared schema), task5_tableC.csv,
│                              task5_baseline_comparison.csv, task5_interpretation.md,
│                              task5_mask_audit.csv, task5_label_sources.csv,
│                              task5_review_priority.csv, task5_leakage_check.json,
│                              task5_dnbr_thresholds.json, task5_pixel_rf_params.json,
│                              task5_thresholds.json, preds_dnbr/, preds_pixel_rf/, dnbr_maps/
├── figures/                   QA previews, QC montage, comparison bars, overlay montage, failures
└── models/pixel_rf.joblib     fitted forest + feature spec
```

## Data contract (Student 1 -> Student 2)

* `tile_id` `<event>_t<idx>`; `fire_id` = event; `split` assigned **by event** (train A,B /
  val C / test D - frozen on the Drive, never re-split).
* Image tiles: 12-band Sentinel-2 L2A, band order `[B01..B09, B11, B12, B8A]`, DN = reflectance
  x 10000 (uint16). Normalise with `data/processed/event_norm_stats.json` (train-event stats).
* Labels: `mask` 1 = burned, 0 = unburned, **255 = unknown (excluded from loss and metrics)**.
* Valid pixels: `data/processed/valid_masks.npz` (0 = any band missing in pre or post).
* Probabilities: write `results/preds_unet_<variant>/<event>.npz` with a `prob` array per event,
  then run `python -m src.evaluation.run_evaluation`. One frozen threshold per method, selected
  on validation by the evaluator. Test event is touched once, at the end.

## The three rules this package enforces

1. **Event-level separation** - no tile, pixel or origin crosses the split boundary (checked).
2. **No test-set tuning** - dNBR threshold pre-registered at 0.27; RF hyperparameters and the
   probability threshold chosen on validation only; the test event is scored once.
3. **Label honesty** - the reference masks are dNBR-derived (provisional); every table says so,
   and the hand-correction workflow (`results/task5_review_priority.csv` + `src/masks.py:
   correct_mask`) is ready for the team to execute.

## Hand-correction workflow (30-50 tiles, pending human pass)

1. Open `results/task5_review_priority.csv` (top rows = most in need of review).
2. For each tile, view it (see `figures/task5_overlay_montage.png` for the recipe or the demo
   app) and decide `drop_ids` (non-fire blobs), `erase_boxes` / `add_boxes` as
   `(r0, r1, c0, c1)` rectangles.
3. Fill the three columns; `src.masks.correct_mask` turns them into corrected masks; report
   `mask_agreement(auto, manual)` as the label-noise number.
```
