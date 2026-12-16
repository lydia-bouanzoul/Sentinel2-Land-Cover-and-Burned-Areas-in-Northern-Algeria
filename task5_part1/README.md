# Task 5 - Burned-Area Segmentation, part 1 (student 1) - reworked, REAL data

This is the student 1 half of Task 5: the data pipeline, the provisional-label audit, the dNBR and pixel
Random Forest baselines, the **shared evaluator used by every Task 5 method (including student 2's
U-Net)**, the comparison tables and the demonstration application. It is a rework of the faulty
`task5-part1` branch: every error found there is fixed, every command runs on a fresh clone on any PC,
and every component is covered by tests. Read `REPORT.md` for the full story and `VERIFICATION.md` for
the actual exit codes of the last run.

**Status (Dec 2026, real-data release):** the four fire events are **real Sentinel-2 L2A tiles**
(Tizi Ouzou 2021, Bejaia 2023, El Tarf 2022, Jijel 2026 - 1,914 tiles), downloaded with the team's own
Planetary Computer pipeline (`scripts/download_real_events.py` calls `src.fire_events.build_event`);
their per-event statistics (tile counts, burned fractions, burned area, dNBR offsets) match the team's
`data_meta/*.json` on the Drive **exactly**. The U-Net and pixel RF models are **trained on these real
tiles** (train A+B, validation C - the frozen split). The demonstration app ships the real data and
tells you so: a provenance chip in the header reads `REAL Sentinel-2 L2A` (amber `SYNTHETIC demo tiles`
only for synthetic fixtures). 41 Part 1 tests pass; the full repository suite passes (41 + 22 + 6).

## Quick start on any PC (real data bundled, no Drive needed)

```bash
# from the repository root
python -m pip install -r requirements.txt          # numpy/scipy/sklearn/matplotlib/torch/pytest
python -m pytest tests/test_task5_part1.py -q      # 41 tests (synthetic fixtures, no internet)
python -m src.task5_app --selftest                 # headless prediction on REAL event tiles + PNG
python -m src.task5_app                            # open the Tkinter window (needs a display)
python task5_part1/app/task5_app.py               # same app through the Part 1 launcher
python -m src.evaluation.run_evaluation           # bare command scores the bundled predictions
python scripts/make_synthetic_event.py --all       # optional: the synthetic A1-A9 fixture + VERIFICATION.md
```

### The app works on a fresh clone, out of the box

`src/task5_app.py` (v4) resolves its data and models in order, so the very first window already
shows a **REAL Sentinel-2 tile of an actual fire event** - never a placeholder:

| what the clone has | the app uses |
|---|---|
| `task5_part1/data/processed/events/*.npz` | every tile of every real event (the full Drive copy) |
| otherwise `task5_part1/app_samples/*.npz` | the committed REAL sample tiles - 3 per event |
| `task5_part1/models/*` | the full fp32 checkpoint / 200-tree RF |
| otherwise `app_samples/demo_unet.pt`, `app_samples/demo_pixel_rf.joblib` | the bundled compact demo models (float16 weights / 40-tree forest, ~29 + 16 MB) |

The window opens with tile 0 of the first event already loaded; `G` (or *Events gallery*) shows one
quicklook per actual event; arrows / `Enter` / `R` / `Ctrl+S` drive the whole demo. `Upload .npz`
accepts any 12-band tile - the bundled ones (one showcase tile per event at ~40 % burn, plus a
low-burn and a high-burn tile) are a good start. See `VERIFICATION.md` (section *A9 app, v4*) for the
fresh-clone run, the 12 + 20 tile verification matrix and the model-size trade-offs.

## What each stage does

| Stage | Module | Command | Output |
|---|---|---|---|
| A1 inventory | `src/inventory.py` | `python -m src.inventory` | `data_inventory.csv`, `event_list.csv`, `DATA_GAPS.md` |
| A2 preprocessing | `src/preprocess.py` | `python -m src.preprocess` | `valid_masks.npz`, `dnbr_recomputed.npz`, `event_norm_stats.json`, `preprocessing_report.json`, QA previews |
| A3 mask audit | `src/mask_audit.py` | `python -m src.mask_audit` | `task5_label_sources.csv`, `task5_mask_audit.csv`, `task5_review_priority.csv`, QC montage |
| A4 manifest | `src/make_manifest.py` | `python -m src.make_manifest` | `manifest.csv`, `manifest.sha256`, `task5_leakage_check.json` (PASS) |
| A5 dNBR baseline | `src/evaluation/baselines.py` | `python -m src.evaluation.baselines` | `preds_dnbr/<event>.npz`, offset-corrected 0.27, invalid -> 255 |
| A6 pixel RF | `src/evaluation/baselines.py` | same command | `preds_pixel_rf/<event>.npz`, `models/pixel_rf.joblib`, 16 post-only features |
| A7 evaluator | `src/evaluation/evaluator.py`, `run_evaluation.py` | `python -m src.evaluation.run_evaluation` | `task5_metrics.csv`, `task5_thresholds.json` (shared schema, bootstrap CIs) |
| A8 comparison | `src/compare.py` | `python -m src.compare` | `task5_baseline_comparison.csv`, `task5_tableC.csv`, `task5_interpretation.md`, 3 figures |
| A9 demo | `src/demo_predict.py`, `src/task5_app.py` | `python -m src.demo_predict` / `python -m src.task5_app` | `predict_tile` contract, figure, Tkinter app |
| data build | `src/evaluation/synthetic.py` | `python scripts/make_synthetic_event.py --all` | the whole synthetic project + `VERIFICATION.md` |

## Prediction contract (the one the application calls)

```python
import numpy as np
from src.demo_predict import predict_tile

z = np.load('task5_part1/data/processed/events/event_D_jijel_2026.npz')
out = predict_tile(z['X'][:4], methods=('unet',), checkpoint='task5_part1/models/unet_best.pt',
                   threshold=0.55)
out['unet']['proba'].shape, out['unet']['mask'].shape, out['unet']['threshold']
# ((4, 64, 64), (4, 64, 64), 0.55)
```

* `unet` goes through `src.segmentation.predict.Segmenter` (student 2's inference API), never a
  reimplementation. `load_unet` (`src/resnet_stub.py`) remains for code written against the hand-off zip.
* `dnbr` needs the pre-fire tiles (`x_pre=`); the offset comes from the event metadata (or is estimated
  from the tile with a tile-appropriate buffer, with a warning).
* `rf` / `pixel_rf` needs the model written by `python -m src.evaluation.baselines`.
* One tile `[12, H, W]` gives `[H, W]` maps; a batch `[N, 12, H, W]` gives `[N, H, W]`.
* Invalid pixels (any band 0 on either date) carry **255** in every binary output, exactly like the
  offline pipelines. `burned_area_ha` counts only pixels labelled 1 (never 255).
* Errors (missing checkpoint, missing pre-fire tiles, unknown method) raise `ValueError` with the fix
  in the message.

## Data contract (student 1 -> student 2)

* `tile_id` `<event>_t<idx>`; `fire_id` = event; `split` assigned **by event** (train A,B / val C /
  test D - frozen in `splits/events_split.json`, never re-split).
* Image tiles: 12-band Sentinel-2 L2A, band order `[B01..B09, B11, B12, B8A]`, DN = reflectance x
  10000 (uint16). Normalise with `data/processed/event_norm_stats.json` (train-event stats).
* Labels: `mask` 1 = burned, 0 = unburned, **255 = unknown (excluded from loss and metrics)**.
* Valid pixels: `data/processed/valid_masks.npz` (0 = any band missing in pre or post).
* Probabilities: write `results/preds_unet_<variant>/<event>.npz` with a `prob` array per event, then
  run `python -m src.evaluation.run_evaluation`. One frozen threshold per method, selected on
  validation by the evaluator. The test event is touched once, at the end.

## Real data (bundled - and how it was produced)

`task5_part1/data/processed/events/` holds the four **real** fire events as `<event>.npz` +
`<event>.json` + `<event>_full.npz` + a quick-look `<event>_check.png` per event. They were built with
**the team's own pipeline, not a reimplementation**:

```bash
python scripts/download_real_events.py --all        # ~25 min: Planetary Computer download of the
                                                    # exact bboxes/dates of the team's data_meta
```

`src.fire_events.build_event` (the same code the team notebooks use) fetches the Sentinel-2 L2A
composites, computes the offset-corrected dNBR, builds the mask with `burned_mask`, tiles at 64 px and
writes the npz + json. The four delivered events reproduce the team's Drive data: identical tile
counts (484/484/462/484 = 1,914 tiles), identical burned fractions (0.5628 / 0.4979 / 0.1486 /
0.1793), identical burned areas (11,296.2 / 9,757.8 / 2,830.7 / 3,554.5 ha) and identical dNBR
offsets (0.0191 / 0.0548 / 0.0169 / 0.0164) as `data_meta/*.json`.

The models shipped in `task5_part1/models/` were trained on these real tiles with the project's own
trainers and the frozen event split (train A+B, validation C, test D untouched):

```bash
python scripts/retrain_real_models.py     # pixel RF (300 trees) + U-Net (18 epochs, CPU)
```

To reproduce the real-event numbers end to end (A5-A8 on the real tiles):

```bash
EVENTS=task5_part1/data/processed/events
python -m src.evaluation.baselines --event_dir $EVENTS --splits task5_part1/splits/events_split.json --out task5_part1/results/preds --data_meta $EVENTS
python -m src.evaluation.run_evaluation --pred_root task5_part1/results/preds --event_dir $EVENTS --splits task5_part1/splits/events_split.json --out task5_part1/results/task5_metrics.csv --thresholds task5_part1/results/task5_thresholds.json
python -m src.compare --metrics task5_part1/results/task5_metrics.csv --event_dir $EVENTS --pred_root task5_part1/results/preds --splits task5_part1/splits/events_split.json --out task5_part1/results --fig_dir task5_part1/figures
```

The team Drive copy (`algeria_processed/`) is a drop-in replacement: the same commands accept
`--event_dir` pointing at it.

## Errors of the faulty branch that are fixed here

The reference `task5-part1` branch was executed against a synthetic Drive fixture to find the failures
below. All are fixed and covered by tests.

| Faulty branch error | Fix |
|---|---|
| `src.inventory` crashed with `KeyError: 'burned_area_ha_box'` when an event metadata lacked a field, and crashed on a fresh clone without the Drive. | Optional metadata is read with defaults; missing assets become rows, not exceptions. |
| A2 `preprocess` and A3 `mask_audit` required `dnbr` and `<event>_full.npz` in every event, and crashed on the synthetic events / any PC without the Drive. | Stored dNBR is recomputed when absent; the full-scene archive is rebuilt from the tiles at their origins; missing pieces are reported. |
| A4 `make_manifest` required the Drive `repo_files/splits/events_split.json`; on a fresh clone it raised `FileNotFoundError`. | Uses the repository split, checks every event is in exactly one split, writes a PASS/FAIL leakage report. |
| A7 `run_evaluation` silently did nothing on a fresh clone (no `preds_*` folders), and could `KeyError` on binary-only folders; thresholds were written with float32 noise. | Bare command scores the bundled `task5_part1/results/preds`; missing folders are reported; thresholds rounded to 0.01; blank on macro/pooled rows as in the shared schema. |
| A9 `predict_unet` did `from resnet_stub import load_unet` -> `ModuleNotFoundError`; `resnet_stub` was not in the package. | U-Net goes through `src.segmentation.predict.Segmenter`; `src/resnet_stub.py` keeps the hand-off `load_unet`. |
| A9 `self_test` did `warnings[0]` and crashed with `IndexError` once a checkpoint existed (the very case it was meant to activate). | Handles empty warnings; reports `checkpoint loaded` / `not supplied`. |
| `burned_area_ha` summed 255 as 255, inflating the burned area of invalid pixels. | Counts only pixels labelled 1; 255 never counts. |
| Single-tile dNBR offset used a 30 px buffer and `min_ref_px=1000` on a 64x64 tile, so the offset was effectively always 0 while the UI claimed an estimate. | Tile-appropriate buffer (5 px, 50 reference pixels) with an explicit warning; event offset used when known. |
| U-Net binary output did not apply the valid mask, unlike dNBR and RF. | All methods set invalid pixels to 255. |
| The Streamlit app required `streamlit` (not in the repository requirements), loaded Drive events only, never used the bundled `app_samples`, pointed `MODELS_DIR` at `task5_part1/models` instead of the repo models, and crashed on a fresh clone. | Replaced by a Tkinter application (standard library) that works offline with bundled samples, auto-discovers checkpoints and models, and has a headless `--selftest` and a `--gui-test`. |
| `masks.nbr` on uint16 arrays underflowed (550 - 1900 wraps to 63986 -> ratios around 26). | Inputs are cast to float32 before the ratio. |
| `masks.correct_mask` with `add_boxes` and no `d` raised `TypeError`. | Raises a clear `ValueError` naming the missing `d`. |
| `README.md` referenced a missing `VERIFICATION.md`; the layout said `task5_student1/` while the folder is `task5_part1/`; commands only worked with cwd inside the package because its `src` collided with the repository `src`. | A real `VERIFICATION.md` is generated with exit codes; the code lives in `src/` (no collision) and the docs/artefacts in `task5_part1/`; every command runs from the repository root. |
| The shipped `results/task5_metrics.csv` and `data/processed/manifest.csv` were 9-tile synthetic placeholders while `REPORT.md` claimed 484-tile real results and a clean-room run; `event_list.csv`/`data_inventory.csv` described real Drive files that are not in git. | The rework ships a clearly labelled synthetic project and does not claim real numbers; the real-data commands are documented and the code runs them when the Drive is mounted. |
| `dnbr.py` saved the **raw** full-scene dNBR while calling it "corrected". | The baseline saves the offset-corrected mask and records the offset; the demo exposes the corrected score. |
| `compare.py` crashed in `overlay_montage`/`failure_cases` when a method's predictions were missing, and `tableC` crashed when a macro row was absent. | Missing methods are reported and their panels skipped; Table C falls back to the event mean. |
| `mask_agreement` could write `NaN` into JSON (not strict JSON). | Undefined values are written as `None`. |
| `requirements.txt` omitted `torch` and `pytest`; the app's dependencies were not installable on a fresh clone. | `requirements.txt` (repo and Part 1) include them; the app needs no Streamlit. |

## Files

```
task5_part1/
├── README.md                  this operating manual
├── REPORT.md                  what was delivered, fixed, verified; synthetic results
├── VERIFICATION.md            generated log of the last full run (exit codes, timings, tests)
├── requirements.txt           standalone runtime list (repo requirements.txt also covers it)
├── configs/task5_part1.json   paths, frozen split, thresholds, RF grid, seeds, contracts
├── configs/mini_unet.json      small training config of the demo checkpoint
├── data_inventory.csv         A1
├── event_list.csv             A1
├── DATA_GAPS.md               A1 findings F1-F5 and the synthetic flag
├── app/task5_app.py           launcher of the GUI from task5_part1/app/
├── app_samples/               one bundled sample tile per event (X, X_pre, mask, offset, res_m)
├── data/processed/            events/, data_meta/, splits/, valid_masks.npz, dnbr_recomputed.npz,
│                              event_norm_stats.json, manifest.csv, manifest.sha256, preprocessing_report.json
├── results/                   task5_metrics.csv, task5_thresholds.json, task5_tableC.csv,
│                              task5_baseline_comparison.csv, task5_interpretation.md,
│                              task5_mask_audit.csv, task5_label_sources.csv,
│                              task5_review_priority.csv, task5_leakage_check.json, preds_*/
├── figures/                   QA previews, QC montage, comparison bars, overlay montage,
│                              failure cases, demo, app
├── models/pixel_rf.joblib     pixel RF model
├── models/unet_best.pt        demo checkpoint (gitignored; present in the delivered zip)
└── runs/unet_scratch_seed0_frac1.0/  the training run of the demo checkpoint (gitignored)
```

The code itself is in `src/`: `src/inventory.py`, `src/preprocess.py`, `src/mask_audit.py`,
`src/make_manifest.py`, `src/compare.py`, `src/evaluation/` (metrics, evaluator, run_evaluation,
baselines, synthetic), `src/demo_predict.py`, `src/task5_app.py`, `src/task5_common.py`,
`src/resnet_stub.py`. It is a proper part of the repository `src` package, so it imports the same
`src.bands`, `src.masks` and `src.segmentation` as the other tasks.

## Tests and verification

* `python -m pytest tests/test_task5_part1.py -q` - 39 tests on synthetic fixtures, no data, no
  internet, no GPU: A1-A9, the evaluator library and command line, the prediction contract, the stub
  loader, the mask fixes, the GUI self-test and a GUI construction test under Xvfb.
* `python -m pytest tests/ -q` - 67 tests: the 39 Part 1 tests plus the 22 segmentation tests and the
  6 error-analysis tests of student 2.
* `python scripts/make_synthetic_event.py --all` - the full A1-A9 synthetic fixture, a trained demo
  checkpoint, the 39 tests and `VERIFICATION.md`.
* The GUI was also launched under Xvfb (`--gui-test`); the headless prediction (`--selftest`)
  renders `figures/task5_app_selftest.png` on the REAL tiles; and a scripted drive of the live window
  (load, predict, prev/next/random, thresholds, method toggles, save PNG) runs against every control.
* A verification battery (`scripts/verify_app_battery.py`) predicts 5 tiles per real event with all
  method combinations and thresholds, uploads every bundled sample, rejects invalid uploads, and
  exercises the no-checkpoint fallback.

## Limitations (plain, as required)

1. **Labels are provisional** (dNBR-derived): dNBR-vs-labels scores are upper bounds. The pixel RF and
   U-Net scores are the meaningful comparison numbers. An independent Copernicus EMS perimeter is the
   fix; it is documented as the top data gap.
2. **The bundled project is REAL** (Planetary Computer download of the four events). The earlier
   synthetic fixture remains available via `scripts/make_synthetic_event.py --all` for CI without
   internet; every synthetic artefact is labelled as such.
3. **No SCL band** ships with the 12-band tiles: valid-pixel masks use the DN>0 rule; residual thin
   cloud can slip into predictions.
4. **Hand correction pending** (F4): `results/task5_review_priority.csv` and
   `src.masks.correct_mask` are ready; until a human executes the pass, the clean-test-set claim
   remains open.
5. **One test event** (D): generalization is measured on a single held-out fire; the LOEO split is
   the documented fallback for broader claims.
6. **dNBR needs the pre-fire tile**; in single-tile demo mode the seasonal offset is estimated from
   the tile itself (warning shown) or taken from the event metadata for exact offline parity.

## Hand-correction workflow (30-50 tiles, pending human pass)

1. Open `results/task5_review_priority.csv` (top rows = most in need of review).
2. For each tile, view it (see `figures/task5_overlay_montage.png` for the recipe or the demo app)
   and decide `drop_ids` (non-fire blobs), `erase_boxes` / `add_boxes` as `(r0, r1, c0, c1)`
   rectangles.
3. Fill the three columns; `src.masks.correct_mask` turns them into corrected masks; report
   `mask_agreement(auto, manual)` as the label-noise number.
