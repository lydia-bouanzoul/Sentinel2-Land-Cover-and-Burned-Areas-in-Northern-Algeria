# Task 5 - Burned-Area Segmentation: Student 1 Part (Report)

_Author: Task 5 Student 1 workstream (geospatial data, labels, classical baselines, evaluation
framework, demo UI) - delivered 2026-12-12. Student 2's U-Net workstream (B1-B10) is out of
scope here; the integration points are marked throughout._

---

## 1. Scope and what was delivered

This part of Task 5 builds the data foundation and the classical baselines for burned-area
segmentation on four Algerian fire events, plus the shared evaluation framework every method
(including Student 2's U-Net) must go through, and the demonstration app for the defense.

| Plan item | Deliverable | Where |
|---|---|---|
| A1 inventory | `data_inventory.csv` (29 assets, 0 missing), `event_list.csv`, `DATA_GAPS.md` | package root |
| A2 preprocessing | alignment/grid verification, valid-pixel masks, QA previews, train-event norm stats | `src/preprocess.py`, `data/processed/` |
| A3 mask audit | label-source table, quantitative audit, QC montage, 60-tile review-priority list | `src/mask_audit.py`, `results/` |
| A4 split + manifest | frozen event-level split, 1,914-tile manifest, leakage check **PASS** | `src/make_manifest.py`, `data/processed/manifest.csv` |
| A5 dNBR baseline | recomputed dNBR, offset correction, pre-registered 0.27 threshold + sensitivity variants | `src/baselines/dnbr.py`, `results/` |
| A6 pixel Random Forest | 16 post-only features, balanced 200k sample, val-selected params, saved model | `src/baselines/pixel_rf.py`, `models/pixel_rf.joblib` |
| A7 evaluation framework | shared metrics module + runner, one CSV schema for ALL methods, bootstrap CIs | `src/evaluation/` |
| A8 comparison | tidy comparison CSV, report Table C, 3 figures, interpretation notes | `src/compare.py`, `results/`, `figures/` |
| A9 demo UI | Streamlit app on the prediction contract, offline-parity self-test (1.0 / 1.0) | `app/streamlit_app.py`, `src/demo_predict.py` |
| A10 report/QA | this report, README, reproducible runs, final checks | `REPORT.md`, `README.md` |

## 2. Data foundation

### 2.1 Fire events

Four verified fire events (Sentinel-2 Level-2A median composites from Microsoft Planetary
Computer, 12 bands at 10 m, 64x64 tiles, exported by Task 1 and consumed as-is):

| Event | Region | Fire date | Pre window | Post window | Tiles | Burned frac* |
|---|---|---|---|---|---|---|
| A | Tizi Ouzou | 2021-08-09 | 2021-07-15 .. 08-05 | 2021-08-20 .. 09-15 | 484 | 0.563 |
| B | Bejaia | 2023-07-24 | 2023-07-01 .. 07-20 | 2023-08-01 .. 08-25 | 484 | 0.498 |
| C | El Tarf | 2022-08-15 | 2022-07-20 .. 08-10 | 2022-08-22 .. 09-15 | 462 | 0.149 |
| D | Jijel | 2026-08-26 | 2026-08-01 .. 08-22 | 2026-09-05 .. 09-30 | 484 | 0.179 |

\* fraction of known (non-255) pixels. Sources: Copernicus EMS (EMSR533) and news-verified dates
per event in `algeria_processed/<event>.json`.

### 2.2 Internal consistency (verified, not assumed)

* Stored tiled dNBR is **exactly reproducible** from the delivered pre/post tiles
  (correlation 1.00, regression slope 1.00 - only float16 storage rounding).
* Tiles match the full-scene arrays at their recorded origins (dNBR max diff 0; reflectance
  float16 rounding only).
* Per-event dNBR seasonal offsets recomputed from the delivered tiles match the metadata
  values (A 0.0193 vs 0.0191, B 0.0553 vs 0.0548, C 0.0158 vs 0.0169, D 0.0160 vs 0.0164).

### 2.3 Valid pixels

A pixel is invalid when ANY band of the pre OR post composite is 0 (no clear scene in the
window). Valid fractions: A 100.0%, B 96.0% (coastal sea pixels), C 99.8%, D 100.0%. The Level-2A
SCL cloud/shadow/water masking was applied at export and survives as mask value 255 (unknown);
no separate SCL band ships with the 12-band tiles (finding F3), so for new predictions the valid
mask is the DN>0 rule.

### 2.4 Split (frozen)

Event-level split fixed on the shared Drive (`repo_files/splits/events_split.json`) and verified
by `src/make_manifest.py`: **train = {A, B} (968 tiles), val = {C} (462), test = {D} (484)**.
Tiles never cross events; the leakage check (unique tile ids, no overlapping origins, every
event in exactly one split) **passes**. A leave-one-event-out fold file exists on the Drive
(`events_loeo.json`) as the fallback protocol if more test events are added later. The manifest
(`data/processed/manifest.csv`, sha256 recorded) is the frozen contract for every method.

## 3. Label audit and quality control (A3)

### 3.1 Where the labels come from - and why that matters

The reference masks are **provisional**: thresholding offset-corrected dNBR at 0.27, followed by
a documented cleanup (morphological opening, dropping blobs < 20 px, filling holes < 50 px,
setting water/cloud/shadow/nodata to 255). Consequence (finding F1): the dNBR baseline is being
scored against labels derived from the same index, so its scores are an **upper bound**, not an
independent accuracy claim. Every table in this report carries that caveat. The clean fix - an
independent reference - is identified in `DATA_GAPS.md`: the Copernicus EMS rapid-mapping
perimeters quoted in each event's metadata (e.g. EMSR533). The shared evaluator accepts such
masks as a drop-in replacement; until then all supervised claims stay provisional.

### 3.2 Quantitative audit (results/task5_mask_audit.csv)

* Mask values are strictly {0, 1, 255} with 255 = unknown: B 2.05% of pixels (coastal water),
  C 0.19%, D ~0, A 0.
* No burned pixel sits inside an invalid area; no all-zero or all-one label tiles exist;
  93-97% of pixels agree with the plain threshold rule, and the disagreements are exactly the
  documented cleanup steps (QC montage, red panels in `figures/task5_qc_montage.png`).
* Per-tile burned fractions have plausible distributions (no degenerate tiles).
* Connected components: each event's burn is a small number of large blobs (largest > 100k px),
  consistent with real fire perimeters rather than salt-and-pepper noise.

### 3.3 Hand-correction workflow (finding F4)

The plan reserves 30-50 hand-corrected tiles as the clean test set. The Drive's
`manual_correction` record (event D) is still empty. This package delivers everything needed to
execute that step quickly:

* `results/task5_review_priority.csv` - 45 test-event + 15 val-event tiles ranked by a priority
  score (boundary share, unknown-pixel share, dNBR-ambiguous share, low-severity edges, tiny
  blobs), with empty `drop_ids` / `erase_boxes` / `add_boxes` columns to fill in;
* `src/masks.py: correct_mask` - the team's reproducible correction function that consumes
  exactly those fields;
* `mask_agreement` - the IoU of automatic vs corrected masks (the label-noise number for the
  final report).

**Status: honest and explicit - the human correction pass has not happened yet; until it does,
the provisional labels remain the evaluation reference and all accuracy claims stay provisional.**

## 4. Methods (baselines)

### 4.1 dNBR threshold (A5)

NBR = (B08 - B12)/(B08 + B12) per date; dNBR = NBR(pre) - NBR(post), recomputed from the
delivered tiles so the baseline is exactly what inference sees. Seasonal offset removed by the
team's documented rule (median of valid pixels > 300 m from any 0.27 candidate). Primary
prediction: **dNBR_corrected >= 0.27** (Key & Benson 2006; pre-registered, never tuned on any
label). Sensitivity variants are recorded per event in `results/task5_dnbr_thresholds.json`:
per-event label-free Otsu (thresholds 0.35-0.39) and a validation-tuned threshold on event C
(0.30, val IoU 0.961 vs 0.27's 0.973 - the pre-registered threshold stays primary). The tuned
variant leans circular because the labels are dNBR-derived; it is reported, never promoted.
Saved binary predictions apply the valid-pixel mask directly: invalid pixels carry the value
255 and are never silently recoded as unburned (A5 step 4 of the plan).

### 4.2 Pixel-level Random Forest (A6)

Post-fire-only input (the proposal's circularity rule: a model given pre+post could relearn the
dNBR formula that made the labels). 16 features per pixel: the 12 reflectance bands + NDVI,
NDWI, NBR, NDBI computed on the post-fire tile. Training: 200,000 pixels sampled balanced
(100k/class, seed 0) from the **train events only**; 255/invalid pixels excluded.
Hyperparameters ({max_features, min_samples_leaf}) selected on the **validation event** by IoU:
`sqrt` and `0.3` are identical (both = 4 of 16 features), `min_samples_leaf = 5` won
(val IoU 0.857 at 0.5). Final forest: 300 trees, seed 0, fit in 187 s. Model + feature spec
saved to `models/pixel_rf.joblib`; full parameter log in `results/task5_pixel_rf_params.json`
(including n_estimators, max_depth, max_features and class-weight policy, as the plan's A6
requires). Probability maps predicted for all 1,914 tiles; the
binary mask is produced by the shared evaluator, which freezes the probability threshold
(**0.55**) on the validation event - never on test.

## 5. Evaluation framework (A7)

One evaluator (`src/evaluation/`) for dNBR, Random Forest and every U-Net variant:

* Restricts all statistics to valid, known pixels (mask 255 and DN-0 pixels excluded everywhere).
* Metrics: TP/FP/FN/TN, IoU = TP/(TP+FP+FN), Dice = 2TP/(2TP+FP+FN), precision, recall;
  zero-denominator convention documented in the module (empty-vs-empty counts as perfect
  agreement; never triggered at event level because every event has burned pixels).
* Per-event rows + macro average across events (a large fire cannot hide a small one) + pooled
  pixel rows.
* Probability methods are thresholded once on validation, then frozen; the threshold travels
  with every result row.
* Tile-level bootstrap 95% CIs (1,000 resamples, seed 0).
* One shared CSV schema (`results/task5_metrics.csv`): Student 2 appends U-Net rows by writing
  `results/preds_unet_<variant>/<event>.npz` and re-running the runner - nothing else changes.

Unit checks on hand-computed confusion matrices pass (including the valid-mask and ignore-value
edge cases).

## 6. Results (vs provisional labels - upper bounds for dNBR)

**Table C - held-out test event (D Jijel 2026, 484 tiles, provisional GT):**

| Method | Input | IoU | 95% CI | Dice | Precision | Recall |
|---|---|---|---|---|---|---|
| dNBR >= 0.27 | pre + post | 0.964 | [0.958, 0.969] | 0.982 | 0.980 | 0.983 |
| Pixel RF (post only) | post | 0.800 | [0.767, 0.828] | 0.889 | 0.959 | 0.829 |
| U-Net variants (Student 2) | post | _pending_ | - | - | - | - |

**Validation event (C El Tarf 2022):** dNBR IoU 0.973 [0.967, 0.977]; pixel RF IoU 0.859
[0.831, 0.883] at the frozen 0.55 threshold. Full per-event rows (train/val/test, event/macro/
pooled) live in `results/task5_metrics.csv`; tidy view in `results/task5_baseline_comparison.csv`.

Reading: the pixel RF's gap to dNBR (~0.16 IoU on test) is the honest price of not seeing the
pre-fire image - and it is the directly comparable number for Student 2's post-only U-Net
variants. The RF's test recall (0.83) drops on the smaller fire (D, 18% burned) while precision
stays high (0.96): the model under-extends burn edges on unfamiliar terrain, which matches what
the failure gallery shows.

## 7. Figures (all regenerated by `src/compare.py` / `src/preprocess.py` / `src/mask_audit.py`)

* `figures/task5_preprocess_<event>.png` (4) - RGB before/after, SWIR false colour, recomputed
  dNBR and GT overlay for each event's most burned tile.
* `figures/task5_qc_montage.png` - full-scene RGB, mask overlay, stored dNBR and the mask-vs-rule
  disagreement map for all four events.
* `figures/task5_comparison_bars.png` - per-event IoU/Dice by method.
* `figures/task5_overlay_montage.png` - representative tiles (highest-burned + boundary) with
  GT, dNBR prediction, RF probability and RF-vs-dNBR disagreement.
* `figures/task5_failure_cases.png` - the tiles with most unknown pixels, most RF/dNBR
  disagreement, most RF false positives and most RF false negatives.

## 8. Demonstration app (A9)

`app/streamlit_app.py` (Streamlit) shows a fire-event tile or an uploaded `.npz` tile with RGB,
dNBR probability/binary, RF probability/binary, overlays against the provisional GT, metrics,
and burned-area hectares when (and only when) the CRS/pixel size is known. Input validation
rejects wrong band counts/shapes with clear messages. The app calls only
`src.demo_predict.predict_tile` - the prediction contract shared with Student 2's U-Net - so it
never reimplements preprocessing.

**Definition-of-done check (parity):** `python -m src.demo_predict --event event_D_jijel_2026
--tile 449` reports agreement of **1.000 (dNBR)** and **1.000 (pixel RF)** with the offline
prediction rasters; the Streamlit server boots and serves (HTTP 200) in headless mode. The
U-Net slot is wired to the contract and activates automatically when Student 2 delivers
`models/unet_best.pt` (B4-B8); until then it reports its absence honestly instead of pretending.

## 9. Limitations (plain, as required)

1. **Labels are provisional** (dNBR-derived): dNBR-vs-labels scores are upper bounds; the
   Random Forest and U-Net scores are the meaningful comparison numbers. Independent EMS
   perimeters are the fix and are documented as the top data gap.
2. **No SCL band** ships with the 12-band tiles, so valid-pixel masks for new predictions rest
   on the DN>0 rule; residual thin cloud can slip into predictions.
3. **Hand correction pending** (F4): the review-priority list and workflow are ready; until a
   human executes it, the clean-test-set claim in the plan remains open.
4. **One test event**: generalization is measured on a single held-out fire; the LOEO fold file
   is the documented fallback for broader claims.
5. **dNBR needs the pre-fire tile**; in single-tile demo mode the seasonal offset is estimated
   from the tile itself (warning shown) or taken from event metadata for Drive tiles (exact
   offline parity).

## 10. Hand-off to Student 2 (what the U-Net work consumes)

* Data contract: `data/processed/manifest.csv` (tile ids, event ids, splits, refs), band order
  `src/bands.py: BANDS_12`, normalisation `data/processed/event_norm_stats.json` (train-event
  stats only - identical to the team's `event_norm_stats` recipe), masks 1/0/255.
* Input contract (as documented in Task 3's hand-off): 12-band tiles standardized with those
  stats; SimCLR encoders at `upload_task3/task3_for_T5/` on the Drive (recommended:
  `simclr_B_encoder_12bands.pt`).
* Evaluation: write probability maps to `results/preds_unet_<variant>/<event>.npz` and run
  `python -m src.evaluation.run_evaluation`; Table C and the comparison figure update
  automatically.
* Rules that stay frozen: the split, the valid masks, the evaluator, the 255 convention, and
  test-touched-once discipline (thresholds frozen on validation).

## 11. Reproduction

```bash
export T5_DRIVE=/path/to/pattern_recognition   # the shared Drive folder
pip install -r requirements.txt
python -m src.inventory                        # A1
python -m src.preprocess                       # A2
python -m src.mask_audit                       # A3
python -m src.make_manifest                    # A4
python -m src.baselines.dnbr                   # A5
python -m src.baselines.pixel_rf               # A6 (~10 min)
python -m src.evaluation.run_evaluation        # A7 (all methods present)
python -m src.compare                          # A8
python -m src.demo_predict                     # A9 parity self-test
streamlit run app/streamlit_app.py             # A9 demo
```

Every run is deterministic (`seed_everything()` from `src/common.py` is called by every script;
seeds fixed in `configs/task5.yaml`); the full pipeline reruns end to end in about 15 minutes on
a laptop CPU.

## 12. Verification (independent re-run)

The whole package was re-verified on 2026-12-12 after a fresh download of the complete project
Drive (4.4 GB, 926 files, all opened and checked; see `VERIFICATION.md` for the full log):

* **Canonical re-run**: all ten pipeline steps (A1-A9, two parity self-tests) exited 0.
* **Clean-room run**: a bare copy of code + configs only - all ten steps exited 0 again.
* **Determinism**: 27/27 output comparisons byte-identical against the canonical run (PNG
  figures pixel-identical; the only differences anywhere are two wall-clock timing fields in
  the RF parameter log).
* **Team-code parity**: this package's `masks.py` and evaluator produce outputs identical to
  the team's own committed modules (recovered from the repo snapshot), and the Task 3 SimCLR
  encoders strict-load with the exact feature-map contract documented by Task 3.
* **Demo**: Streamlit boots headless (HTTP 200); parity self-tests 1.000/1.000 on two events.

Test numbers unchanged: dNBR test IoU 0.9638, pixel RF 0.8003, frozen RF threshold 0.55.
