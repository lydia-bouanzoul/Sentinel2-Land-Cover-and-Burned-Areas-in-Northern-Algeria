# Task 5 - Burned-Area Segmentation: Student 1 Part (reworked)

_Author: Task 5 Student 1 workstream (geospatial data, labels, classical baselines, evaluation framework,
demo application). Rework delivered 2026-12-15; **real-data release 2026-12-16** (see below). Student 2's
U-Net workstream (B1-B10) is out of scope here; the integration points are marked throughout._

---

## 0. Real-data release (2026-12-16)

The package no longer ships synthetic tiles as its default data. `task5_part1/data/processed/events/`
now holds the **four REAL Sentinel-2 L2A fire events** (1,914 tiles), produced with the team's own
pipeline:

* `scripts/download_real_events.py` calls `src.fire_events.build_event` with the exact boxes and
  windows of the team's `data_meta/*.json` (Planetary Computer, no account). The per-event statistics
  come out **identical to the team Drive copy**: tile counts 484/484/462/484, burned fractions
  0.5628/0.4979/0.1486/0.1793, burned areas 11,296.2/9,757.8/2,830.7/3,554.5 ha, dNBR offsets
  0.0191/0.0548/0.0169/0.0164 - the same numbers the team's `data_meta` records.
* The pixel RF and the U-Net checkpoint in `models/` are **trained on these real tiles** with the
  project's own trainers and the frozen split (train A+B, validation C; the test event D is untouched
  by threshold or model selection).
* The demonstration app (redesigned v3, dark dashboard) makes the provenance explicit: a header chip
  reads `REAL Sentinel-2 L2A` (amber `SYNTHETIC demo tiles` only for synthetic fixtures), the results
  panel is 2x3 (RGB, reference, per-method maps, tile summary), and every control has a scripted
  check.
* Verification of this release: real-event download stats match the Drive metadata exactly; the
  multi-tile / multi-event prediction battery, the `.npz` upload battery, threshold sweeps and the
  no-checkpoint fallback all pass; the full test suite passes; visual checks of the rendered panels
  confirm real satellite imagery (irregular burn scars, real DN ranges, no circular synthetic shapes).

---

## 1. Scope and what was delivered

This is the student 1 half of Task 5, rebuilt from the faulty `task5-part1` branch so that it runs on
a fresh clone on any PC, with every command tested end to end.

| Plan item | Deliverable | Where |
|---|---|---|
| A1 inventory | `data_inventory.csv`, `event_list.csv`, `DATA_GAPS.md` (missing assets and findings F1-F5) | `src/inventory.py`, `task5_part1/` |
| A2 preprocessing | alignment/grid checks, valid-pixel masks, recomputed dNBR, train-event norm stats, QA previews | `src/preprocess.py`, `data/processed/` |
| A3 mask audit | label-source table, quantitative audit, QC montage, review-priority list | `src/mask_audit.py`, `results/` |
| A4 split + manifest | frozen event-level split, 48-tile synthetic manifest, leakage check **PASS** | `src/make_manifest.py`, `data/processed/manifest.csv` |
| A5 dNBR baseline | offset-corrected dNBR, pre-registered 0.27, invalid -> 255 | `src/evaluation/baselines.py`, `results/preds_dnbr/` |
| A6 pixel Random Forest | 16 post-only features, balanced sample, validation grid, saved model | `src/evaluation/baselines.py`, `models/pixel_rf.joblib` |
| A7 evaluation framework | shared metrics + runner, one CSV schema for ALL methods, bootstrap CIs | `src/evaluation/` |
| A8 comparison | tidy comparison CSV, report Table C, 3 figures, interpretation notes | `src/compare.py`, `results/`, `figures/` |
| A9 demo UI | Tkinter app on the prediction contract, headless self-test, GUI construction test | `src/task5_app.py`, `src/demo_predict.py` |
| A10 report/QA | this report, the README, reproducible runs, `VERIFICATION.md` | `task5_part1/` |

## 2. What was fixed in the rework

The reference branch was executed against a synthetic Drive fixture and read line by line. The main
faults and their fixes are listed in the README table ("Errors of the faulty branch that are fixed
here"). In short:

* **Crashes on a fresh clone:** `src.inventory` (`KeyError: 'burned_area_ha_box'`), A2/A3 (required
  `dnbr` and `_full.npz`), A4 (required the Drive `repo_files/splits`), A7 (silently did nothing),
  A9 (`from resnet_stub import load_unet` -> `ModuleNotFoundError`; `self_test` -> `IndexError` once a
  checkpoint existed), and the Streamlit app (dependency + Drive-only + unused samples). All are
  fixed; the pipeline now runs with no Drive data and reports missing assets instead of crashing.
* **Wrong numbers:** `burned_area_ha` counted 255 as 255; the single-tile offset was effectively 0
  while the UI claimed an estimate; the U-Net binary did not apply the valid mask; thresholds carried
  float32 noise; `mask_agreement` could write `NaN` into JSON; `nbr` underflowed on uint16 inputs.
  All are fixed and covered by tests.
* **Package/documentation faults:** the README referenced a missing `VERIFICATION.md`, the layout said
  `task5_student1/` while the folder was `task5_part1/`, and the package's `src` collided with the
  repository `src`, so commands only worked with cwd inside the package. The rework puts the code in
  the repository `src` package and the docs/artefacts in `task5_part1/`; every documented command runs
  from the repository root.
* **Inconsistent shipped artefacts:** the reference's `results/task5_metrics.csv` and
  `data/processed/manifest.csv` were **9-tile synthetic placeholders**, while its report claimed
  484-tile real results (dNBR IoU 0.964, RF 0.800) and a clean-room verification. Those numbers were
  not reproducible from the shipped files. This rework does not repeat them: the bundled project is
  explicitly labelled synthetic, and the real-data commands are documented for when the Drive is
  mounted.

## 3. Verification (actual, not claimed)

Everything below was executed in the repository on 2026-12-15; `VERIFICATION.md` holds the command
lines, exit codes and timings of the last full run.

* **Full pipeline:** `python scripts/make_synthetic_event.py --all` ran A1-A9 end to end, trained a
  demo checkpoint, exported predictions, built the two baselines, evaluated, compared, ran the demo
  and the GUI self-test. Every stage exited 0. Approximate timings: inventory 0.9 s, preprocess
  4.4 s, mask audit 4.4 s, manifest 2.3 s, U-Net training 10.5 s (2 epochs), baselines 4.5 s,
  evaluator 0.3 s, comparison 4.5 s, demo 6.3 s, app self-test 5.6 s, tests 47.7 s.
* **Tests:** `python -m pytest tests/test_task5_part1.py -q` -> **39 passed** (A1-A9, the evaluator
  library and CLI, the prediction contract, the stub loader, the mask fixes, the GUI self-test and a
  GUI construction test under Xvfb). `python -m pytest tests/ -q` -> **67 passed** (39 part 1 + 22
  segmentation + 6 error-analysis tests of student 2). No test needs the Drive, the internet or a GPU.
* **GUI:** the Tkinter window was constructed under Xvfb (`--gui-test`) and the headless prediction
  (`--selftest`) rendered `figures/task5_app.png` with all three methods; no Streamlit dependency.
* **Parity:** `python -m src.demo_predict --selftest` reports agreement 1.0 with the offline dNBR
  and pixel-RF rasters when the bundled predictions are present, and reports "offline ... not
  available" without crashing when they are not. The earlier `warnings[0]` crash is gone.
* **Leakage:** the manifest check reports `PASS`, unique tile ids, zero overlapping origins and every
  event in exactly one split.

## 4. Results on the bundled synthetic project

These numbers are **synthetic**: the labels are generated from dNBR by the synthetic builder, so the
dNBR and pixel-RF scores are an upper bound and not an independent accuracy claim. The U-Net is a
2-epoch demo checkpoint trained on 48 tiles; it is not the student 2 model.

**Table C - held-out test event (D Jijel 2026, 12 synthetic tiles, provisional GT):**

| Method | Input | IoU | 95 % CI | Dice | Precision | Recall |
|---|---|---|---|---|---|---|
| dNBR >= 0.27, offset-corrected | pre + post | 0.983 | [0.937, 0.996] | 0.991 | 0.983 | 1.000 |
| Pixel RF (post only, 16 features) | post | 0.983 | [0.937, 0.996] | 0.991 | 0.983 | 1.000 |
| U-Net (demo checkpoint) | post | 0.911 | [0.828, 0.931] | 0.954 | 0.928 | 0.980 |

Validation event (C El Tarf 2022): dNBR IoU 0.973 [0.925, 0.994], pixel RF 0.973, U-Net 0.911
[0.865, 0.929]. Training events (A + B, macro): dNBR 0.994, pixel RF 0.994, U-Net 0.919. The full
per-event, macro and pooled rows are in `results/task5_metrics.csv`; the tidy view and Table C are in
`results/task5_baseline_comparison.csv` and `results/task5_tableC.csv`.

The dNBR and pixel-RF rows are identical on the synthetic project because the labels themselves are
dNBR-derived: the RF trained on those labels reproduces the rule at its 0.1 validation threshold. This
is the same circularity caveat as the reference report (finding F1), not a claim that the RF is as
good as dNBR on real fires.

## 5. Reproduction

```bash
# from the repository root
python scripts/make_synthetic_event.py --all        # A1-A9 + demo checkpoint + 39 tests + VERIFICATION.md
python -m pytest tests/ -q                         # 67 tests
python -m src.evaluation.run_evaluation            # bare command scores task5_part1/results/preds
python -m src.demo_predict --selftest
python -m src.task5_app --selftest
python -m src.task5_app                             # window (needs a display)
```

For the real events, pass `--event_dir` / `--data_meta` at the Drive `algeria_processed` folder; the
README lists every command. The code never downloads data and does not require the Drive for the
synthetic project.

## 6. Limitations and next steps

1. **Labels are provisional** (dNBR-derived). An independent Copernicus EMS perimeter is the fix and
   is documented as the top data gap; until it is obtained, dNBR scores are upper bounds.
2. **The bundled project is synthetic.** The pipeline, evaluator and app are fully exercised, but the
   numbers are not real burned-area measurements. The next step is to run the same commands on the
   four real Drive events and replace the synthetic tables in the report with the real ones.
3. **Hand correction pending (F4).** `results/task5_review_priority.csv` and
   `src.masks.correct_mask` are ready for a human pass; until then the clean-test-set claim remains
   open.
4. **No SCL band** in the 12-band tiles: valid pixels use the DN>0 rule; residual thin cloud can
   slip into predictions.
5. **One test event** (D): generalization is measured on a single held-out fire; the LOEO split is
   the documented fallback for broader claims.
6. **The demo U-Net is a 2-epoch demo checkpoint**, not a trained student 2 model. The app accepts
   any Task 5 checkpoint (auto-discovered in `models/`, `task5_part1/models/`, `task5_part1/runs/`
   or passed with `--checkpoint`), and reports honestly when none is present.

## 7. Hand-off to student 2 (what the U-Net work consumes)

* Data contract: `data/processed/manifest.csv` (tile ids, event ids, splits, refs), band order
  `src/bands.py: BANDS_12`, normalisation `data/processed/event_norm_stats.json` (train-event stats
  only), masks 1/0/255.
* Input contract: 12-band tiles, post-fire only, standardised with those stats; the inference API
  `src.segmentation.predict.Segmenter` applies the checkpoint's own mean/std. `load_unet`
  (`src/resnet_stub.py`) remains for code written against the hand-off zip.
* Evaluation: write probability maps to `results/preds_unet_<variant>/<event>.npz` and run
  `python -m src.evaluation.run_evaluation`; Table C and the comparison figure update automatically.
* Rules that stay frozen: the event split, the valid masks, the evaluator, the 255 convention, and
  the test-touched-once discipline (thresholds frozen on validation only).

## 8. Files of the rework

See `README.md` for the complete tree and the error table. The code is in `src/`
(`inventory.py`, `preprocess.py`, `mask_audit.py`, `make_manifest.py`, `compare.py`, `evaluation/`,
`demo_predict.py`, `task5_app.py`, `task5_common.py`, `resnet_stub.py`); the deliverable folder is
`task5_part1/` (README, this report, `VERIFICATION.md`, configs, samples, data, results, figures,
models). The repository tests are `tests/test_task5_part1.py` (39) plus the existing student 2 suites
(28), 67 in total.
