# Task 5 part 1 — burned-area baselines and demo app

This package contains the Task 5 part 1 pipeline, shared evaluation tables, event metadata and a
desktop demo app. The four fire events are real Sentinel-2 L2A events. The full 1,914 event tiles are
stored in the team Google Drive because the raw data are too large for GitHub; this repository keeps
12 real sample tiles for offline app checks and demos.

The verified event metadata lives in the root `data_meta/` directory. The full tile counts are 484 for
Tizi Ouzou 2021, 484 for Bejaia 2023, 462 for El Tarf 2022 and 484 for Jijel 2026. Results in
`results/` report metrics on those complete events; they cannot be regenerated from the small app
samples. See `REPORT.md`, `DATA_GAPS.md` and `VERIFICATION.md` for details and the scope of checks.

## Quick start

Run commands from the repository root:

```bash
python -m pip install -r task5_part1/requirements.txt
python -m pytest tests -q
python -m src.task5_app --selftest
python -m src.task5_app --gui-test
python -m src.task5_app
```

`--selftest` runs all three prediction methods on a real sample tile and saves a preview image. The
GUI-test opens and closes the interface automatically; the last command opens the app window.

## App assets and full-data location

On a clone without the full event archives, the app loads real 64×64 samples from
`task5_part1/app_samples/` and uses the compact demo models in the same directory. There are three
sample tiles per event. A local full dataset at `task5_part1/data/processed/events/` takes priority
when available. The full dataset is in the team Drive at
`MyDrive/pattern_recognition/algeria_processed/`.

Do not copy old code from the Drive's `repo_files/` folder. It is unrelated to the raw event data.

The app's headless self-test is a smoke check of the bundled sample and model assets. Its metrics are
single-tile demo outputs, not the full-event evaluation results in `results/task5_tableC.csv`.

## Pipeline stages

| Stage | Module | Main output |
|---|---|---|
| Event inventory | `src/inventory.py` | `data_inventory.csv`, `event_list.csv`, `DATA_GAPS.md` |
| Preprocessing | `src/preprocess.py` | validity masks, recomputed dNBR, normalization stats and QA images |
| Label audit | `src/mask_audit.py` | label-source audit, mask audit, review-priority list |
| Split manifest | `src/make_manifest.py` | tile manifest and leakage check |
| Baselines | `src/evaluation/baselines.py` | offset-corrected dNBR and pixel-RF predictions |
| Evaluation | `src/evaluation/run_evaluation.py` | `task5_metrics.csv`, `task5_thresholds.json` |
| Comparison | `src/compare.py` | comparison table, Table C, interpretation and figures |
| App | `src/task5_app.py` | interactive viewer and prediction maps |

Run the full-data pipeline only after making the Drive event tiles available locally. For example:

```bash
EVENTS_DIR=<path-to-algeria_processed>
python -m src.inventory --event_dir "$EVENTS_DIR" --data_meta data_meta \
  --splits task5_part1/splits/events_split.json --out task5_part1
python -m src.preprocess --event_dir "$EVENTS_DIR" --data_meta data_meta \
  --splits task5_part1/splits/events_split.json --out task5_part1/data/processed \
  --fig_dir task5_part1/figures
python -m src.mask_audit --event_dir "$EVENTS_DIR" --data_meta data_meta \
  --splits task5_part1/splits/events_split.json --out task5_part1/results \
  --fig_dir task5_part1/figures
python -m src.make_manifest --event_dir "$EVENTS_DIR" --data_meta data_meta \
  --splits task5_part1/splits/events_split.json --out task5_part1/data/processed
python -m src.evaluation.baselines --event_dir "$EVENTS_DIR" \
  --data_meta data_meta --splits task5_part1/splits/events_split.json \
  --out task5_part1/results/preds
python -m src.evaluation.run_evaluation --pred_root task5_part1/results/preds \
  --event_dir "$EVENTS_DIR" --splits task5_part1/splits/events_split.json \
  --out task5_part1/results/task5_metrics.csv \
  --thresholds task5_part1/results/task5_thresholds.json
python -m src.compare --metrics task5_part1/results/task5_metrics.csv \
  --event_dir "$EVENTS_DIR" --pred_root task5_part1/results/preds \
  --splits task5_part1/splits/events_split.json --out task5_part1/results \
  --fig_dir task5_part1/figures
```

Avoid directing synthetic-fixture outputs into the real results folder. The isolated offline fixture
builder is `python scripts/make_synthetic_event.py --all`; it intentionally creates synthetic data
for tests and development, and every output from it must retain that label.

## Data and prediction conventions

- The 12 bands are `[B01, B02, B03, B04, B05, B06, B07, B08, B09, B11, B12, B8A]`.
- Tile arrays use `X` for post-fire and `X_pre` for pre-fire Sentinel-2 DN values.
- Masks use 1 for burned, 0 for unburned and 255 for unknown/invalid. Unknown pixels are excluded
  from metrics.
- The event split is fixed by event: A+B train, C validation, D test.
- The reference masks are provisional dNBR-derived labels, not independent official fire perimeters.

The offline demo input can be loaded with:

```python
import numpy as np
tile = np.load('task5_part1/app_samples/sample_event_D_jijel_2026.npz')
```

## Results in this checkout

`results/task5_metrics.csv`, `results/task5_tableC.csv` and `results/task5_baseline_comparison.csv`
contain the tracked full-event results. The Jijel test-event IoUs are 0.9639 for dNBR, 0.7928 for
pixel RF and 0.8400 for U-Net. The raw imagery is external, so the values have not been independently
recomputed in this checkout. Synthetic audit files from an earlier 12-tile run were removed from the
real-results directory to avoid mixing them with these tables.

## Tests and verification

The tests use local synthetic fixtures and do not need the Drive. The app smoke check uses real sample
assets. The most recent commands and their outcomes are in `VERIFICATION.md`.
