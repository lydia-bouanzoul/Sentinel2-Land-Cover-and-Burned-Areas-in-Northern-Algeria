# Task 5 part 1 — real fire-event data and evaluation

This package documents the real Sentinel-2 burned-area work for four Algerian fire events. The
metadata in the repository's `data_meta/` directory records verified event sources, acquisition
windows, tile counts and processing statistics. The full event tile archives are kept in the team
Google Drive because they are too large for GitHub. This repository contains small real sample tiles
for the app, not the complete 1,914-tile dataset.

## Data and results

The event counts in `data_meta/` and `task5_part1/event_list.csv` are 484 tiles for Tizi Ouzou 2021,
484 for Bejaia 2023, 462 for El Tarf 2022 and 484 for Jijel 2026. The corresponding metadata records
identify the Sentinel-2 L2A product and the public fire-event source for each event. Full tiles are
available in the team's Drive folder `MyDrive/pattern_recognition/algeria_processed/`; do not copy
the old code from Drive's `repo_files/` folder into this repository.

The tracked evaluation tables are the real-event results for those tile counts. The held-out Jijel
test results in `results/task5_tableC.csv` are:

| Method | IoU | Dice | Precision | Recall |
|---|---:|---:|---:|---:|
| dNBR >= 0.27 (pre + post) | 0.9639 | 0.9816 | 0.9804 | 0.9829 |
| Pixel RF (post only) | 0.7928 | 0.8844 | 0.9688 | 0.8135 |
| U-Net (student 2) | 0.8400 | 0.9130 | 0.9598 | 0.8706 |

These results are stored in GitHub; the full imagery and masks needed to rerun the complete evaluation
are not. Stale audit tables and synthetic QC/demo figures have been removed rather than presented as
real-event outputs. The dNBR-derived reference masks are provisional, so dNBR scores should not be
read as an independent accuracy assessment.

`task5_part1/app_samples/` contains three real 64×64 sample tiles for each event plus compact demo
models. They exercise the app on a fresh clone, but they do not replace the complete event archives.
The app reports the sample source and marks these tiles as real Sentinel-2 data.

## Reproducing the full event run

Point the commands at a local copy of `algeria_processed/` from the team Drive. Keep the Drive's old
`repo_files/` code out of this repository.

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
```

The baseline, evaluator and comparison commands are listed in `README.md`. They should only be run
after the full event tiles are available locally; generated real-data reports must not be replaced by
outputs from `scripts/make_synthetic_event.py`.

## Offline checks

The repository test suite uses small synthetic fixtures so it can run without Drive access. The app's
headless self-test uses the real sample tile assets. Test results for this checkout are recorded in
`VERIFICATION.md`; they do not claim that the complete Drive dataset was reprocessed here.

The synthetic-data builder remains available for isolated development and CI. Its outputs are
synthetic by design and must remain clearly labeled as such.
