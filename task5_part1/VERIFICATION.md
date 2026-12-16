# Task 5 part 1 verification

Verification of the repository checkout on 2026-12-16. These checks cover the tracked metadata,
results and fresh-clone app assets; the full event archives are external and were not reprocessed here.

## Data provenance checks

- `event_list.csv` records real Sentinel-2 L2A data; its source, tile counts and offsets match the
  corresponding verified root `data_meta/*.json` records. It omits the synthetic-fixture flag column.
- The counts in `task5_metrics.csv` are 484/484/462/484; the Jijel Table C values are dNBR IoU
  0.9639, pixel-RF IoU 0.7928 and U-Net IoU 0.8400.
- The full Drive tiles are not present in the checkout, so a fresh full-data inventory, preprocessing,
  mask audit, manifest or metrics run was not possible. The previous synthetic audit files were
  removed from the real results directory.

## Executed checks

| Check | Result |
|---|---|
| `python -m pytest tests -q` | PASS — 68 passed, 1 skipped, 33 warnings in 156.40s on scikit-learn 1.6.1. The skipped test requires Xvfb, which is not installed here. |
| `python -m pytest tests/test_task5_part1.py -q` | PASS — 40 passed, 1 skipped, 13 warnings in 93.41s on the app's pinned scikit-learn 1.5.2. |
| `python -m src.task5_app --selftest --event <event>` | PASS — all four real sample events; U-Net, dNBR and pixel RF predicted and rendered a panel for each. JSON reports `source: samples` and `synthetic: false`. |
| `python -m src.task5_app --gui-test` | PASS — GUI constructed and destroyed cleanly on Windows. |
| Full-data pipeline | NOT RUN — full event archives are external to this checkout. |

Single-tile sample IoUs from the app smoke checks (U-Net / dNBR / pixel RF): A 0.736 / 0.904 / 0.684;
B 0.829 / 0.919 / 0.856; C 0.871 / 0.990 / 0.872; D 0.821 / 0.910 / 0.653. These are smoke-test
outputs and must not be confused with the full-event metrics in `results/task5_tableC.csv`.

The app uses the bundled Random Forest saved with scikit-learn 1.5.2, so
`task5_part1/requirements.txt` pins that version. The full-repository run on 1.6.1 completed but
reported model-version warnings. The Task 5 suite and app smoke check on 1.5.2 completed without those
warnings. PyTorch still emits `torch.load` future warnings during checkpoint loading.
