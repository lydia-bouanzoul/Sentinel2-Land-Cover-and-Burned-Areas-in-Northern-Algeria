# Task 5 part 1 (student 1): shared evaluator, baselines and demo application

This package is the student 1 half of Task 5. It completes the part that `src/segmentation/README.md`
refers to (`python -m src.evaluation.run_evaluation`, the demo `src/demo_predict.py` and `load_unet`)
and it is now fully tested on a fresh clone. The complete operating manual, the reworked artifacts and
the verification log are in [`task5_part1/`](../../task5_part1/README.md).

Status: **39 Part 1 tests** (`tests/test_task5_part1.py`) and **67 repository tests** pass, all on
synthetic events (no Drive data, no internet, no GPU). The whole A1-A9 pipeline runs on one command:

```bash
python scripts/make_synthetic_event.py --all      # ~3 min: A1-A9 + demo checkpoint + tests + VERIFICATION.md
```

## Files

| File | Content |
| --- | --- |
| `src/evaluation/metrics.py` | scoring functions: valid pixels, confusion counts, IoU/Dice/precision/recall, threshold choice, bootstrap CIs, burned hectares |
| `src/evaluation/evaluator.py` | event loading, threshold choice, event / macro_avg / pooled rows, CSV / JSON outputs |
| `src/evaluation/run_evaluation.py` | evaluator command line (`python -m src.evaluation.run_evaluation`) |
| `src/evaluation/baselines.py` | offset-corrected dNBR and pixel Random Forest, in the shared prediction format |
| `src/evaluation/synthetic.py` | synthetic fire events (same format as the real ones) for tests and the demo |
| `src/inventory.py`, `src/preprocess.py`, `src/mask_audit.py`, `src/make_manifest.py` | A1-A4 of Part 1 |
| `src/compare.py` | A8 comparison tables and figures |
| `src/demo_predict.py` | A9 prediction contract `predict_tile` + demo CLI |
| `src/task5_app.py` | A9 Tkinter application (`--selftest`, `--gui-test`, window) |
| `src/resnet_stub.py` | `load_unet(path)` of the hand-off contract |
| `tests/test_task5_part1.py` | 39 tests on synthetic events |

## Scoring contract (the same for every method)

- Reference: `mask_manual` when the event has one, else `mask` (0 unburned, 1 burned, 255 ignore).
- Valid pixels: reference != 255 AND no band with DN 0 on either date. Nodata pixels never count.
- Threshold: probability predictions are swept on the VALIDATION events only, grid 0.10 to 0.90
  step 0.05, highest pooled validation IoU; hard-mask predictions (dNBR) keep their stored threshold
  (0.27). The test events are never used to choose a threshold.
- Output rows: one per event, then `macro_avg` (mean of the per-event values) and `pooled` (all valid
  pixels of the split together); event rows carry tile-bootstrap 95 % CIs for IoU and Dice.
- The CSV columns are exactly those of `results/task5_unet_shared_evaluator_metrics.csv`, and the
  thresholds JSON the format of `results/task5_unet_shared_evaluator_thresholds.json`.

Prediction folders follow the hand-off format (notebook cell 14 of student 2):
`<root>/preds_<method>/<event>.npz` with `prob` float16 `[n, 64, 64]` (tile i = row i of
`<event>.npz`), or `mask` uint8 for hard predictions.

## Commands

Bundled synthetic project (default, works on a fresh clone):

```bash
python -m src.evaluation.run_evaluation
python -m src.demo_predict --selftest
python -m src.task5_app --selftest
```

Real Drive events (Colab):

```bash
python -m src.evaluation.baselines --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
    --splits splits/events_split.json --out /content/drive/MyDrive/task5/preds_baselines
python -m src.evaluation.run_evaluation --pred_root /content/drive/MyDrive/task5/preds_baselines \
    --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
    --splits splits/events_split.json --out results/metrics.csv --thresholds results/thresholds.json
python -m src.demo_predict --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
    --event event_D_jijel_2026 --checkpoint models/unet_best.pt \
    --rf_model /content/drive/MyDrive/task5/preds_baselines/models/pixel_rf.joblib \
    --methods unet dnbr rf --out figures/demo.png
```

`predict_tile` is the entry point the application was promised:

```python
import numpy as np
from src.demo_predict import predict_tile

z = np.load('event_D_jijel_2026.npz')
out = predict_tile(z['X'][:4], methods=('unet',), checkpoint='models/unet_best.pt', threshold=0.55)
out['unet']['proba'].shape, out['unet']['mask'].shape, out['unet']['threshold']
# ((4, 64, 64), (4, 64, 64), 0.55)
```

'unet' goes through `src.segmentation.predict.Segmenter` (the student 2 inference API), so the demo
and the scored runs share exactly the same network path; `src/resnet_stub.py` keeps `load_unet` for
code written against the hand-off zip.

## The two baselines

| Baseline | Input | Prediction |
| --- | --- | --- |
| dNBR >= 0.27, offset-corrected (Key & Benson, 2006) | pre + post | hard mask; offset from `data_meta/<event>.json` (or recomputed from far-from-burn pixels); invalid -> 255 |
| Pixel Random Forest | post only | probability; 12 bands + NBR + NDVI + NDWI + NDBI per pixel (16 features), 200 trees, balanced training on the automatic dNBR masks of events A + B |

## Tests

`tests/test_task5_part1.py`, 39 tests, all passing. They cover A1-A9, the evaluator library and
command line, the prediction contract, `load_unet` vs `Segmenter`, the mask fixes (uint16 NBR,
`correct_mask` without `d`), the demo figure and both command lines, the GUI self-test and a GUI
construction test under Xvfb. Together with the student 2 suites: `python -m pytest tests/ -q`
(67 tests).
