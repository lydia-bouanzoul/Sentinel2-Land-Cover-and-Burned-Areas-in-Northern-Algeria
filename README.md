# Sentinel-2 Land Cover and Burned Areas in Northern Algeria

Master 2 I2A, Pattern Recognition project (UMBB). Self-supervised land-cover recognition on EuroSAT with
1 %, 10 % and 100 % of labels, transfer to Algerian terrain, and burned-area segmentation of Algerian wildfires.

## Repository layout

```
notebooks/
  Part1_Dataset_Preprocessing.ipynb        EuroSAT download, frozen split, label budgets, fire events v1
  Part1b_Task1_complete.ipynb              fire events v2, hand-corrected masks, unlabelled Algerian
                                           Level-1C patches, Algerian land-cover test set
src/
  bands.py          band order (B8A is LAST in EuroSAT files), class lists, shared classes for transfer
  datasets.py       EuroSATDataset, BurnedAreaDataset, UnlabeledTilesDataset: everyone loads data here
  masks.py          NBR, dNBR with seasonal offset, burned masks, hand-correction tools, mask quality
  fire_events.py    download + tile one fire event (Sentinel-2 L2A, Planetary Computer)
  algeria_tiles.py  unlabelled Algerian L1C patches + WorldCover hints (Google Earth Engine)
  labeler.py        click-to-label tool for the Algerian test set, Cohen's kappa
  evaluation/       T5 part 1: shared evaluator, dNBR + pixel RF baselines, synthetic events
  inventory.py      T5 part 1 A1: data inventory, event list, DATA_GAPS.md
  preprocess.py     T5 part 1 A2: alignment checks, valid masks, norm stats, QA previews
  mask_audit.py     T5 part 1 A3: label audit, review priority, QC montage
  make_manifest.py  T5 part 1 A4: frozen manifest + leakage check
  compare.py        T5 part 1 A8: comparison tables, Table C, figures, notes
  demo_predict.py   T5 part 1 A9: predict_tile contract + demo CLI
  task5_app.py      T5 part 1 A9: Tkinter demo app (--selftest, --gui-test, window)
  task5_common.py   T5 part 1 shared helpers (paths, valid masks, dNBR, RGB, overlays)
  resnet_stub.py    T5 part 1: load_unet of the hand-off contract
scripts/
  check_leakage.py  run after every data change; exits with an error if a split leaks
  make_synthetic_event.py   build the synthetic T5 part 1 project and run A1-A9 end to end
  download_real_events.py   re-download the 4 fire events from Planetary Computer (real data)
  retrain_real_models.py   retrain the demo checkpoint and pixel RF on the real events
splits/             frozen splits (never edit by hand)
  eurosat_splits.csv       one row per EuroSAT file: split + 1 %/10 % budgets for seeds 0, 1, 2
  norm_stats.json          per-band mean/std on EuroSAT TRAIN only
  events_split.json        fire events: train A+B, val C, test D
  events_loeo.json         leave-one-event-out folds (final segmentation scores)
  algeria_test_boxes.json  boxes reserved for the Algerian test set (excluded from SSL pretraining)
  algeria_testset.csv      labelled Algerian test patches
data_meta/          one JSON per fire event: dates, box, source, dNBR offset, burned fraction, mask quality
tests/              pytest on synthetic data (no Drive needed): python -m pytest tests -q
```

Data files (`.npz`, several GB) live on the team Google Drive in `MyDrive/pattern_recognition/`, not in git.

## Data

| Data | Product | Size | Use |
| --- | --- | --- | --- |
| EuroSAT MS (Helber et al., 2019) | Sentinel-2 L1C, 13 bands, 64x64 | 27,000 patches, 10 classes | land cover, label budgets |
| Unlabelled northern Algeria | Sentinel-2 L1C, 13 bands, 64x64 (Earth Engine) | ~30,000 patches, 250 boxes, spring + summer 2023 | self-supervised pretraining, domain gap |
| Algerian land-cover test set | same as above, labelled by two team members | 400-600 patches, 6 shared classes | transfer test (RQ2) |
| Fire events | Sentinel-2 L2A, 12 bands (Planetary Computer) | 4 events, ~480 tiles each | burned-area segmentation (RQ3) |

Fire events: Tizi Ouzou (Aug 2021), Bejaia (Jul 2023), El Tarf (Aug 2022), Jijel (Aug 2026).
Masks: dNBR = NBR(pre) - NBR(post), offset-corrected, threshold 0.27 (Key and Benson, 2006); the tracked event metadata records provisional dNBR-derived masks, with no hand edits currently recorded.

## Splits (frozen)

- EuroSAT: stratified 70 / 10 / 20 (train 18,900, val 2,700, test 5,400), seed 42. Label budgets 1 % (191) and 10 % (1,890) x 3 seeds.
- Fire events: split by event, never by tile (neighbouring pixels are nearly identical).
- Algerian test boxes never enter self-supervised pretraining.

## Quick start

```python
import sys; sys.path.insert(0, '/content/repo')
from src.datasets import EuroSATDataset, BurnedAreaDataset
NPZ = '/content/drive/MyDrive/pattern_recognition/eurosat_processed/eurosat_ms.npz'
train = EuroSATDataset(NPZ, 'splits/eurosat_splits.csv', 'splits/norm_stats.json',
                       split='train', budget=0.01, seed=0, augment=True)
fires = BurnedAreaDataset('/content/drive/MyDrive/pattern_recognition/algeria_processed',
                          'splits/events_split.json', split='train')
```

```bash
python scripts/check_leakage.py
```


## Task 5 part 1 (student 1)

The student 1 half of Task 5 is in `src/` and `task5_part1/`: data inventory, preprocessing, mask audit,
frozen manifest, dNBR and pixel Random Forest baselines, the shared evaluator, comparison tables and the
demo application. The full real event tiles are on the team Drive; the clone includes small real sample
tiles for the offline app and tracked full-event result tables. The synthetic fixture is generated on
demand into `synthetic_data/` and is not the source of the real-event tables. On a fresh clone:

```bash
python scripts/make_synthetic_event.py --all      # isolated synthetic fixture under synthetic_data/
python -m pytest tests/test_task5_part1.py -q
python -m src.task5_app --selftest                 # headless check on real sample tiles
python -m src.task5_app                            # Tkinter demo (standard library, no Streamlit)
```

`task5_part1/README.md` is the operating manual (prediction contract, real-data commands, and the list of
faults of the previous Part 1 branch that this rework fixes). U-Net inference goes through the same
`Segmenter` API as the student 2 runs. The current report is [task5_part1/REPORT.md](task5_part1/REPORT.md);
the earlier PDF is retained as an archival submission in
[rapport_files](rapport_files/Task%205%20Part%201%20Report%20Burned-Area%20Baselines%20dNBR%20RF%20and%20Shared%20Evaluation.pdf).
Large source data and generated model and prediction files are excluded from git; point the pipeline at
a local copy of the Drive event folder as described in the package README.
