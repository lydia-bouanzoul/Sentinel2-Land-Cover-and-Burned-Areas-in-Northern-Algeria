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
scripts/
  check_leakage.py  run after every data change; exits with an error if a split leaks
splits/             frozen splits (never edit by hand)
  eurosat_splits.csv       one row per EuroSAT file: split + 1 %/10 % budgets for seeds 0, 1, 2
  norm_stats.json          per-band mean/std on EuroSAT TRAIN only
  events_split.json        fire events: train A+B, val C, test D
  events_loeo.json         leave-one-event-out folds (final segmentation scores)
  algeria_test_boxes.json  boxes reserved for the Algerian test set (excluded from SSL pretraining)
  algeria_testset.csv      labelled Algerian test patches
data_meta/          one JSON per fire event: dates, box, source, dNBR offset, burned fraction, mask quality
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
Masks: dNBR = NBR(pre) - NBR(post), offset-corrected, threshold 0.27 (Key and Benson, 2006); val and test masks are hand-corrected.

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


## Task 5 — Burned-Area Segmentation (Part 1, Student 1)

Full baseline pipeline (A1–A9): preprocessing and mask audit, event-safe splits, dNBR thresholding (Key & Benson, 0.27 frozen on validation), pixel-level Random Forest, the shared evaluation framework used by Part 2, and a Streamlit demo with four bundled sample tiles.

```bash
cd task5_part1
pip install -r requirements.txt
python -m src.demo_predict
streamlit run app/streamlit_app.py
```

The full reproduce-in-order recipe is in [task5_part1/README.md](task5_part1/README.md). The report is [Task 5 Part 1 Report Burned-Area Baselines dNBR RF and Shared Evaluation.pdf](rapport_files/Task%205%20Part%201%20Report%20Burned-Area%20Baselines%20dNBR%20RF%20and%20Shared%20Evaluation.pdf). Large source data and generated model and prediction files are excluded from git; configure `T5_DRIVE` as described in the package README for the full pipeline.
