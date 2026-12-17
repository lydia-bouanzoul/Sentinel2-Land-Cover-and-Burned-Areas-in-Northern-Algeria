# Sentinel-2 Land Cover and Burned Areas in Northern Algeria

Master 2 I2A, Pattern Recognition module (RFVI), Faculty of Sciences, UMBB. Proposal B, group 23.
Defense: 17 December 2026.

Can a pattern recognition pipeline trained on European Sentinel-2 labels work in northern Algeria, and how
much do self-supervised learning, ensembles and segmentation networks help when labels are scarce?

**Final report:** [`rapport_files/Rapport_#ID23.pdf`](rapport_files/) (19 pages). Each task also has its own
detailed report in `rapport_files/`.

## Main results

| Question | Result |
| --- | --- |
| **RQ1. Label efficiency** (EuroSAT, 10 classes) | With 1% of the labels (191 patches), our 13-band SimCLR encoder reaches **0.912 macro-F1**, against 0.832 for the best classical model (+8 points) and 0.752 for the same network trained from scratch. Significant for all 3 seeds (McNemar, Holm). The gap shrinks to 3 points at 10% and 0.7 at 100%. |
| **Ensembles** | Averaging 4 models adds only 0.5 points over its best member; out-of-fold stacking is 3 points worse than averaging at 1%. Out-of-bag error matches the validation error to within 1 to 2 points. |
| **RQ2. Transfer to Algeria** (338 hand-labelled patches) | Every method falls to **0.41 to 0.55 macro-F1**, with no significant difference between methods. Forest is almost never recognised (recall at most 0.14): Algerian forest has a median NDVI of 0.34 against 0.72 in EuroSAT. |
| **RQ3. Burned areas** (held-out Jijel 2026 fire) | U-Net with ImageNet start: **0.851 IoU** from the post-fire image only, against 0.806 for the Task 2 pixel Random Forest in the shared Task 6 evaluation. A paired test on 9 runs confirms the U-Net wins on every run (+2.1 to +5.4 IoU points, all 95% intervals above zero). |

The Task 5 Part 1 pipeline reports its separate pixel-RF baseline as 0.7928 in `task5_part1/results/task5_tableC.csv`; the Task 6 comparison above uses Task 2's pixel-RF predictions.

## Team

| Task | Role | Member |
| --- | --- | --- |
| 1 | Data: downloads, frozen splits, Algerian test set, fire masks, leakage checks | Charef Wissam |
| 2 | Classical baseline: descriptors, SVM, Random Forest, pixel Random Forest | Bouanzoul Lydia |
| 3 | Learned representations: SimCLR pretraining, probes, fine-tuning, reference encoders | Tarchoune Aicha |
| 4 | Ensembles: bagging with OOB, XGBoost, averaging, stacking | Takherroubt Manel |
| 5 | Segmentation: dNBR and pixel baselines, U-Net, demonstration application | Merdas Manel |
| 6 | Evaluation: shared metrics, significance tests, domain gap, final tables | Kherchouche Mohamed Wassime |

## Data

| Data | Product | Size | Licence | Use |
| --- | --- | --- | --- | --- |
| EuroSAT MS (Helber et al., 2019) | Sentinel-2 L1C, 13 bands, 64 x 64 px | 27,000 patches, 10 classes | MIT; Copernicus data free and open | Land cover, label budgets |
| Unlabelled northern Algeria | Sentinel-2 L1C, 13 bands (Google Earth Engine), spring + summer 2023 composites | 25,600 patches from 200 areas | Copernicus, free and open | Self-supervised pretraining, domain gap |
| Algerian land-cover test set | Same imagery, labelled by two annotators (kappa 0.448) | 338 patches, 6 shared classes | Team-made | Transfer test (RQ2) |
| Fire events | Sentinel-2 L2A, 12 bands (Microsoft Planetary Computer) | 4 events, 1,914 tiles of 64 x 64 px | Copernicus, free and open | Burned-area segmentation (RQ3) |

Fire events: A Tizi Ouzou (Aug 2021) and B Bejaia (Jul 2023) for training, C El Tarf (Aug 2022) for
validation, D Jijel (Aug 2026) for testing. Masks: dNBR = NBR(pre) - NBR(post), corrected for seasonal
drying, thresholded at 0.27 (Key and Benson, 2006), cleaned. The masks are automatic (no hand corrections).

The large data files (`.npz`, several GB) are on the team Google Drive in `MyDrive/pattern_recognition/`,
not in git. Everything that defines the data (splits, event metadata, normalisation statistics) is in git.

## Frozen splits

- **EuroSAT:** stratified 70 / 10 / 20 (train 18,900, val 2,700, test 5,400), seed 42. Label budgets
  1% (191) and 10% (1,890), each with seeds 0, 1, 2.
- **Fire events:** split by event, never by tile (neighbouring pixels are nearly identical).
- **Algerian test areas** (50 areas and 10 water sites) never enter self-supervised pretraining; pretraining
  areas stay at least about 5 km from every fire.
- Hyperparameters are tuned inside each label budget (1%, 10%) or on validation (100%); each test set is
  used once.

Check after any data change (it exits with an error if a split leaks):

```bash
python scripts/check_leakage.py
```

## Repository layout

```
notebooks/                         one notebook per task, with outputs (run in Google Colab)
  Part1_Dataset_Preprocessing.ipynb    Task 1: EuroSAT download, frozen split, label budgets
  Part1b_Algeria_tiles_and_testset.ipynb
  Task1_complete.ipynb                 Task 1: fire events, unlabelled Algerian patches, Algerian test set
  Task2_classical_baseline.ipynb       Task 2: 106 descriptors, SVM, Random Forest, pixel Random Forest
  Task3_SSL_representations.ipynb      Task 3: SimCLR runs A and B, autoencoder, ImageNet, SSL4EO-S12
  Task4_v2_fix_and_rerun.ipynb         Task 4: bagging, XGBoost (fixed 400 trees), averaging, stacking
  Task5_Student2_UNet.ipynb            Task 5: U-Net, 27 runs (3 starts x 3 seeds x 3 data fractions)
  Task6_evaluation.ipynb               Task 6: final tables, significance tests, domain gap
src/
  bands.py           band order (B8A is LAST in EuroSAT files), class lists, shared classes for transfer
  datasets.py        EuroSATDataset, BurnedAreaDataset, UnlabeledTilesDataset
  masks.py           NBR, dNBR with seasonal offset, burned masks, mask quality
  fire_events.py     download and tile one fire event (Sentinel-2 L2A, Planetary Computer)
  algeria_tiles.py   unlabelled Algerian L1C patches + WorldCover hints (Google Earth Engine)
  labeler.py         click-to-label tool for the Algerian test set, Cohen's kappa
  features_classical.py, classical.py   Task 2 descriptors and classifiers
  resnet18_ms.py     13-band ResNet-18 used by SimCLR and the U-Net encoder
  ensembles/         Task 4: run_ensembles.py
  segmentation/      Task 5: U-Net, training loop, Segmenter inference API
  evaluate.py        shared metrics (macro-F1, IoU, confusion matrices)
  stats.py           Task 6: McNemar, Holm, paired and tile bootstrap, domain classifier
  evaluation/        Task 5 part 1: shared segmentation evaluator, dNBR and pixel RF baselines
  inventory.py, preprocess.py, mask_audit.py, make_manifest.py, compare.py   Task 5 part 1 pipeline
  demo_predict.py, task5_app.py, task5_common.py, resnet_stub.py              demonstration application
scripts/
  check_leakage.py           leakage checks on every split
  download_real_events.py    re-download the 4 fire events from Planetary Computer
  retrain_real_models.py     retrain the demo checkpoint and pixel RF on the real events
  make_synthetic_event.py    small synthetic fixture for offline tests only
splits/                      frozen splits (never edit by hand)
  eurosat_splits.csv         one row per EuroSAT file: split + 1% / 10% budgets for seeds 0, 1, 2
  norm_stats.json            per-band mean / std on EuroSAT TRAIN only
  events_split.json          fire events: train A + B, val C, test D
  events_loeo.json           leave-one-event-out folds
  algeria_test_boxes.json    areas reserved for the Algerian test set
  algeria_testset.csv        labelled Algerian test patches
data_meta/                   one JSON per fire event: dates, area, sources, dNBR offset, burned share
configs/                     training settings (task5_unet.json)
results/
  results.csv                every run: task, method, budget, seed, metric, value
  task2_* ... task5_*        per-task tables and logs (task5_runs/: the 27 U-Net runs)
  final6/                    Task 6 final tables (A, B, C, significance, U-Net vs RF, domain gap, key numbers)
figures/                     figures of every task (finals6/: the final evaluation)
task5_part1/                 Task 5 part 1: baselines, results, report, demo app and its sample tiles
  results/unet_runs/         9 retrained U-Net runs (checkpoints + Jijel predictions) used by Task 6
tests/                       pytest on small synthetic data, no Drive needed
rapport_files/               final report and one detailed report per task
```

## Reproducing the results

The notebooks run in Google Colab with the team Drive mounted. Run them in task order: each task reads
the frozen splits and the outputs of the tasks before it.

1. **Task 1** builds the data and the splits (once; the results are already on the Drive and in `splits/`).
2. **Tasks 2, 3, 4 and 5** train the models; each writes its predictions to the Drive and its scores to
   `results/`.
3. **Task 6** (`Task6_evaluation.ipynb`, Runtime then Run all) recomputes metrics from available predictions, uses task logs where source predictions are unavailable, and writes final tables to `results/final6/`. Its nine full-fraction U-Net predictions are tracked in `task5_part1/results/unet_runs/`; the source event arrays and some other task predictions remain on Drive.

Install and test locally:

```bash
pip install -r requirements.txt
python scripts/check_leakage.py
python -m pytest tests -q
```

## Demonstration application

A desktop application (Tkinter) shows a Jijel fire tile with the post-fire image, the reference mask and the
predictions of dNBR, the pixel Random Forest and the U-Net, with their IoU. Bundled sample tiles let it run
without internet:

```bash
python -m src.task5_app --selftest    # headless check (local event data, or bundled real samples)
python -m src.task5_app               # open the window
```

Details (prediction contract, real-data commands) are in [`task5_part1/README.md`](task5_part1/README.md).

## Known limitations

- Burned-area masks come from a dNBR threshold, not field surveys; dNBR scores are therefore an upper bound.
- Only four fire events; the Algerian test set is small (25 to 80 patches per shared class).
- The paired U-Net test uses 9 retrained runs, which reproduce the original Task 5 scores to within 1 point.
