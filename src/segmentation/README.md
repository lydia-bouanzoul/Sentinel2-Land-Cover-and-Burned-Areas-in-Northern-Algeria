# Task 5, student 2: U-Net for burned-area segmentation

Model README for Task 5 (plan steps B1 to B10). It describes the network, how it was trained, the checkpoints, the
inference API used by the application, the results obtained so far and the known limits.

Status on 2026-12-13: B1 to B9 done (model, training of the three variants, threshold, inference API, single
scoring of the test event, error analysis), plus the same training with 25 % and 50 % of the training tiles, and
the probability maps and demo checkpoint handed to student 1. All numbers below come from the run files listed
in [Files](#files).

## Files

| File | Content |
| --- | --- |
| `src/segmentation/unet.py` | U-Net, the three encoder initialisations, weight-loading report |
| `src/segmentation/losses.py` | soft Dice + weighted BCE on valid pixels |
| `src/segmentation/train.py` | training loop, early stopping, validation threshold (command line) |
| `src/segmentation/predict.py` | inference API `Segmenter` and scoring of finished runs on one event (command line) |
| `src/segmentation/errors.py` | B9 error analysis of the saved test predictions: tables and figures (command line) |
| `configs/task5_unet.json` | every training setting |
| `tests/test_segmentation.py` | 22 tests on synthetic data (no Drive needed) |
| `tests/test_errors.py` | 6 tests of the error analysis on synthetic events |
| `notebooks/Task5_Student2_UNet.ipynb` | Colab notebook with outputs: tests, data check, the 27 runs, validation and test tables, error analysis (cells 12, 13), hand-off to student 1 (cell 14), check of the test mask on water (cell 15) |

Run folders (Drive, not in git): `MyDrive/task5/runs/main/<model>_seed<seed>_frac<fraction>/` (fraction 0.25, 0.5
or 1.0) with

| File | Content |
| --- | --- |
| `config.json` | settings of the run, plus the number of train / val tiles and the BCE `pos_weight` used |
| `init_report.json` | weight-loading report: source of the encoder weights, how many were copied, adapted, skipped |
| `history.csv` | one row per epoch: train / val loss, val IoU, Dice, precision, recall at 0.5, learning rate |
| `summary.json` | best epoch, validation threshold and validation scores at that threshold |
| `best.pt` | checkpoint (gitignored) |
| `pred_event_D_jijel_2026.npz` | test predictions (gitignored), see [Inference](#inference-api-b8) |

The historical 27-run Drive folders above remain outside Git. A separate curated set of nine fresh full-data retrains, including checkpoints and Jijel predictions, is published in `task5_part1/results/unet_runs/`; the source event arrays remain in team Drive storage. See that directory's README for provenance and the distinction from historical result tables.

Copies in the repository (small historical summaries only; other historical checkpoints and predictions stay on Drive):

| File | Content |
| --- | --- |
| `results/task5_unet_val.csv` | validation C scores of the 27 runs at their own threshold |
| `results/task5_unet_test_D.csv` | test D scores of the 27 runs, scored once |
| `results/task5_unet_results_log.csv` | the same scores in the team results schema (`src.evaluate.RESULT_FIELDS`), one validation and one test row per run |
| `results/task5_unet_error_stats_D.csv` | B9 error figures per run (see [Error analysis](#error-analysis-on-the-test-event-b9)) |
| `results/task5_unet_error_agreement_D.json` | how often the 9 main runs make the same error |
| `results/task5_unet_shared_evaluator_metrics.csv`, `results/task5_unet_shared_evaluator_thresholds.json` | the 9 main runs and the demo model scored by the student 1 evaluator (see [Against the baselines](#against-the-baselines-of-student-1-test-d)) |
| `results/task5_runs/<run>/` | `config.json`, `init_report.json`, `history.csv`, `summary.json` of each of the 27 runs |
| `figures/task5_unet_error_map_D.png`, `figures/task5_unet_tiles_D.png`, `figures/task5_unet_learning_curves.png` | B9 figures |

## Data and split

Fire events from `splits/events_split.json` (split by event, never by tile):

| Role | Event |
| --- | --- |
| train | A Tizi Ouzou 2021, B Bejaia 2023 |
| validation | C El Tarf 2022 |
| test | D Jijel 2026 |

Tiles: Sentinel-2 L2A, 64 x 64 pixels at 10 m, 12 bands in `src.bands.BANDS_12` order
(B01, B02, B03, B04, B05, B06, B07, B08, B09, B11, B12, B8A), stored as integer DN (reflectance x 10000).
Masks: 0 unburned, 1 burned, 255 ignore. Training uses the automatic dNBR mask (`mask`); validation and test are
scored on `mask_manual` (the hand-corrected mask, `mask` if an event has none).

**Input: post-fire bands only.** The masks are made from dNBR (pre-fire minus post-fire NBR), so a model given
both dates could learn to recompute dNBR instead of recognising burned surfaces.

**Normalisation:** each band is standardised with the mean and std of the training events A + B only
(`BurnedAreaDataset`). These 12 means and stds are saved in every checkpoint and applied by the inference API.

## Architecture

One network for the three variants (`UNet` in `unet.py`): a 64 x 64 tile in, a 64 x 64 probability map out.

- Encoder: ResNet-18 of Task 3 (`src.resnet18_ms.ResNet18`, 12 input channels, 3 x 3 stem with stride 2, no
  max-pool). Feature maps: 64 channels at H/2 (stem and layer1), 128 at H/4, 256 at H/8, 512 at H/16.
- Decoder: four blocks of two 3 x 3 convolutions + BatchNorm + ReLU, bilinear upsampling, skip connections from
  every encoder level.
- Full-resolution branch: one conv block on the input (32 channels) that feeds the last decoder block. The
  encoder never works at full resolution, and without this branch the mask could not follow 10 m pixel edges.
  This branch is randomly initialised in all three variants.
- Head: 1 x 1 convolution to one logit per pixel; sigmoid gives the probability of "burned".
- H and W must be multiples of 16.

## Encoder initialisation (the three variants)

Only the encoder's starting weights differ. Decoder, full-resolution branch and head always start random.

| Variant | Encoder start | Encoder learning rate |
| --- | --- | --- |
| `unet_scratch` | random (PyTorch default) | 1.0 x base |
| `unet_imagenet` | torchvision ResNet-18 `IMAGENET1K_V1` | 0.1 x base |
| `unet_simclr` | Task 3 SimCLR run B, file `simclr_B_encoder_12bands.pt` | 0.1 x base |

- ImageNet: every encoder weight is copied except the first convolution, which is adapted from 3 x 7 x 7 to
  12 x 3 x 3: the 7 x 7 kernel is average-pooled to 3 x 3 (rescaled by 49 / 9), B04, B03 and B02 take the R, G
  and B filters, the other nine bands take their mean, and the kernel is scaled by 3 / 12. The classifier
  (`fc`) is skipped.
- SimCLR: the Task 3 encoder is loaded whole; loading fails if any encoder weight is missing or unexpected, so a
  partly random encoder can never be reported as SimCLR. Task 3 pretrained it on EuroSAT and unlabelled
  Algerian patches (Sentinel-2 L1C, 13 bands) and exported a 12-band version without B10 (see the Task 3
  report).
- Each run writes what was loaded in `init_report.json` (plan step B6, weight-loading report).

## Training (B4 to B7)

All settings are in `configs/task5_unet.json`; the same values are used for the three variants.

| Setting | Value |
| --- | --- |
| Loss | BCE + soft Dice (weight 1), on valid pixels only (255 ignored) |
| BCE `pos_weight` | unburned / burned pixel ratio of the training tiles (recorded in each `config.json`) |
| Optimiser | AdamW, learning rate 1e-3 (decoder), weight decay 1e-4 |
| Schedule | cosine annealing over 60 epochs |
| Epochs | at most 60, early stop after 10 epochs with no gain in validation Dice |
| Batch | 32 tiles, mixed precision (float16) on GPU |
| Augmentation | random 90 degree rotation and horizontal flip (same on image and mask), no colour change |
| Model kept | epoch with the best validation Dice at threshold 0.5 |
| Seeds | 0, 1, 2 for each variant: 9 runs per training fraction, 27 in total |
| Training data | 100 % of the training tiles, then 25 % and 50 % (`train_fraction`): a fixed random subset per seed, the same for the three variants |

The 9 runs at 100 % took about 13 minutes in total on a Colab T4 GPU, the 18 runs at 25 % and 50 % about
20 minutes.

## Decision threshold

After training, the best checkpoint is reloaded and thresholds from 0.10 to 0.90 (step 0.05) are tried on the
validation event; the threshold with the highest validation Dice is saved in the checkpoint (`threshold`) and in
`summary.json`. The test event is never used to choose it. The chosen thresholds range from 0.35 to 0.75 for
the 100 % runs, and from 0.30 to 0.75 over all 27 runs.

## Checkpoints

`MyDrive/task5/runs/main/<model>_seed<seed>_frac1.0/best.pt`, for example
`unet_simclr_seed0_frac1.0/best.pt`. Keys: `model` (weights), `model_name`, `epoch`, `val`, `threshold`,
`val_at_threshold`, `bands`, `in_channels`, `norm` (`mean`, `std`), `config`, `init_report`.

## Results

Scores are computed over all valid pixels of the event together (not averaged per tile). Pixels marked 255
are ignored. Each run uses its own validation threshold.

### Validation, C El Tarf 2022 (280,702 burned pixels)

| Variant | Seed | Best epoch | Threshold | IoU | Dice | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ImageNet | 0 | 4 | 0.45 | 0.8973 | 0.9459 | 0.9521 | 0.9397 |
| ImageNet | 1 | 29 | 0.45 | 0.9109 | 0.9534 | 0.9544 | 0.9524 |
| ImageNet | 2 | 30 | 0.55 | 0.9145 | 0.9553 | 0.9605 | 0.9502 |
| scratch | 0 | 22 | 0.55 | 0.9073 | 0.9514 | 0.9520 | 0.9507 |
| scratch | 1 | 17 | 0.60 | 0.9098 | 0.9528 | 0.9620 | 0.9437 |
| scratch | 2 | 13 | 0.35 | 0.9069 | 0.9512 | 0.9569 | 0.9455 |
| SimCLR | 0 | 36 | 0.75 | 0.9130 | 0.9545 | 0.9622 | 0.9469 |
| SimCLR | 1 | 24 | 0.55 | 0.9130 | 0.9545 | 0.9597 | 0.9494 |
| SimCLR | 2 | 19 | 0.55 | 0.9113 | 0.9536 | 0.9554 | 0.9519 |

### Test, D Jijel 2026 (355,448 burned pixels), scored once after all training was finished

| Variant | Seed | Threshold | IoU | Dice | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| ImageNet | 0 | 0.45 | 0.8495 | 0.9187 | 0.9584 | 0.8821 |
| ImageNet | 1 | 0.45 | 0.8600 | 0.9248 | 0.9701 | 0.8834 |
| ImageNet | 2 | 0.55 | 0.8430 | 0.9148 | 0.9742 | 0.8623 |
| scratch | 0 | 0.55 | 0.8355 | 0.9104 | 0.9736 | 0.8549 |
| scratch | 1 | 0.60 | 0.8366 | 0.9110 | 0.9609 | 0.8660 |
| scratch | 2 | 0.35 | 0.8450 | 0.9160 | 0.9551 | 0.8800 |
| SimCLR | 0 | 0.75 | 0.8178 | 0.8998 | 0.9780 | 0.8331 |
| SimCLR | 1 | 0.55 | 0.8427 | 0.9146 | 0.9711 | 0.8644 |
| SimCLR | 2 | 0.55 | 0.8522 | 0.9202 | 0.9698 | 0.8754 |

### Mean and standard deviation over the 3 seeds (100 % of the training tiles)

| Variant | Val IoU | Val Dice | Test IoU | Test Dice | Test precision | Test recall |
| --- | --- | --- | --- | --- | --- | --- |
| ImageNet | 0.908 ± 0.009 | 0.952 ± 0.005 | 0.851 ± 0.009 | 0.919 ± 0.005 | 0.968 ± 0.008 | 0.876 ± 0.012 |
| scratch | 0.908 ± 0.002 | 0.952 ± 0.001 | 0.839 ± 0.005 | 0.912 ± 0.003 | 0.963 ± 0.009 | 0.867 ± 0.013 |
| SimCLR | 0.912 ± 0.001 | 0.954 ± 0.001 | 0.838 ± 0.018 | 0.912 ± 0.011 | 0.973 ± 0.004 | 0.858 ± 0.022 |

Reading:

- All three variants lose about 0.06 to 0.07 IoU from validation to test: the test event is a different fire,
  and the test score is the one to report.
- The differences between variants are small (at most 0.013 IoU on test) and of the same size as the spread
  between seeds. SimCLR was first on validation and ImageNet first on test. With three seeds and one test
  event, no variant can be called better than the others.
- On test, precision is high (0.96 to 0.98) and recall lower (0.83 to 0.88): most errors are burned pixels
  that the model misses, not false alarms.
- SimCLR seed 0 has the highest threshold (0.75) and the lowest test recall (0.833): a threshold chosen on a
  single validation event does not transfer reliably to another fire.

### Fewer training tiles (25 % and 50 %)

Same split, settings and seeds; only the share of training tiles changes. Mean ± standard deviation over the 3
seeds; the test event was scored once for the new runs.

| Training tiles | Variant | Val IoU | Test IoU | Test Dice | Test precision | Test recall |
| --- | --- | --- | --- | --- | --- | --- |
| 25 % | ImageNet | 0.894 ± 0.008 | 0.843 ± 0.013 | 0.915 ± 0.008 | 0.950 ± 0.019 | 0.883 ± 0.031 |
| 25 % | scratch | 0.899 ± 0.004 | 0.843 ± 0.012 | 0.915 ± 0.007 | 0.939 ± 0.012 | 0.892 ± 0.020 |
| 25 % | SimCLR | 0.888 ± 0.023 | 0.821 ± 0.034 | 0.902 ± 0.020 | 0.941 ± 0.028 | 0.866 ± 0.026 |
| 50 % | ImageNet | 0.908 ± 0.001 | 0.839 ± 0.010 | 0.912 ± 0.006 | 0.969 ± 0.002 | 0.862 ± 0.010 |
| 50 % | scratch | 0.907 ± 0.004 | 0.836 ± 0.010 | 0.911 ± 0.006 | 0.955 ± 0.008 | 0.871 ± 0.016 |
| 50 % | SimCLR | 0.903 ± 0.004 | 0.846 ± 0.003 | 0.917 ± 0.002 | 0.961 ± 0.000 | 0.876 ± 0.003 |
| 100 % | ImageNet | 0.908 ± 0.009 | 0.851 ± 0.009 | 0.919 ± 0.005 | 0.968 ± 0.008 | 0.876 ± 0.012 |
| 100 % | scratch | 0.908 ± 0.002 | 0.839 ± 0.005 | 0.912 ± 0.003 | 0.963 ± 0.009 | 0.867 ± 0.013 |
| 100 % | SimCLR | 0.912 ± 0.001 | 0.838 ± 0.018 | 0.912 ± 0.011 | 0.973 ± 0.004 | 0.858 ± 0.022 |

Reading:

- The SimCLR start does not help more when there are fewer training tiles. At 25 % it is the lowest and the
  most variable on test (0.821 ± 0.034); ImageNet and scratch are tied (0.843). At 50 % SimCLR is first
  (0.846), but within 0.01 IoU of the others.
- One run explains most of the SimCLR drop at 25 %: seed 1 reached its best validation Dice at epoch 2,
  did not improve for 10 epochs and stopped at epoch 12; its test IoU is 0.786 (the other two seeds: 0.853
  and 0.824).
- Training on 25 % instead of 100 % of the tiles changes the test IoU by at most 0.02 for every variant.
  A quarter of the two training events is still a few hundred tiles, so these runs do not reach a setting
  where masks are truly scarce: the idea that SSL helps most with few labels is not confirmed here, but it is
  not tested with very small label sets either.

### Against the baselines of student 1 (test D)

Every row below comes from the student 1 evaluator (`python -m src.evaluation.run_evaluation`): same split, same
provisional labels, same valid pixels (255 and pixels with DN 0 on either date left out), threshold chosen on
validation C from the same grid. Baselines from the student 1 report (2026-12-12). The U-Net probability maps were
scored with that evaluator on Colab on 2026-12-13 (notebook cell 14); U-Net rows: mean ± standard deviation over
the 3 seeds, 100 % of the training tiles.

> The reworked, tested student 1 package (A1-A9: data, labels, dNBR + pixel RF baselines, this evaluator,
> `predict_tile` demo and Tkinter app) is now in the repository: code in `src/`, deliverables in
> `task5_part1/`. It runs on a fresh clone with `python scripts/make_synthetic_event.py --all` and its own
> 39 tests (`tests/test_task5_part1.py`). See `task5_part1/README.md`. The `load_unet` hand-off loader is
> `src/resnet_stub.py`.

| Method | Input | Test IoU | Dice | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| dNBR >= 0.27, offset-corrected | pre + post | 0.964 | 0.982 | 0.980 | 0.983 |
| Pixel Random Forest | post only | 0.800 | 0.889 | 0.959 | 0.829 |
| U-Net ImageNet | post only | 0.851 ± 0.009 | 0.920 ± 0.005 | 0.968 ± 0.008 | 0.876 ± 0.012 |
| U-Net scratch | post only | 0.840 ± 0.005 | 0.913 ± 0.003 | 0.963 ± 0.009 | 0.868 ± 0.013 |
| U-Net SimCLR | post only | 0.838 ± 0.018 | 0.912 ± 0.011 | 0.973 ± 0.004 | 0.858 ± 0.022 |

The demo model (`unet`: the main run with the best validation IoU, ImageNet seed 2, val C IoU 0.9145, threshold
0.55) has test IoU 0.844, tile-bootstrap 95 % CI 0.811 to 0.870; the Random Forest 0.800, CI 0.767 to 0.828.

Reading:

- Each of the 9 main U-Net runs (lowest 0.818) is above the pixel Random Forest (0.800). With the same
  post-fire input, the U-Net gains about 0.04 to 0.05 IoU, mostly through recall (0.86 to 0.88 against 0.83).
- The two intervals above overlap a little. Each comes from its own bootstrap, so they show how precise each
  score is; they are not a test of the gap between the two methods.
- dNBR stays far above, but it is an upper bound, not a competitor: the labels were made from dNBR with the
  same threshold, and it also sees the pre-fire image.
- The evaluator picks the same thresholds as `src.segmentation.train` and gives 0.0004 to 0.0006 more IoU per
  run than the tables above, because it also leaves out pixels with DN 0. Per-run rows:
  `results/task5_unet_shared_evaluator_metrics.csv`.

### Error analysis on the test event (B9)

`src.segmentation.errors` (notebook cells 12 and 13) reads the saved test predictions of the 9 main runs, each at
its own validation threshold; nothing is predicted again or tuned. Notebook cell 15 checks the reference mask on
water. Tables: `results/task5_unet_error_stats_D.csv` (one row per run) and
`results/task5_unet_error_agreement_D.json`. Figures: `figures/task5_unet_error_map_D.png` (errors of the median
run, ImageNet seed 2, over the whole event, and how many runs err on each pixel), `figures/task5_unet_tiles_D.png`
(a typical tile, the tile with the most missed pixels, the tile with the most false alarms),
`figures/task5_unet_learning_curves.png`.

Numbers below: mean over the 3 seeds of each variant, given as ImageNet / scratch / SimCLR.

**Most errors are missed burned pixels**: 44.1k / 47.3k / 50.6k missed pixels (false negatives) against
10.5k / 11.8k / 8.5k false alarms.

Recall by dNBR class of the burned reference pixels (USGS severity classes):

| dNBR of the burned pixel | Share of burned pixels | ImageNet | scratch | SimCLR |
| --- | --- | --- | --- | --- |
| >= 0.66 (high) | 46.3 % | 0.992 | 0.991 | 0.991 |
| 0.44 to 0.66 (moderate-high) | 30.6 % | 0.919 | 0.907 | 0.899 |
| 0.27 to 0.44 (moderate-low) | 21.4 % | 0.602 | 0.579 | 0.554 |
| < 0.27 | 1.7 % | 0.385 | 0.402 | 0.319 |

Recall by size of the burned patch (4-connected burned region of the reference, over the whole event):

| Patch size | ImageNet | scratch | SimCLR |
| --- | --- | --- | --- |
| < 100 px | 0.26 | 0.22 | 0.21 |
| 100 to 1,000 px | 0.61 | 0.56 | 0.56 |
| 1,000 to 10,000 px | 0.32 | 0.29 | 0.27 |
| >= 10,000 px (94.4 % of burned pixels) | 0.905 | 0.897 | 0.888 |

- **Edges.** 43 % / 45 % / 42 % of the missed pixels lie within 2 pixels of the burn edge, where only 12.8 % of
  the burned pixels are.
- **Low severity.** Almost every strongly burned pixel is found; the misses are in the 0.27 to 0.44 class, near
  the dNBR threshold that made the labels. This is also the only class where the variants differ (0.60 / 0.58 /
  0.55).
- **False alarms** are on surfaces that already looked burned before the fire: about 90 % of them have a dNBR
  below 0.27 (no change), and their median pre-fire NBR is 0.04 / -0.03 / 0.01, against 0.28 for pixels
  correctly called unburned. With only the post-fire image, a dark bare surface looks like a burn scar (tile 237
  in the tile figure).
- **Agreement between the 9 runs.** 76,386 pixels are missed by at least one run: 31.7 % by all 9, 59.6 % by
  most (5 or more), 16.7 % by one run only. 23,680 pixels are false alarms in at least one run: 14.2 % by all,
  36.6 % by most, 31.9 % by one only. The misses are mostly the same for every model, so they come from the
  data more than from one training run.

**Open water labelled burned in the test mask.** The tile with the most missed pixels (331, 3,413 missed) is open
water: post-fire B08 38 DN and B03 622 DN, almost the same before the fire. NBR divides by B08 + B12, which is
near 0 on water, so dNBR is unstable there and passes 0.27 (median 0.45 on these pixels). Over event D, 29,084
pixels are water on both dates (NDWI = (B03 - B08) / (B03 + B08) > 0 before and after the fire); 9,471 of them are
labelled burned (2.7 % of the 355,448 burned pixels), in 10 tiles, most in 331, 353, 309 and 376. Every run calls
them unburned (8 runs miss 9,466 to 9,471 of them, ImageNet seed 0 misses 8,545), so they make about 20 % of all
missed pixels. With these water pixels left out, the test IoU of every run rises by about 0.022 (mean 0.873 /
0.861 / 0.860). This is a sensitivity check only: every test score reported in this README is on all pixels. These
tiles are a first target for the hand-correction of the test mask; the dNBR baseline agrees with the mask there
by construction.

Reading:

- The errors sit where the reference itself is least sure: moderate-low severity near the dNBR threshold, burn
  edges, small patches, and water where dNBR is unstable.
- No variant is better in every class. ImageNet keeps a small lead in the moderate-low class, which holds most
  of the missed pixels.

## Reproduce

In Colab (GPU), from the repository root, with the fire tiles on Drive:

```bash
# train one variant and seed (repeat for unet_scratch / unet_imagenet / unet_simclr and seeds 0 1 2)
python -m src.segmentation.train --config configs/task5_unet.json --model unet_simclr --seed 0 \
    --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
    --out /content/drive/MyDrive/task5/runs/main

# score the finished runs on the test event (done once)
python -m src.segmentation.predict --runs /content/drive/MyDrive/task5/runs/main/unet_*_frac1.0 \
    --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
    --event event_D_jijel_2026 --out /content/drive/MyDrive/task5/runs/main/results_test_D.csv

# B9 error analysis of the saved test predictions (tables and figures)
python -m src.segmentation.errors --runs /content/drive/MyDrive/task5/runs/main/unet_* \
    --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed \
    --event event_D_jijel_2026 --out /content/drive/MyDrive/task5/runs/main/error_analysis_D

# tests (no data needed)
python -m pytest tests/test_segmentation.py tests/test_errors.py -q
```

The SimCLR file path is in `configs/task5_unet.json` (`models.unet_simclr.checkpoint`); pass
`--simclr_checkpoint <path>` to use another copy. `--train_fraction` trains on a fixed random part of the
training tiles. The notebook runs all of this in order and skips runs that are already finished.

## Inference API (B8)

The application calls `Segmenter` and nothing else:

```python
import numpy as np
from src.segmentation.predict import Segmenter

seg = Segmenter('/content/drive/MyDrive/task5/runs/main/unet_simclr_seed0_frac1.0/best.pt')  # device='cuda' optional
tiles = np.load('event_C_Eltarf_2022.npz')['X'][:4]      # uint16 DN, [4, 12, 64, 64]
out = seg.predict(tiles)
out['proba'].shape, out['mask'].shape, out['threshold']   # (4, 64, 64) float32, (4, 64, 64) uint8, 0.75
```

- Input: tiles exactly as stored in `<event>.npz['X']`: integer DN, shape `[12, H, W]` or `[N, 12, H, W]`,
  bands in `BANDS_12` order, H and W multiples of 16. **Do not normalise before calling**: the checkpoint
  holds the training mean and std and applies them.
- Output: a dict with `proba` (`[N, H, W]`, or `[H, W]` for one tile, float32 in [0, 1]), `mask`
  (`proba >= threshold`, uint8, 1 = burned), `threshold` (the validation threshold unless one is passed),
  `model`, `epoch`, `checkpoint`, `bands`.
- Errors: `ValueError` with a clear message for a wrong shape, a wrong number of bands, a float input, a size
  that is not a multiple of 16, or a file that is not a Task 5 U-Net checkpoint (missing keys, other bands,
  wrong normalisation length, weights that do not fit).
- Deterministic: evaluation mode, float32, no augmentation; the same checkpoint, input and threshold give the
  same output (tested).

Saved predictions, one file per run: `pred_<event>.npz` with `proba` (float16, `[N, 64, 64]`), `mask` (uint8),
`tile` (row of the tile in the event npz) and `origins` (tile origin inside the event box, in pixels). The
event's `.json` file holds the CRS and geotransform (`georef`) to place each tile on the map.

## Hand-off to student 1

Made by notebook cell 14 and kept on Drive (`MyDrive/task5/for_student1/`, about 160 MB), not in git:

| File | Content |
| --- | --- |
| `results/preds_unet_<variant>_seed<k>/<event>.npz` | the 9 main runs on events A, B, C and D in the student 1 evaluator format: `prob` (float16, `[n, 64, 64]`), tile i = row i of `<event>.npz` |
| `results/preds_unet/<event>.npz` | the same for the demo model |
| `models/unet_best.pt` | demo model: checkpoint of `unet_imagenet_seed2_frac1.0`, the main run with the best validation IoU (test D not used to choose it) |
| `code/resnet_stub.py` | `load_unet(path)`, kept for code written against the hand-off zip (the repository copy is `src/resnet_stub.py`): the U-Net in eval mode, float32 `[B, 12, H, W]` standardised -> raw logits `[B, 1, H, W]`. The reworked student 1 demo (`src/demo_predict.py`) normally uses `Segmenter`, which applies the checkpoint normalisation. |
| `code/src/...` | `src/segmentation/__init__.py`, `src/segmentation/unet.py`, `src/resnet18_ms.py`, the only modules `load_unet` needs |
| `eval_check/` | the student 1 evaluator output on these 10 folders |

Checks on Colab, 2026-12-13: on all 484 tiles of event D, `load_unet` with the stats of
`data/processed/event_norm_stats.json` and `Segmenter` give the same probabilities (largest difference 0.0003;
no pixel changes class at 0.55); the demo `predict_tile(x, methods=('unet',))` runs without warnings with
threshold 0.55; the evaluator scores the 10 folders (100 rows).

## Tests

`tests/test_segmentation.py`, 22 tests, all passing in Colab on 2026-12-11. They cover: shapes and band checks of
the U-Net, gradients reaching encoder and head, the loss on ignored pixels, the ImageNet first-layer adaptation,
exact SimCLR loading and refusal of a 13-band or partial SimCLR file, overfitting one batch, a short training run
that writes reloadable files, reproducible training with a fixed seed, and the inference API (normalisation and
threshold from the checkpoint, determinism, refusal of bad inputs and incompatible checkpoints, scoring with the
hand-corrected mask).

## Environment

Google Colab, T4 GPU, Python packages from the team `requirements.txt` (`torch>=2.1`, `numpy`, `pandas`) plus
`torchvision` for the ImageNet weights. Versions used for the runs (Colab, 2026-12-11):

| Python | torch | torchvision | numpy | pandas |
| --- | --- | --- | --- | --- |
| 3.13.18 | 2.14.1+cu130 | 0.29.1+cu130 | 2.4.6 | 2.2.3 |

## Limitations and open points

1. **The labels come from dNBR.** Training masks are the automatic dNBR masks; for the test event D the stored
   hand-corrected mask is identical to the automatic one. The scores measure agreement with dNBR, not with
   field data.
2. **One split, one test event.** These are results on the main split (train A + B, validation C, test D).
   The leave-one-event-out folds (`splits/events_loeo.json`) have not been run yet.
3. **Threshold.** It is chosen on one validation event and varies between runs (0.30 to 0.75); see the
   SimCLR seed 0 case above.
4. **Training-data fraction.** The smallest share tried is 25 % of the training tiles, which is still a few
   hundred tiles. Early stopping with a patience of 10 epochs can stop a run very early (SimCLR, 25 %, seed 1).
5. **SimCLR domain.** The SimCLR encoder was pretrained on L1C images (top of atmosphere); the fire tiles are
   L2A (surface reflectance).
6. **Errors in the test mask.** 9,471 pixels of open water are labelled burned in the test mask (a dNBR
   artefact, see [Error analysis](#error-analysis-on-the-test-event-b9)). Every reported test score counts them
   as missed pixels, about 0.022 IoU for each run.
