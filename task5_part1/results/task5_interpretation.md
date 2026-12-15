# Baseline comparison - interpretation notes (A8)

_All scores are computed by the shared evaluator (A7) against the PROVISIONAL labels
(dNBR-derived, see DATA_GAPS.md F1); 255/unknown and invalid pixels are excluded from
every number. The dNBR-vs-labels scores are therefore upper bounds, not independent
accuracy claims. Thresholds: dNBR 0.27 (pre-registered); pixel RF probability threshold
frozen on the validation event by the evaluator._

- **Test event D Jijel 26 (test) - dNBR >= 0.27 (pre+post)**: IoU 0.964 [0.958, 0.969], Dice 0.982, precision 0.980, recall 0.983.
- **Test event D Jijel 26 (test) - Pixel RF (post only)**: IoU 0.800 [0.767, 0.828], Dice 0.889, precision 0.959, recall 0.829.
- **Val event C El Tarf 22 - dNBR >= 0.27 (pre+post)**: IoU 0.973 [0.967, 0.977], Dice 0.986.
- **Val event C El Tarf 22 - Pixel RF (post only)**: IoU 0.859 [0.831, 0.883], Dice 0.924.

## Reading of the numbers

- The two classical baselines agree with the provisional labels closely because the labels
  were built from dNBR; the pixel RF (post-only features) still lands clearly below dNBR
  on IoU - the gap is the price of not seeing the pre-fire image, and it is the honest
  number for the U-Net comparison (U-Net inputs are also post-only).
- Per-event rows and the macro average are reported so a big fire cannot hide a small one;
  the bootstrap CI comes from resampling tiles within each event.
- The failure gallery shows where both baselines struggle: water/cloud-adjacent unknowns,
  low-severity edges (dNBR just under 0.27), and harvested/bare fields that look burned.
- Student 2’s U-Net rows will be appended to results/task5_metrics.csv and Table C by
  running the same evaluator on results/preds_unet_<variant>/ - no other change needed.
