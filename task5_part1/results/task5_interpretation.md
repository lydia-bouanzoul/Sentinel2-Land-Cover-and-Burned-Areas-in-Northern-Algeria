# Baseline comparison - interpretation notes (A8)

_All scores are computed by the shared evaluator (A7) against the reference labels (mask_manual when available); 255/unknown and invalid pixels are excluded from every number. Thresholds: dNBR 0.27 (pre-registered); probability threshold frozen on the validation event by the evaluator._

- **Test event D Jijel 26 (test) - dNBR >= 0.27 (pre+post)**: IoU 0.964 [0.958, 0.969], Dice 0.982, precision 0.980, recall 0.983.
- **Test event D Jijel 26 (test) - Pixel RF (post only)**: IoU 0.793 [0.759, 0.821], Dice 0.884, precision 0.969, recall 0.814.
- **Test event D Jijel 26 (test) - U-Net (student 2)**: IoU 0.840 [0.808, 0.866], Dice 0.913, precision 0.960, recall 0.871.
- **Val event C El Tarf 22 - dNBR >= 0.27 (pre+post)**: IoU 0.973 [0.968, 0.978], Dice 0.987.
- **Val event C El Tarf 22 - Pixel RF (post only)**: IoU 0.865 [0.837, 0.888], Dice 0.927.
- **Val event C El Tarf 22 - U-Net (student 2)**: IoU 0.903 [0.882, 0.922], Dice 0.949.

## Reading of the numbers

- The dNBR baseline is close to the labels because the labels were built from dNBR (provisional labels, finding F1); its scores are an upper bound, not an independent claim.
- The pixel RF (post-only features) is compared with dNBR on the same labels. On the synthetic project they match because the labels themselves are dNBR-derived (circularity); on real events the gap is the price of not seeing the pre-fire image, and it is the honest comparison number for the U-Net (U-Net inputs are also post-only).
- Per-event rows and the macro average are reported so a big fire cannot hide a small one; the bootstrap CI comes from resampling tiles within each event.
- The failure gallery shows where both baselines struggle: water/cloud-adjacent unknowns, low-severity edges (dNBR just under 0.27), and bare fields that look burned.
- Student 2's U-Net rows are appended to the same metrics CSV and Table C by running the same evaluator on `preds_unet_<variant>/` - no other change needed.
