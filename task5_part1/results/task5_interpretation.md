# Baseline comparison — real-event results

Scores use the shared evaluator against the event reference masks. Unknown pixels (255) are excluded.
The test event is Jijel 2026; probability thresholds were selected on validation event C.

- **Test, dNBR >= 0.27 (pre + post):** IoU 0.964 [0.958, 0.969], Dice 0.982, precision 0.980,
  recall 0.983.
- **Test, Pixel RF (post only):** IoU 0.793 [0.759, 0.821], Dice 0.884, precision 0.969,
  recall 0.814.
- **Test, U-Net (student 2):** IoU 0.840 [0.808, 0.866], Dice 0.913, precision 0.960,
  recall 0.871.
- **Validation, dNBR >= 0.27:** IoU 0.973 [0.968, 0.978], Dice 0.987.
- **Validation, Pixel RF:** IoU 0.865 [0.837, 0.888], Dice 0.927.
- **Validation, U-Net:** IoU 0.904 [0.882, 0.922], Dice 0.949.

The held-out metrics are the values in `task5_metrics.csv` and `task5_tableC.csv`; they are for the
full real event datasets (484/484/462/484 tiles), not the small app samples. The full event tiles are
stored outside GitHub, so those tables cannot be recomputed from this clone alone.

The reference masks are provisional and dNBR-derived, so the dNBR comparison is not an independent
accuracy assessment. The pixel RF and U-Net use post-fire imagery; compare them with this label-source
caveat in mind. Bootstrap intervals resample tiles within each event.
