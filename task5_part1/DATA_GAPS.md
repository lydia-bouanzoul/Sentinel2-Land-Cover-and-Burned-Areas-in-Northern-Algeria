# Data gaps and flagged items (A1)

_Inventory generated 2026-12-15 against `task5_part1/data/processed/events` (repo files: `task5_part1/data/processed`). Full file list: `data_inventory.csv`._

## Missing / flagged assets
- 4 optional quick-look PNG(s) not present (A2 can generate QA previews).

> **This inventory describes a SYNTHETIC project** built by `src.evaluation.synthetic` so the pipeline runs without the team Drive. Its numbers are not real burned-area measurements. For the real events, pass `--event_dir` pointing at the Drive `algeria_processed` folder.

## Known data-quality findings (detailed audit in A3: src.mask_audit)
- **F1 - label provenance is dNBR, not an independent product.** The reference masks are produced by thresholding offset-corrected dNBR (0.27, morphological opening, small-hole fill, water/cloud -> 255). They are *provisional* labels; scores of the dNBR baseline against them are an upper bound, not an independent accuracy claim.
- **F2 - internal consistency.** The stored dNBR is reproducible from the delivered pre/post tiles with NBR(B08, B12); A2/A3 recompute it and report the regression.
- **F3 - no SCL band in the 12-band tiles.** Cloud/shadow/water invalid pixels are folded into mask 255, but per-pixel cloud flags for new predictions cannot be derived; the valid mask uses the DN>0 rule.
- **F4 - hand correction pending.** `manual_correction` records are empty; A3 writes the review-priority list and `src.masks.correct_mask` consumes `drop_ids`, `erase_boxes` and `add_boxes`.
- **F5 - one Task 2 land-cover prediction file** (`preds/rf_b0.01_seed0_test.csv`) is not part of Task 5 and does not affect it.
