# Data gaps and flagged items (A1)

_Inventory generated 2026-12-12 against `/home/z/my-project/work/drive/pattern_recognition`. Full file list: `data_inventory.csv`._

## Missing / flagged assets
- None: every expected fire-event archive, metadata file, split file and Task 3 hand-off is present.

## Known data-quality findings (detailed audit in A3: src/mask_audit.py)
- **F1 - label provenance is dNBR, not an independent product.** The reference masks in
  `algeria_processed/event_*.npz` were produced by thresholding offset-corrected dNBR
  (0.27, morphological opening, small-hole fill, water/SCL -> 255). They are the team's
  *provisional* labels; scores of the dNBR baseline against them are an upper bound, not
  an independent accuracy claim. The independent reference to obtain is the Copernicus
  EMS rapid-mapping product quoted in each event's `source` field (e.g. EMSR533 for
  Tizi Ouzou / Bejaia); `src.evaluation.metrics` accepts such masks as drop-in.
- **F2 - internal consistency VERIFIED.** The stored dNBR is exactly reproducible from
  the delivered pre/post tiles with the documented formula (NBR(B08,B12), correlation 1.00,
  regression slope 1.00; float16 storage only). Tiles match the full-scene arrays at their
  origins (max diff = 0 for dNBR, float16 rounding for reflectance). The ~2-4 % mask-vs-
  plain-threshold disagreements are the documented cleanup steps (opening, small-hole
  fill, water/cloud -> 255), not a data mismatch.
- **F3 - no SCL band in the delivered 12-band tiles.** Cloud/shadow/water invalid pixels
  are already folded into the mask value 255 (unknown), but per-pixel cloud flags for
  *new* predictions cannot be derived; the valid mask is built from reflectance > 0
  across bands. Documented as a limitation.
- **F4 - hand correction of tiles (30-50 planned) has not been done by a human yet.**
  The `manual_correction` record of event D is empty (drop_ids / erase_boxes /
  add_boxes all empty). A3 produces the review-priority list
  (`results/task5_review_priority.csv`) and the correction workflow (src/masks.py:
  `correct_mask`) so the team can execute it quickly.
- **F5 - one Task 2 land-cover prediction file failed to download from the Drive**
  (`preds/rf_b0.01_seed0_test.csv`); it belongs to the classification workstream and does
  not affect Task 5.
