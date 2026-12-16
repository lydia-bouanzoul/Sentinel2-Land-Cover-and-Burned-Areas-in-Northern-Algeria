# Task 5 results

The tracked metrics, comparison table and thresholds here are the full-event results for the real
Sentinel-2 datasets listed in `../event_list.csv` (484, 484, 462 and 484 tiles). The source tiles and
masks live outside GitHub in the team's `algeria_processed/` Drive folder, so this clone cannot
independently recompute these results.

Audit outputs from a synthetic 12-tile development run were removed so they cannot be mistaken for
audits of the real events. Synthetic QC, preprocessing and demo figures were also removed. Rerun
inventory, preprocessing, mask audit and manifest generation against the full Drive event tiles before
adding those outputs back. Keep synthetic fixture outputs separate and explicitly labeled.

The dNBR-derived reference masks are provisional; dNBR scores are not an independent accuracy
assessment.
