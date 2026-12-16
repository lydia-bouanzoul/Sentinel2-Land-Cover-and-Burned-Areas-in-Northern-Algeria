# Data availability and gaps

## What is tracked in this repository

- `data_meta/` contains verified real-event metadata, including source references, dates, event bounds,
  processing offsets and full tile counts.
- `task5_part1/app_samples/` contains 12 real sample tiles (three per event) and compact models used
  by the offline app.
- `task5_part1/results/task5_metrics.csv`, `task5_tableC.csv` and related comparison tables contain
  the real-event evaluation results for the complete events.

## What is stored outside GitHub

The full real tile archives (1,914 tiles total) are too large for GitHub and are not in this clone.
The team source is `MyDrive/pattern_recognition/algeria_processed/`, with one directory per event. The
older code under the Drive's `repo_files/` folder is not part of the data and must not be copied into
this repository. Full-data preprocessing, mask audit and manifest checks cannot be reproduced until
the event tiles are available locally.

## Event inventory

See `event_list.csv` for the verified real metadata. Counts are 484 (Tizi Ouzou), 484 (Bejaia), 462
(El Tarf) and 484 (Jijel). The checked-in inventory in `data_inventory.csv` distinguishes the tracked
sample tiles from the external full dataset.

## Label and evaluation caveats

- The fire event sources and Sentinel-2 product are listed in the root `data_meta/*.json` files.
- Reference masks are provisional dNBR-derived labels; scores against those masks are not an
  independent validation against official per-pixel burn perimeters.
- The stored results are full-event results, but their inputs are outside GitHub. Do not infer that a
  local app sample or synthetic test fixture reproduces those tables.
- Audit outputs and QC/preprocessing/demo figures from an earlier synthetic 12-tile run were removed.
  Recreate those outputs only with the full Drive event tiles.
