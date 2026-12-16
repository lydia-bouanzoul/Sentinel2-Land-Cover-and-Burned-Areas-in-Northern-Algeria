# Task 5 evaluation code

The modules in this directory score dNBR, pixel-RF and U-Net predictions with a shared evaluator.
Full real event tiles are stored in the team Drive; this repository includes only app sample tiles and
the already-produced full-event result tables.

The tests use small synthetic fixtures. To build a disposable synthetic pipeline fixture, run
`python scripts/make_synthetic_event.py --all`. It writes to `synthetic_data/` by default so it does
not overwrite the real-event metadata, results or demo samples under `task5_part1/`.

For a real run, pass a local copy of `algeria_processed/` to the evaluation commands. The expected
input format is `<event>.npz` archives with `X`, `X_pre` and `mask` arrays, plus the frozen event split.
See `task5_part1/README.md` for the end-to-end commands and caveats.

Every output from the synthetic fixture is synthetic and must be labeled as such. Do not place those
outputs in `task5_part1/results/` alongside the tracked real-event metrics.
