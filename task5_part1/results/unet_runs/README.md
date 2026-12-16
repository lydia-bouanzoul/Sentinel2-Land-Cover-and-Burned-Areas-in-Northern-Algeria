# Final Task 5 U-Net runs: Jijel event D

This directory contains nine fresh Task 5 U-Net retrains from the `new-appv4` project changes at source commit `184dc77733b39db71925708aa670cea18121a3d8`. They use the real Sentinel-2 event data supplied for this task: scratch initialization, ImageNet initialization, and the Task 3 SimCLR initialization, with seeds 0, 1, and 2 at training fraction 1.0.

Each run directory contains:

- `best.pt`: trained checkpoint used for inference.
- `config.json`, `history.csv`, `summary.json`: training settings and validation record.
- `init_report.json`: encoder initialization provenance; SimCLR reports the SHA-256 of its checked-in source checkpoint.
- `pred_event_D_jijel_2026.npz`: prediction probabilities and binary masks for all 484 Jijel test tiles.

`results_test_D.csv` records the test-event metrics. `task5_part1/models/simclr_B_encoder_12bands.pt` is the exact 12-band source checkpoint for the SimCLR runs (SHA-256 `1ed7e970b30b350d4a6c7ab6b40ecec27601adc0f91e226f78b86298e23e957a`). The strict loader copied all 120 expected encoder weights without adaptation or skips.

The original event arrays are too large for this repository and remain in the team's data storage. The predictions and metrics were generated from those real arrays; they are not synthetic fixtures. All nine checkpoints passed the app self-test on real Jijel tile 0 (`source=events`, `synthetic=false`). The app panels are in `task5_part1/figures/unet_runs/`.

These are newly retrained runs, not the historical Task 5 run checkpoints. Their metrics may differ from the historical tables. The repo test suite completed with 68 passed and 1 skipped; the skipped case requires Xvfb. The app's real-data self-test was run for all nine checkpoints.
