Sample input tiles for the demo app - REAL Sentinel-2 L2A data of the four Algerian fire
events (Planetary Computer, same pipeline as the team data). One showcase tile per event
(burn fraction near 40%) plus two extra tiles (low / high burn) to try with Upload .npz.
Keys: X (12,64,64) post-fire DN uint16, X_pre pre-fire, mask (255=unknown),
origins_row/col (position in the 10 m scene grid), event, tile_index, dnbr_offset, res_m.

Demo models (auto-discovered on a fresh clone, used only when task5_part1/models/ is absent):
  demo_unet.pt          the delivered unet_scratch checkpoint, weights stored float16
                        (57.5 -> 28.8 MB, 99.99% pixel agreement, tile IoU unchanged: 0.798)
  demo_pixel_rf.joblib  compact 40-tree / depth-16 / min-leaf-4 forest trained on the REAL train
                        events A + B (16.3 MB, tile IoU 0.727 vs 0.743 for the full 200-tree model)
Both are git-tracked (.gitignore exceptions); the app picks them up through
src.demo_predict.DEFAULT_CKPTS / DEFAULT_RF, last: a full install keeps its fp32 / 200-tree models.
