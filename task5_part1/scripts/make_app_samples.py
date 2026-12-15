"""Bundle small sample inputs for the demo app: one tile per fire event.

app_samples/sample_<event>.npz : X (12, 64, 64) uint16 post-fire, X_pre, mask, origins_row,
origins_col, event, tile_index, dnbr_offset - exactly what app/streamlit_app.py expects.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import load_config, load_event_meta, load_event_tiles, pkg_path

def pick_tile(z):
    """Tile with burned fraction closest to 0.4 - shows burned AND unburned content (demo value)."""
    fr = (z['mask'] == 1).reshape(len(z['mask']), -1).mean(axis=1)
    return int(np.argmin(np.abs(fr - 0.4)))


def main():
    cfg = load_config()
    out = pkg_path(cfg, 'app_samples')
    for ev in ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']:
        z = load_event_tiles(cfg, ev, keys=('X', 'X_pre', 'mask', 'origins'))
        i = pick_tile(z)
        m = load_event_meta(cfg, ev)
        r, c = (int(v) for v in z['origins'][i])
        np.savez_compressed(out / f'sample_{ev}.npz',
                            X=z['X'][i], X_pre=z['X_pre'][i], mask=z['mask'][i],
                            origins_row=r, origins_col=c, event=ev, tile_index=i,
                            dnbr_offset=m['dnbr_offset'], res_m=m['georef']['res_m'])
        print(ev, 'tile', i, 'burned frac', round(float((z['mask'][i] == 1).mean()), 3))
    (out / 'README.txt').write_text(
        'Sample input tiles for the demo app (one per fire event, chosen visually).\n'
        'Keys: X (12,64,64) post-fire DN uint16, X_pre pre-fire, mask (255=unknown),\n'
        'origins_row/col (position in the 10 m scene grid), dnbr_offset, res_m.\n')


if __name__ == '__main__':
    main()
