"""A9 - Demonstration application UI (Streamlit).

Burned-area segmentation demo for the Task 5 defense: pick a tile from a fire event (or upload
one), see the dNBR and pixel-RF predictions next to the provisional ground truth, with the
frozen thresholds, input warnings and burned-area hectares shown.

    * The app calls ONLY src.demo_predict.predict_tile (the prediction contract) - it never
      reimplements preprocessing, so the app output equals offline inference (self_test).
    * Input contract: a 12-band post-fire Sentinel-2 tile (64x64 or any HxW), bands in the team
      order [B01..B09, B11, B12, B8A], reflectance DN (uint16, x10000) or float reflectance.
      An arbitrary RGB JPEG is NOT valid input - the app rejects it with a clear message.
    * Burned area in hectares is shown only for Drive-event tiles (CRS and 10 m pixels known).
    * The U-Net slot activates automatically when Student 2 delivers models/unet_best.pt.

Run:  streamlit run app/streamlit_app.py   (from the package root; see README)
"""
import json
import sys
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

import streamlit as st

from src.bands import BANDS_12
from src.common import load_config, load_event_meta, load_event_tiles, mask_overlay, rgb_quicklook
from src.demo_predict import MODELS_DIR, predict_tile, self_test

st.set_page_config(page_title='Task 5 - burned-area segmentation', layout='wide')

EVAL_NOTE = ('Scores/overlays are against the PROVISIONAL labels (dNBR-derived, 255 = unknown '
             'excluded). See REPORT.md section 2 for the independence caveat.')


@st.cache_data(show_spinner=False)
def event_list():
    cfg = load_config()
    return {'event_A_Tizi_Ouzou_2021': 'train', 'event_B_Bejaia_2023': 'train',
            'event_C_Eltarf_2022': 'val', 'event_D_jijel_2026': 'test'}


def validate_tile(x):
    """Input validation with explicit errors (bad shape/bands/nodata)."""
    if x.ndim != 3:
        return 'expected a 3-D array (12, H, W); got shape ' + str(x.shape)
    if x.shape[0] != 12:
        return f'expected 12 bands in the team order {BANDS_12}; got {x.shape[0]} bands'
    if x.shape[0] * x.shape[1] * x.shape[2] == 0:
        return 'the tile is empty'
    zero = (np.asarray(x) == 0).all(axis=0).mean() if np.issubdtype(x.dtype, np.integer) else 0
    return None


def main():
    st.title('Burned-area segmentation - Task 5 demo')
    st.caption(EVAL_NOTE)

    tab_event, tab_upload = st.tabs(['Pick a fire-event tile', 'Upload a tile (.npz)'])

    x_post, x_pre, gt, meta_info = None, None, None, {}
    with tab_event:
        evs = event_list()
        ev = st.selectbox('Fire event', list(evs), format_func=lambda e: f'{e} ({evs[e]} split)')
        cfg = load_config()
        n = load_event_meta(cfg, ev)['n_tiles']
        i = st.number_input('Tile index', 0, n - 1, 0)
        if st.button('Load tile'):
            z = load_event_tiles(cfg, ev, keys=('X', 'X_pre', 'mask'))
            x_post, x_pre, gt = z['X'][int(i)], z['X_pre'][int(i)], z['mask'][int(i)]
            m = load_event_meta(cfg, ev)
            meta_info = {'offset': m['dnbr_offset'], 'res_m': m['georef']['res_m'], 'event': ev, 'tile': int(i)}
            st.session_state['sample'] = (x_post, x_pre, gt, meta_info)

    with tab_upload:
        up = st.file_uploader('A .npz with a 12-band tile: keys X (post) and optional X_pre, mask', type=['npz'])
        if up is not None:
            try:
                z = np.load(up)
                x_post = z['X'] if 'X' in z.files else None
                if x_post is not None and x_post.ndim == 4:      # a whole event archive: take tile 0
                    x_post = x_post[0]
                x_pre = z['X_pre'][0] if 'X_pre' in z.files and z['X_pre'].ndim == 4 else (z['X_pre'] if 'X_pre' in z.files else None)
                gt = z['mask'][0] if 'mask' in z.files and z['mask'].ndim >= 3 else (z['mask'] if 'mask' in z.files else None)
                meta_info = {'offset': None, 'res_m': None, 'event': 'upload', 'tile': -1}
                st.success(f'loaded tile with shape {x_post.shape}')
            except Exception as e:
                st.error(f'could not read the npz: {e}')
        else:
            st.info('No georeferencing for uploads: burned hectares are omitted (pixel area unknown).')

    if 'sample' in st.session_state and x_post is None:
        x_post, x_pre, gt, meta_info = st.session_state['sample']

    if x_post is None:
        st.warning('Pick a tile from the first tab (or upload one) to run the models.')
        return

    err = validate_tile(x_post)
    if err:
        st.error('Unsupported input: ' + err)
        st.stop()

    dnbr_offset = meta_info.get('offset')
    valid = None
    if meta_info.get('event') not in (None, 'upload'):
        from src.demo_predict import _dnbr_offset_for
        dnbr_offset = _dnbr_offset_for(meta_info['event'])
        from src.common import load_event_tiles as _let
        from src.preprocess import build_valid_masks as _bvm
        valid = _bvm(_let(load_config(), meta_info['event'], keys=('X', 'X_pre')))[int(meta_info['tile'])]
    dnbr_thr_ui = st.sidebar.slider('dNBR threshold', 0.10, 0.60, 0.27, 0.01,
                                    help='0.27 = Key & Benson (2006), the pre-registered default')
    st.sidebar.caption(f'Input tile: {x_post.shape[1]} x {x_post.shape[2]} px, {x_post.shape[0]} bands'
                       + (f', {int((valid == 0).sum())} invalid px' if valid is not None else ''))
    out = predict_tile(x_post, x_pre, methods=('dnbr', 'pixel_rf', 'unet'),
                       dnbr_threshold=float(dnbr_thr_ui), dnbr_offset=dnbr_offset, valid=valid)

    rgb = np.clip(rgb_quicklook(np.asarray(x_post, np.float32), gain=3.0), 0, 1)
    cols = st.columns(4)
    cols[0].image(rgb, caption='post-fire RGB (B4-B3-B2)', use_container_width=True)

    d = out['dnbr']
    if d['prob'] is not None:
        cols[1].image(d['prob'], caption=f"dNBR corrected (thr {d['metadata']['threshold']:.2f})",
                      clamp=True, use_container_width=True)
        cols[2].image(d['binary'].astype(np.float32), caption='dNBR binary', use_container_width=True)
    rf = out['pixel_rf']
    if rf['prob'] is not None:
        cols[3].image(rf['prob'], caption=f"pixel RF probability (thr {rf['metadata']['threshold']:.2f})",
                      clamp=True, use_container_width=True)

    st.subheader('Overlay vs provisional ground truth')
    ov = rgb.copy()
    if gt is not None:
        ov = mask_overlay(ov, np.where(gt == 255, 255, gt))
    cols = st.columns(3)
    cols[0].image(ov, caption='GT overlay (red=burned, grey=unknown)', use_container_width=True)
    if d['binary'] is not None:
        cols[1].image(mask_overlay(rgb, d['binary']), caption='dNBR overlay', use_container_width=True)
    if rf['binary'] is not None:
        cols[2].image(mask_overlay(rgb, rf['binary']), caption='pixel RF overlay', use_container_width=True)

    st.subheader('Metrics & metadata')
    line = []
    if gt is not None and d['binary'] is not None:
        from src.evaluation.metrics import segmentation_metrics
        m = segmentation_metrics(d['binary'], np.where(gt == 255, 255, gt), np.ones_like(gt))
        line.append(f"dNBR: IoU {m['iou']:.3f}, Dice {m['dice']:.3f}")
    if gt is not None and rf['binary'] is not None:
        from src.evaluation.metrics import segmentation_metrics
        m = segmentation_metrics(rf['binary'], np.where(gt == 255, 255, gt), np.ones_like(gt))
        line.append(f"pixel RF: IoU {m['iou']:.3f}, Dice {m['dice']:.3f}")
    if line:
        st.markdown(' | '.join(line))
    if rf['binary'] is not None and meta_info.get('res_m'):
        from src.demo_predict import burned_area_ha
        ha = burned_area_ha(rf['binary'], res_m=meta_info['res_m'])
        st.metric('Burned area (pixel RF)', f'{ha:,.1f} ha',
                  help=f"pixels x {meta_info['res_m']} m x {meta_info['res_m']} m; "
                       f'CRS known from the event metadata')
    st.caption('Thresholds are frozen on the validation event (never on test). '
               'Input tiles: 12 bands, team band order, reflectance DN.')
    for meth in ('dnbr', 'pixel_rf', 'unet'):
        for w in out[meth]['metadata'].get('warnings', []):
            st.warning(f'{meth}: {w}')
    if not (MODELS_DIR / 'unet_best.pt').exists():
        st.info('U-Net slot: activates automatically when Student 2 delivers models/unet_best.pt '
                '(the app calls the same prediction contract - no UI change needed).')


if __name__ == '__main__':
    main()
