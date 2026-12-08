"""Fire-event tiles from Sentinel-2 Level-2A (Microsoft Planetary Computer, no account needed).

Same download code as Part1 section 2.3 (which works), with these changes:
  - dNBR is offset-corrected (seasonal drying removed), and the offset is saved in the metadata;
  - masks use the new burned_mask (only small holes filled; water set to 255);
  - the PRE-fire tiles are saved too (X_pre), so a pre+post model and other thresholds are possible;
  - the CRS and geotransform are saved, so masks can be mapped and areas computed in hectares;
  - quick-look PNGs for the manual check are written next to the npz files.

Needs: pip install pystac-client planetary-computer stackstac
"""
import json
import math
from pathlib import Path

import numpy as np

from .bands import BANDS_12
from .masks import (DNBR_BURNED, SCL_BAD, SCL_WATER, burned_mask, clear_tiles, dnbr,
                    dnbr_offset_corrected, threshold_sensitivity, tile)

PATCH = 64


def bbox_from_center(lat, lon, half_km=7.0):
    """Square box around a point -> (min_lon, min_lat, max_lon, max_lat). 7 km half side = 14 km box."""
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * math.cos(math.radians(lat)))
    return (round(lon - dlon, 4), round(lat - dlat, 4), round(lon + dlon, 4), round(lat + dlat, 4))


def fetch_composite(bbox, window, max_cloud=30, res=10):
    """Median composite of clear scenes.
    Returns reflectance (12, H, W), validity (H, W), water (H, W), georef dict."""
    import planetary_computer as pc
    import pystac_client
    import stackstac
    import xarray as xr

    cat = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',
                                    modifier=pc.sign_inplace)
    items = cat.search(collections=['sentinel-2-l2a'], bbox=bbox, datetime=f'{window[0]}/{window[1]}',
                       query={'eo:cloud_cover': {'lt': max_cloud}}).item_collection()
    if len(items) == 0:
        raise RuntimeError(f'No scenes for {bbox} {window}: widen the dates or raise max_cloud')
    print(f'  {len(items)} scenes {window}')
    zone = int((bbox[0] + 180) // 6) + 1
    da = stackstac.stack(items, assets=BANDS_12 + ['SCL'], bounds_latlon=bbox, resolution=res,
                         epsg=32600 + zone, dtype='float32', fill_value=np.float32(np.nan), chunksize=1024,
                         rescale=False, sortby_date=False)
    # Baseline >= 04.00 (from 2022-01-25) adds +1000 DN: remove it so all years share one scale.
    offs = np.array([-1000.0 if float(it.properties.get('s2:processing_baseline', '0')) >= 4.0 else 0.0
                     for it in items], dtype='float32')
    offs = xr.DataArray(offs, dims=['time'])
    scl = da.sel(band='SCL')
    ok = ~scl.isin(list(SCL_BAD))
    spec = (da.sel(band=BANDS_12) + offs).clip(min=0) / 10000.0
    refl = spec.where(ok).median(dim='time', skipna=True).compute().values
    water = (scl == SCL_WATER).where(ok).mean(dim='time', skipna=True).compute().values > 0.5
    t = da.attrs.get('transform')
    georef = {'crs': f'EPSG:{32600 + zone}', 'transform': list(t)[:6] if t is not None else None, 'res_m': res}
    return refl.astype(np.float32), ok.any(dim='time').compute().values, water, georef


def build_event(name, cfg, out_dir, thr=DNBR_BURNED, show=True):
    """Download pre and post composites, build the mask, tile, save npz + json + quick-look png."""
    out_dir = Path(out_dir)
    pre, v_pre, w_pre, georef = fetch_composite(cfg['bbox'], cfg['pre'])
    post, v_post, w_post, _ = fetch_composite(cfg['bbox'], cfg['post'])
    i8, i12 = BANDS_12.index('B08'), BANDS_12.index('B12')
    d_raw = dnbr(pre[i8], pre[i12], post[i8], post[i12])
    valid = v_pre & v_post & np.isfinite(d_raw)
    d, offset = dnbr_offset_corrected(np.nan_to_num(d_raw), valid, thr)
    mask = burned_mask(d, valid, thr, water=w_pre & w_post)

    Xt, org = tile(np.nan_to_num(post)); Xp, _ = tile(np.nan_to_num(pre))
    Mt, _ = tile(mask); Vt, _ = tile(valid); Dt, _ = tile(d)
    keep = clear_tiles(Vt)
    np.savez_compressed(out_dir / f'{name}.npz',
                        X=(Xt[keep] * 10000).astype(np.uint16),          # post-fire, DN (reflectance x 10000)
                        X_pre=(Xp[keep] * 10000).astype(np.uint16),      # pre-fire, DN
                        mask=Mt[keep], origins=org[keep], dnbr=Dt[keep].astype(np.float16))
    np.savez_compressed(out_dir / f'{name}_full.npz', dnbr=d.astype(np.float16), mask=mask)   # whole box, for maps
    burned_px = int((mask == 1).sum())
    meta = {'event': name, 'region': cfg['region'], 'bbox': list(cfg['bbox']), 'pre': list(cfg['pre']),
            'post': list(cfg['post']), 'fire_date': cfg.get('fire_date'), 'source': cfg.get('source'),
            'verified': cfg.get('verified', False), 'product': 'Sentinel-2 L2A (Planetary Computer)',
            'bands': BANDS_12, 'dnbr_threshold': thr, 'dnbr_offset': round(offset, 4),
            'georef': georef, 'patch': PATCH, 'n_tiles': int(keep.sum()),
            'burned_fraction': float((Mt[keep] == 1).sum() / max(1, (Mt[keep] != 255).sum())),
            'burned_area_ha_box': round(burned_px * (georef['res_m'] ** 2) / 1e4, 1),
            'threshold_sensitivity': threshold_sensitivity(d, valid)}
    (out_dir / f'{name}.json').write_text(json.dumps(meta, indent=2))
    print({k: meta[k] for k in ('event', 'dnbr_offset', 'n_tiles', 'burned_fraction', 'burned_area_ha_box')})
    quicklook(name, pre, post, d, mask, out_dir / f'{name}_check.png', show)
    return pre, post, d, mask


def quicklook(name, pre, post, d, mask, path, show=True):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rgb = lambda a: np.clip(np.nan_to_num(a[[BANDS_12.index(k) for k in ('B04', 'B03', 'B02')]]).transpose(1, 2, 0) * 3.5, 0, 1)
    swir = lambda a: np.clip(np.nan_to_num(a[[BANDS_12.index(k) for k in ('B12', 'B08', 'B04')]]).transpose(1, 2, 0) * 2.5, 0, 1)
    fig, ax = plt.subplots(1, 5, figsize=(24, 5))
    ax[0].imshow(rgb(pre)); ax[0].set_title('Before (RGB)')
    ax[1].imshow(rgb(post)); ax[1].set_title('After (RGB)')
    ax[2].imshow(swir(post)); ax[2].set_title('After (B12-B8-B4): burn scars look dark red')
    im = ax[3].imshow(d, cmap='RdYlGn_r', vmin=-0.5, vmax=1.0); ax[3].set_title('dNBR (offset-corrected)')
    plt.colorbar(im, ax=ax[3], fraction=0.046)
    ax[4].imshow(np.where(mask == 255, 2, mask), cmap=ListedColormap(['white', 'black', 'lightgrey']),
                 vmin=0, vmax=2, interpolation='nearest'); ax[4].set_title('Mask (black=burned, grey=ignored)')
    for a in ax:
        a.axis('off')
    plt.suptitle(name); plt.tight_layout(); fig.savefig(path, dpi=80)
    plt.show() if show else plt.close(fig)
