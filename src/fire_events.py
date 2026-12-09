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


def refresh_tokens():
    """Forget cached Planetary Computer access tokens, so the next search signs links with fresh ones.
    Links expire after a while: a long run (or a run started > 1 h after the previous one) can fail
    with 'TIFFReadEncodedTile() failed' / 'got 0 bytes' when an expired link is used."""
    try:
        import planetary_computer.sas as sas
        for name in ('TOKEN_CACHE', '_TOKEN_CACHE', 'token_cache'):
            cache = getattr(sas, name, None)
            if hasattr(cache, 'clear'):
                cache.clear()
    except Exception:
        pass


def with_retries(attempt, tries=4, what='download'):
    """Run attempt(last_try) up to `tries` times, renewing access tokens between tries.
    On the last try, unreadable image blocks become empty pixels instead of an error."""
    import time
    for k in range(tries):
        try:
            return attempt(k == tries - 1)
        except ValueError:
            raise                                   # e.g. no scenes for these dates: retrying will not help
        except Exception as e:
            if k == tries - 1:
                raise
            wait = 15 * (k + 1)
            print(f'  {what}: read error ({type(e).__name__}); new access links, retry {k + 2}/{tries} in {wait} s')
            refresh_tokens()
            time.sleep(wait)


def fetch_composite(bbox, window, max_cloud=30, res=10):
    """Median composite of clear scenes.
    Returns reflectance (12, H, W), validity (H, W), water (H, W), georef dict."""
    def attempt(last):
        import dask
        import planetary_computer as pc
        import pystac_client
        import stackstac
        import xarray as xr
        from rasterio.errors import RasterioIOError

        # search inside the attempt: every retry gets freshly signed links
        cat = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',
                                        modifier=pc.sign_inplace)
        items = cat.search(collections=['sentinel-2-l2a'], bbox=bbox, datetime=f'{window[0]}/{window[1]}',
                           query={'eo:cloud_cover': {'lt': max_cloud}}).item_collection()
        if len(items) == 0:
            raise ValueError(f'No scenes for {bbox} {window}: widen the dates or raise max_cloud')
        print(f'  {len(items)} scenes {window}')
        zone = int((bbox[0] + 180) // 6) + 1
        extra = {'errors_as_nodata': (RasterioIOError('.*'),)} if last else {}
        da = stackstac.stack(items, assets=BANDS_12 + ['SCL'], bounds_latlon=bbox, resolution=res,
                             epsg=32600 + zone, dtype='float32', fill_value=np.float32(np.nan), chunksize=1024,
                             rescale=False, sortby_date=False, **extra)
        # Baseline >= 04.00 (from 2022-01-25) adds +1000 DN: remove it so all years share one scale.
        offs = np.array([-1000.0 if float(it.properties.get('s2:processing_baseline', '0')) >= 4.0 else 0.0
                         for it in items], dtype='float32')
        offs = xr.DataArray(offs, dims=['time'])
        scl = da.sel(band='SCL')
        ok = ~scl.isin(list(SCL_BAD))
        spec = (da.sel(band=BANDS_12) + offs).clip(min=0) / 10000.0
        refl = spec.where(ok).median(dim='time', skipna=True)
        water = (scl == SCL_WATER).where(ok).mean(dim='time', skipna=True)
        refl, water, okany = dask.compute(refl, water, ok.any(dim='time'))   # ONE read of the images
        t = da.attrs.get('transform')
        georef = {'crs': f'EPSG:{32600 + zone}', 'transform': list(t)[:6] if t is not None else None, 'res_m': res}
        return refl.values.astype(np.float32), okany.values, water.values > 0.5, georef

    return with_retries(attempt, what=f'{window[0]}..{window[1]}')


def locate_burn(search_bbox, pre_window, post_window, res=60, thr=DNBR_BURNED, show=True):
    """Find the biggest burn scar in a wide search area (coarse 60 m pixels, fast).

    Returns (lat, lon, area_ha) of the centre of the largest burned blob, to centre the 14 km box on.
    """
    from pyproj import Transformer
    from scipy import ndimage as ndi
    pre, v1, w1, g = fetch_composite(search_bbox, pre_window, res=res)
    post, v2, w2, _ = fetch_composite(search_bbox, post_window, res=res)
    i8, i12 = BANDS_12.index('B08'), BANDS_12.index('B12')
    d = dnbr(pre[i8], pre[i12], post[i8], post[i12])
    valid = v1 & v2 & np.isfinite(d) & ~(w1 & w2)
    d, _ = dnbr_offset_corrected(np.nan_to_num(d), valid, thr, buffer_px=5, min_ref_px=200)
    burned = ndi.binary_opening((d >= thr) & valid)
    lab, n = ndi.label(burned)
    if n == 0:
        raise RuntimeError('no burn scar found in the search area: widen it or check the dates')
    sizes = ndi.sum(burned, lab, index=np.arange(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    r, c = np.argwhere(lab == k).mean(axis=0)
    a, b, x0, dd, e, y0 = g['transform']                  # affine: x = a*col + b*row + x0, y = dd*col + e*row + y0
    x, y = a * (c + 0.5) + b * (r + 0.5) + x0, dd * (c + 0.5) + e * (r + 0.5) + y0
    lon, lat = Transformer.from_crs(g['crs'], 'EPSG:4326', always_xy=True).transform(x, y)
    area_ha = float(sizes[k - 1] * res * res / 1e4)
    if show:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        ax[0].imshow(d, cmap='RdYlGn_r', vmin=-0.5, vmax=1.0); ax[0].set_title('dNBR over the search area')
        ax[1].imshow(lab == k, cmap='gray_r'); ax[1].plot(c, r, 'r+', ms=20)
        ax[1].set_title(f'largest scar: {area_ha:.0f} ha, centre {lat:.4f} N, {lon:.4f} E')
        for x_ in ax: x_.axis('off')
        plt.show()
    print(f'largest burn scar: {area_ha:.0f} ha, centre lat {lat:.4f}, lon {lon:.4f} ({n} scars found)')
    return round(lat, 4), round(lon, 4), area_ha


def load_built_event(name, cfg, out_dir):
    """If this event was already built by this version with the same box and dates, reload it
    (returns (None, post, dnbr, mask)) instead of downloading again; else None."""
    out_dir = Path(out_dir)
    j, full = out_dir / f'{name}.json', out_dir / f'{name}_full.npz'
    if not (j.exists() and full.exists()):
        return None
    meta = json.loads(j.read_text())
    same = (meta.get('version') == 2 and meta.get('bbox') == list(cfg['bbox'])
            and meta.get('pre') == list(cfg['pre']) and meta.get('post') == list(cfg['post']))
    if not same:
        return None
    z = np.load(full)
    if 'post' not in z.files:
        return None
    print(f'{name}: already built (v2, same box), loaded from Drive')
    return None, z['post'].astype(np.float32), z['dnbr'].astype(np.float32), z['mask']


def build_event(name, cfg, out_dir, thr=DNBR_BURNED, show=True, rebuild=False):
    """Download pre and post composites, build the mask, tile, save npz + json + quick-look png.
    Events already built with the same box are reloaded from Drive (rebuild=True forces a download)."""
    out_dir = Path(out_dir)
    if not rebuild:
        done = load_built_event(name, cfg, out_dir)
        if done is not None:
            meta = json.loads((out_dir / f'{name}.json').read_text())
            meta['verified'] = cfg.get('verified', meta.get('verified', False))   # keep the json in step
            meta['source'], meta['fire_date'] = cfg.get('source'), cfg.get('fire_date')
            (out_dir / f'{name}.json').write_text(json.dumps(meta, indent=2))
            if show:
                from IPython.display import Image, display
                png = out_dir / f'{name}_check.png'
                if png.exists():
                    display(Image(str(png)))
            return done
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
    np.savez_compressed(out_dir / f'{name}_full.npz', dnbr=d.astype(np.float16), mask=mask,
                        post=np.nan_to_num(post).astype(np.float16))   # whole box: maps, hand check, reload
    burned_px = int((mask == 1).sum())
    meta = {'event': name, 'version': 2, 'region': cfg['region'], 'bbox': list(cfg['bbox']), 'pre': list(cfg['pre']),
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
