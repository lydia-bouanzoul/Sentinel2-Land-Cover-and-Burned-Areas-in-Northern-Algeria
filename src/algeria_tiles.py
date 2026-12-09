"""Unlabelled Algerian Sentinel-2 Level-1C patches (13 bands, same product as EuroSAT) from
Google Earth Engine, plus an ESA WorldCover hint for building the Algerian land-cover test set.

Why Level-1C and not the Level-2A used for fire events: EuroSAT is Level-1C (top of atmosphere).
If the Algerian land-cover patches were Level-2A (surface reflectance), the "Europe -> Algeria"
gap would mix geography with atmospheric correction, and RQ2 could not be answered cleanly.
Fire masks stay Level-2A: they need the SCL cloud layer and are compared only with each other.

Needs: `pip install earthengine-api pyproj`, then once per session
    import ee; ee.Authenticate(); ee.Initialize(project='<your-cloud-project>')
(free for students: register a non-commercial Earth Engine project).

Each box = 512 x 512 px at 10 m (5.12 km) = 64 patches of 64 x 64. Pixels are fetched straight
into numpy with ee.data.computePixels (no Drive export, no task queue).
"""
import math
from pathlib import Path

import numpy as np

from .bands import GEE_BANDS_13, SHARED_CLASSES, WORLDCOVER_TO_SHARED

BOX_PX, PATCH, RES = 512, 64, 10
# Northern Algeria (Tell Atlas and coastal plains)
NORTH_ALGERIA = (-2.2, 34.6, 8.65, 37.1)       # min_lon, min_lat, max_lon, max_lat
REGIONS = {'west': (-2.2, 1.5), 'centre': (1.5, 4.8), 'east': (4.8, 8.65)}   # by longitude
SEASONS = {'spring': ('03-01', '05-31'), 'summer': ('06-15', '09-15')}


def region_of(lon):
    for name, (a, b) in REGIONS.items():
        if a <= lon < b:
            return name
    return 'east'


def utm_epsg(lon):
    return 32600 + int((lon + 180) // 6) + 1          # northern hemisphere


def box_grid(lon, lat):
    """computePixels grid for a 512 x 512 px box centred on (lon, lat), in the local UTM zone."""
    from pyproj import Transformer
    epsg = utm_epsg(lon)
    x, y = Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True).transform(lon, lat)
    half = BOX_PX * RES / 2
    x0, y0 = round((x - half) / RES) * RES, round((y + half) / RES) * RES   # snap to the 10 m grid
    return {'dimensions': {'width': BOX_PX, 'height': BOX_PX},
            'affineTransform': {'scaleX': RES, 'shearX': 0, 'translateX': x0,
                                'shearY': 0, 'scaleY': -RES, 'translateY': y0},
            'crsCode': f'EPSG:{epsg}'}


def box_bbox(lon, lat, half_km=BOX_PX * RES / 2000):
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * math.cos(math.radians(lat)))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def overlaps(b1, b2, buffer_deg=0.05):
    """True if two (min_lon, min_lat, max_lon, max_lat) boxes overlap, with a ~5 km buffer."""
    return not (b1[2] + buffer_deg < b2[0] or b2[2] + buffer_deg < b1[0] or
                b1[3] + buffer_deg < b2[1] or b2[3] + buffer_deg < b1[1])


def sample_box_centres(n, seed=0, exclude_bboxes=()):
    """Random box centres on Algerian land inside NORTH_ALGERIA, away from the fire-event boxes
    (so self-supervised pretraining never sees the segmentation test areas)."""
    import ee
    algeria = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017').filter(ee.Filter.eq('country_na', 'Algeria'))
    area = algeria.geometry().intersection(ee.Geometry.Rectangle(list(NORTH_ALGERIA)), 1000)
    area = area.buffer(-3000, 1000)                    # keep whole boxes on land, inside the border
    pts = ee.FeatureCollection.randomPoints(area, int(n * 1.3), seed).getInfo()['features']
    out = []
    for f in pts:
        lon, lat = f['geometry']['coordinates']
        if any(overlaps(box_bbox(lon, lat), b) for b in exclude_bboxes):
            continue
        if any(overlaps(box_bbox(lon, lat), box_bbox(*c), 0.0) for c in out):
            continue                                   # boxes must not overlap each other
        out.append((lon, lat))
        if len(out) == n:
            break
    return out


# Approximate Algerian coastline (lon, lat), west to east: Ghazaouet, Oran, Mostaganem, Tenes,
# Algiers, Dellys, Bejaia, Jijel, Collo, Skikda, Annaba, El Kala. Used only when Earth Engine is off.
_COAST = [(-1.86, 35.10), (-0.63, 35.70), (0.09, 35.93), (1.31, 36.51), (3.06, 36.75), (3.91, 36.92),
          (5.08, 36.75), (5.77, 36.82), (6.56, 37.00), (6.90, 36.88), (7.76, 36.90), (8.44, 36.90)]


def sample_box_centres_offline(n, seed=0, exclude_bboxes=(), lon_range=(-1.5, 8.1), depth_km=(8, 180)):
    """Box centres on land without Earth Engine: between 8 and 180 km south of the coastline,
    inside lon -1.5 to 8.1 (keeps away from the Moroccan and Tunisian borders)."""
    rng = np.random.default_rng(seed)
    cx, cy = np.array(_COAST).T
    out = []
    while len(out) < n:
        lon = rng.uniform(*lon_range)
        coast_lat = float(np.interp(lon, cx, cy))
        lat = coast_lat - rng.uniform(*depth_km) / 111.32
        if any(overlaps(box_bbox(lon, lat), b) for b in exclude_bboxes):
            continue
        if any(overlaps(box_bbox(lon, lat), box_bbox(*c), 0.0) for c in out):
            continue
        out.append((round(lon, 4), round(lat, 4)))
    return out


def l1c_image(lon, lat, year, season, max_cloud=10):
    """Median Level-1C composite (13 bands, DN) + WorldCover for one box and season."""
    import ee
    a, b = SEASONS[season]
    geom = ee.Geometry.Point([lon, lat]).buffer(4000)
    col = (ee.ImageCollection('COPERNICUS/S2_HARMONIZED')       # harmonized = 2022 offset removed
           .filterBounds(geom).filterDate(f'{year}-{a}', f'{year}-{b}')
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', max_cloud)))
    s2 = col.select(GEE_BANDS_13).median().toUint16()
    wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').toUint16().rename('WC')
    return s2.addBands(wc), col.size()


def fetch_box(lon, lat, year=2023, season='summer'):
    """Returns X (13, 512, 512) uint16 DN in BANDS_13 order, worldcover (512, 512), n_scenes."""
    import ee
    img, n = l1c_image(lon, lat, year, season)
    n = n.getInfo()
    if n == 0:
        return None, None, 0
    arr = ee.data.computePixels({'expression': img, 'fileFormat': 'NUMPY_NDARRAY',
                                 'grid': box_grid(lon, lat)})
    X = np.stack([arr[g] for g in GEE_BANDS_13]).astype(np.uint16)   # GEE names -> BANDS_13 order
    return X, arr['WC'].astype(np.uint16), n


def fetch_box_pc(lon, lat, year=2023, season='summer', max_scenes=3, max_cloud=10):
    """Fallback without an Earth Engine account: Microsoft Planetary Computer.

    Planetary Computer only has Level-2A (surface reflectance, 12 bands): B10 does not exist there,
    so it is filled with the EuroSAT train mean of B10 (normalises to ~0, carries no information).
    Report this in the limitations: the Europe -> Algeria gap then also includes L1C vs L2A.
    Returns X (13, 512, 512) uint16 in BANDS_13 order, worldcover (512, 512), n_scenes.
    """
    from .fire_events import with_retries
    return with_retries(lambda last: _fetch_box_pc_once(lon, lat, year, season, max_scenes, max_cloud, last),
                        what=f'box {lon:.2f},{lat:.2f} {season}')


def _fetch_box_pc_once(lon, lat, year, season, max_scenes, max_cloud, last):
    import planetary_computer as pc
    import pystac_client
    import stackstac
    from rasterio.errors import RasterioIOError
    from .bands import BANDS_12, BANDS_13
    extra = {'errors_as_nodata': (RasterioIOError('.*'),)} if last else {}

    cat = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1', modifier=pc.sign_inplace)
    a, b = SEASONS[season]
    bb = box_bbox(lon, lat)
    items = cat.search(collections=['sentinel-2-l2a'], bbox=bb, datetime=f'{year}-{a}/{year}-{b}',
                       query={'eo:cloud_cover': {'lt': max_cloud}}).item_collection()
    items = sorted(items, key=lambda it: it.properties.get('eo:cloud_cover', 100))[:max_scenes]
    if not items:
        return None, None, 0
    g = box_grid(lon, lat)
    t = g['affineTransform']
    epsg = int(g['crsCode'].split(':')[1])
    bounds = (t['translateX'], t['translateY'] - BOX_PX * RES, t['translateX'] + BOX_PX * RES, t['translateY'])
    da = stackstac.stack(items, assets=BANDS_12 + ['SCL'], bounds=bounds, epsg=epsg, resolution=RES,
                         dtype='float32', fill_value=np.float32(np.nan), rescale=False, **extra)
    # per-scene offset (+1000 DN from baseline 04.00), matched to each time step by scene id
    base = {it.id: (-1000.0 if float(it.properties.get('s2:processing_baseline', '0')) >= 4.0 else 0.0) for it in items}
    import xarray as xr
    offs = xr.DataArray(np.array([base[i] for i in da.id.values], dtype='float32'), dims=['time'])
    ok = ~da.sel(band='SCL').isin([0, 1, 3, 8, 9, 10])
    spec = (da.sel(band=BANDS_12) + offs).clip(min=0).where(ok).median(dim='time', skipna=True).compute().values
    spec = np.nan_to_num(spec)[:, :BOX_PX, :BOX_PX]
    X = np.zeros((13, BOX_PX, BOX_PX), np.float32)
    for i, bnd in enumerate(BANDS_13):
        X[i] = 12.0 if bnd == 'B10' else spec[BANDS_12.index(bnd)]      # 12 DN = EuroSAT B10 mean
    wc_items = cat.search(collections=['esa-worldcover'], bbox=bb).item_collection()
    wc = np.zeros((BOX_PX, BOX_PX), np.uint16)
    if len(wc_items):
        w = stackstac.stack(wc_items, assets=['map'], bounds=bounds, epsg=epsg, resolution=RES,
                            dtype='float32', fill_value=np.float32(0), rescale=False)
        wc = np.nan_to_num(w.max(dim='time').sel(band='map').compute().values)[:BOX_PX, :BOX_PX].astype(np.uint16)
    return X.astype(np.uint16), wc, len(items)


def cut_patches(X, wc, min_valid=0.99):
    """512 x 512 box -> 64 patches of 64 x 64, dropping patches with no-data (all-zero pixels)."""
    P, W, O = [], [], []
    for r in range(0, BOX_PX, PATCH):
        for c in range(0, BOX_PX, PATCH):
            x = X[:, r:r + PATCH, c:c + PATCH]
            if (x.max(axis=0) > 0).mean() < min_valid:
                continue
            P.append(x); W.append(wc[r:r + PATCH, c:c + PATCH]); O.append((r, c))
    if not P:
        return np.empty((0, 13, PATCH, PATCH), np.uint16), np.empty((0, PATCH, PATCH), np.uint16), np.empty((0, 2), int)
    return np.stack(P), np.stack(W), np.array(O)


def worldcover_hint(wc_patches):
    """Majority shared class and its purity for each patch (hint only: check every patch by eye)."""
    codes = np.array(sorted(WORLDCOVER_TO_SHARED))
    lut = np.full(256, -1, int)
    for c in codes:
        lut[c] = SHARED_CLASSES.index(WORLDCOVER_TO_SHARED[c])
    shared = lut[np.clip(wc_patches, 0, 255)]
    hint, purity = [], []
    for s in shared.reshape(len(shared), -1):
        s = s[s >= 0]
        if len(s) == 0:
            hint.append(-1); purity.append(0.0); continue
        counts = np.bincount(s, minlength=len(SHARED_CLASSES))
        hint.append(int(counts.argmax())); purity.append(float(counts.max() / len(s)))
    return np.array(hint), np.array(purity)


def build_shards(centres, out_dir, years=(2023,), seasons=('spring', 'summer'), boxes_per_shard=16,
                 log=print, source='ee'):
    """Download every box x year x season and save shards of patches with their metadata.

    Shard k always holds boxes k*16 ... k*16+15, so re-running after a Colab disconnect skips
    the shards already on Drive and continues where it stopped.
    Each shard: X (n, 13, 64, 64) uint16, wc_hint, wc_purity, lon, lat, region, season, year, box_id, origin.
    source: 'ee' (Earth Engine, Level-1C, recommended) or 'pc' (Planetary Computer, Level-2A, no account).
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    fetch = fetch_box if source == 'ee' else fetch_box_pc
    (out_dir / 'PRODUCT.txt').write_text('Sentinel-2 L1C (Earth Engine)' if source == 'ee'
                                         else 'Sentinel-2 L2A (Planetary Computer), B10 filled with 12 DN')
    n_shards = math.ceil(len(centres) / boxes_per_shard)
    for k in range(n_shards):
        path = out_dir / f'shard_{k:03d}.npz'
        if path.exists():
            log(f'{path.name} already on Drive: skipped'); continue
        buf = {key: [] for key in ('X', 'hint', 'purity', 'lon', 'lat', 'region', 'season', 'year', 'box_id', 'origin')}
        for b in range(k * boxes_per_shard, min((k + 1) * boxes_per_shard, len(centres))):
            lon, lat = centres[b]
            for year in years:
                for season in seasons:
                    try:
                        X, wc, n = fetch(lon, lat, year, season)
                    except Exception as e:              # one bad box must not stop the run
                        log(f'box {b} {season} {year}: {type(e).__name__}: {e}'); continue
                    if X is None:
                        log(f'box {b} {season} {year}: no clear scene'); continue
                    P, W, O = cut_patches(X, wc)
                    h, p = worldcover_hint(W)
                    m = len(P)
                    for key, val in (('X', P), ('hint', h), ('purity', p), ('origin', O),
                                     ('lon', np.full(m, lon)), ('lat', np.full(m, lat)),
                                     ('region', np.full(m, region_of(lon))), ('season', np.full(m, season)),
                                     ('year', np.full(m, year)), ('box_id', np.full(m, b))):
                        buf[key].append(val)
        if not buf['X']:
            log(f'{path.name}: nothing downloaded'); continue
        np.savez_compressed(path, X=np.concatenate(buf['X']), wc_hint=np.concatenate(buf['hint']),
                            wc_purity=np.concatenate(buf['purity']), lon=np.concatenate(buf['lon']),
                            lat=np.concatenate(buf['lat']), region=np.concatenate(buf['region']),
                            season=np.concatenate(buf['season']), year=np.concatenate(buf['year']),
                            box_id=np.concatenate(buf['box_id']), origin=np.concatenate(buf['origin']))
        log(f'saved {path.name} ({k + 1}/{n_shards}): {sum(len(x) for x in buf["X"])} patches')


def candidate_test_patches(shard_dir, per_class=100, min_purity=0.8, seed=0, test_frac=0.2, per_box=12):
    """Pick patches for the Algerian land-cover test set.

    First reserves `test_frac` of the boxes (20 %, drawn per region so west, centre and east are all
    represented); test patches come ONLY from those boxes, and the other 80 % stay for self-supervised
    pretraining. Then up to `per_class` patches per shared class, WorldCover purity >= min_purity,
    at most `per_box` per box. Returns (table to label, reserved test box ids).
    """
    import pandas as pd
    rows = []
    for f in sorted(Path(shard_dir).glob('shard_*.npz')):
        z = np.load(f)
        meta = {k: z[k] for k in ('box_id', 'region', 'season', 'wc_hint', 'wc_purity')}   # small arrays, read once
        for i in range(len(meta['box_id'])):
            h = int(meta['wc_hint'][i])
            rows.append({'shard': f.stem, 'i': i, 'box_id': int(meta['box_id'][i]), 'region': str(meta['region'][i]),
                         'season': str(meta['season'][i]), 'hint': SHARED_CLASSES[h] if h >= 0 else 'none',
                         'purity': float(meta['wc_purity'][i])})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    boxes = df[['box_id', 'region']].drop_duplicates()
    test_boxes = []
    for _, g in boxes.groupby('region'):
        ids = g.box_id.to_numpy()
        test_boxes += rng.choice(ids, max(1, int(round(len(ids) * test_frac))), replace=False).tolist()
    test_boxes = sorted(int(b) for b in test_boxes)
    df = df[df.box_id.isin(test_boxes) & (df.purity >= min_purity) & (df.hint != 'none')]
    df = df.sample(frac=1, random_state=seed).groupby('box_id').head(per_box)
    df = df.groupby('hint').head(per_class).sort_values(['hint', 'region']).reset_index(drop=True)
    return df, test_boxes
