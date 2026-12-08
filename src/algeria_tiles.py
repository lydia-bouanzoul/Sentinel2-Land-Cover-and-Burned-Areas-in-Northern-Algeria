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


def build_shards(centres, out_dir, years=(2023,), seasons=('spring', 'summer'), shard_size=2048, log=print):
    """Download every box x year x season and save shards of patches with their metadata.

    Each shard: X (n, 13, 64, 64) uint16, wc_hint, wc_purity, lon, lat, region, season, year, box_id.
    Re-running skips shards already on Drive, so a Colab disconnect loses at most one shard.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    buf = {k: [] for k in ('X', 'hint', 'purity', 'lon', 'lat', 'region', 'season', 'year', 'box_id', 'origin')}
    shard_id, done = 0, {f.stem for f in out_dir.glob('shard_*.npz')}

    def flush():
        nonlocal shard_id
        if buf['X']:
            name = f'shard_{shard_id:03d}'
            if name not in done:
                np.savez_compressed(out_dir / f'{name}.npz', X=np.concatenate(buf['X']),
                                    wc_hint=np.concatenate(buf['hint']), wc_purity=np.concatenate(buf['purity']),
                                    lon=np.concatenate(buf['lon']), lat=np.concatenate(buf['lat']),
                                    region=np.concatenate(buf['region']), season=np.concatenate(buf['season']),
                                    year=np.concatenate(buf['year']), box_id=np.concatenate(buf['box_id']),
                                    origin=np.concatenate(buf['origin']))
                log(f'saved {name}: {sum(len(x) for x in buf["X"])} patches')
            shard_id += 1
            for v in buf.values():
                v.clear()

    for b, (lon, lat) in enumerate(centres):
        for year in years:
            for season in seasons:
                try:
                    X, wc, n = fetch_box(lon, lat, year, season)
                except Exception as e:                  # one bad box must not stop the run
                    log(f'box {b} {season} {year}: {e}'); continue
                if X is None:
                    log(f'box {b} {season} {year}: no clear scene'); continue
                P, W, O = cut_patches(X, wc)
                h, p = worldcover_hint(W)
                k = len(P)
                for key, val in (('X', P), ('hint', h), ('purity', p), ('origin', O),
                                 ('lon', np.full(k, lon)), ('lat', np.full(k, lat)),
                                 ('region', np.full(k, region_of(lon))), ('season', np.full(k, season)),
                                 ('year', np.full(k, year)), ('box_id', np.full(k, b))):
                    buf[key].append(val)
                if sum(len(x) for x in buf['X']) >= shard_size:
                    flush()
    flush()


def candidate_test_patches(shard_dir, per_class=100, min_purity=0.8, seed=0, regions=None):
    """Pick patches for the Algerian land-cover test set: up to `per_class` per shared class,
    WorldCover purity >= min_purity, at most 4 patches per box (spreads them over the territory).
    Returns a DataFrame to label by eye (columns label_1 and label_2 for two annotators)."""
    import pandas as pd
    rows = []
    for f in sorted(Path(shard_dir).glob('shard_*.npz')):
        z = np.load(f)
        for i in range(len(z['X'])):
            rows.append({'shard': f.stem, 'i': i, 'box_id': int(z['box_id'][i]), 'region': str(z['region'][i]),
                         'season': str(z['season'][i]), 'hint': SHARED_CLASSES[z['wc_hint'][i]] if z['wc_hint'][i] >= 0 else 'none',
                         'purity': float(z['wc_purity'][i])})
    df = pd.DataFrame(rows)
    df = df[(df.purity >= min_purity) & (df.hint != 'none')]
    if regions is not None:
        df = df[df.region.isin(regions)]
    df = df.sample(frac=1, random_state=seed).groupby('box_id').head(4)
    df = df.groupby('hint').head(per_class).sort_values(['hint', 'region']).reset_index(drop=True)
    df['label_1'], df['label_2'] = '', ''
    return df
