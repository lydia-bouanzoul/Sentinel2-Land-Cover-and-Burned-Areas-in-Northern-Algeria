"""A1 - Repository inventory and data audit for Task 5 (student 1).

Walks a local Drive event folder or a synthetic project built by `src.evaluation.synthetic`, lists
every Task-5 asset with size / format / band count /
tile count / mask values, and writes:

    data_inventory.csv   one row per file or array asset (events + split files)
    event_list.csv       one row per fire event with dates, georef, tile counts, burned stats
    DATA_GAPS.md         what is missing / flagged, with the exact consequence for Task 5

No field is assumed to exist: optional metadata is read with defaults and missing files are reported
as rows instead of crashing the inventory.

Run:
    python -m src.inventory
    python -m src.inventory --event_dir /path/to/algeria_processed --data_meta /path/to/data_meta \
        --out task5_part1
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from .masks import DNBR_BURNED
from .task5_common import (EVENTS, all_events, event_path, is_synthetic, load_event_meta,
                           load_split, write_csv)

DEFAULT_ROOT = Path('task5_part1')


def sha256_head(path, n=1 << 20):
    """Hash of the first n bytes + file size, as a light provenance fingerprint."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read(n))
    return f'{h.hexdigest()[:12]}:{Path(path).stat().st_size}'


def _inspect_npz(path):
    """Shapes, dtypes and mask values of an event npz (or None when unreadable)."""
    try:
        z = np.load(path)
    except Exception as exc:                                  # a corrupt file is reported, not fatal
        return {'detail': f'UNREADABLE: {exc}', 'size_bytes': Path(path).stat().st_size}
    arrays = []
    for k in z.files:
        a = z[k]
        arrays.append(f'{k}{getattr(a, "shape", "")}:{getattr(a, "dtype", "")}')
    out = {'arrays': '; '.join(arrays), 'size_bytes': Path(path).stat().st_size}
    if 'mask' in z.files:
        vals = [int(v) for v in np.unique(z['mask'])]
        out['mask_values'] = vals
        out['burned_fraction'] = round(float((z['mask'] == 1).mean()), 4)
    return out


def inventory_rows(event_dir, data_meta_dir, events, repo_files=None):
    """One row per asset: the four event archives, their full-scene archives and metadata."""
    rows = []
    event_dir, data_meta_dir = Path(event_dir), Path(data_meta_dir)

    def add(path, kind, event='', detail='', size=None, fingerprint=''):
        p = Path(path)
        exists = p.exists()
        rows.append({'path': str(p), 'asset_type': kind, 'event': event,
                    'size_bytes': int(size if size is not None else (p.stat().st_size if exists else -1)),
                    'detail': detail, 'fingerprint': fingerprint,
                    'checked_at': datetime.date.today().isoformat(),
                    'status': 'ok' if exists else 'MISSING'})

    for ev in events:
        meta = load_event_meta(event_dir, ev, data_meta_dir)
        npz = event_path(event_dir, ev)
        if npz.exists():
            info = _inspect_npz(npz)
            add(npz, 'tile archive (X, X_pre, mask, origins, dnbr)', ev,
                detail=(f"{info.get('arrays', '')}; mask values {info.get('mask_values', '')}; "
                        f"burned {info.get('burned_fraction', '')}"), fingerprint=sha256_head(npz))
        else:
            add(npz, 'tile archive (X, X_pre, mask, origins, dnbr)', ev, detail='MISSING')
        full = event_dir / f'{ev}_full.npz'
        if full.exists():
            info = _inspect_npz(full)
            add(full, 'full-scene archive (dnbr, mask, post)', ev,
                detail=info.get('arrays', ''), fingerprint=sha256_head(full))
        else:
            add(full, 'full-scene archive (dnbr, mask, post)', ev, detail='MISSING')
        for path, kind in ((event_dir / f'{ev}.json', 'event metadata (events folder)'),
                          (data_meta_dir / f'{ev}.json', 'event metadata (data_meta)')):
            if path.exists():
                add(path, kind, ev, detail=f"synthetic={is_synthetic(meta)}; "
                                          f"n_tiles={meta.get('n_tiles', '?')}", fingerprint=sha256_head(path))
            else:
                add(path, kind, ev, detail='MISSING')
        add(event_dir / f'{ev}_check.png', 'quick-look PNG', ev,
            detail='' if (event_dir / f'{ev}_check.png').exists() else 'MISSING (optional)')

    repo_files = Path(repo_files) if repo_files else None
    if repo_files and repo_files.exists():
        add(repo_files / 'splits' / 'events_split.json', 'repo split file', '', 'splits/events_split.json')
        loeo = repo_files / 'splits' / 'events_loeo.json'
        if loeo.exists():
            add(loeo, 'repo split file (optional)', '', 'splits/events_loeo.json')
        for ev in events:
            add(repo_files / 'data_meta' / f'{ev}.json', 'repo event metadata', ev,
                detail='repo_files copy')
    return rows


def _r(v, nd=4):
    """Round a numeric metadata value for a tidy table; leave strings alone."""
    return round(float(v), nd) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def event_rows(event_dir, data_meta_dir, events):
    """One row per event, with every optional field defaulted (no KeyError on a new export)."""
    out = []
    synthetic_flags = []
    for ev in events:
        m = load_event_meta(event_dir, ev, data_meta_dir)
        g = m.get('georef', {}) or {}
        synthetic = is_synthetic(m)
        synthetic_flags.append(synthetic)
        out.append({
            'event': ev, 'region': m.get('region', ''), 'fire_date': m.get('fire_date', ''),
            'pre_window': ' .. '.join(m.get('pre', []) or ['', '']),
            'post_window': ' .. '.join(m.get('post', []) or ['', '']),
            'bbox_lonlat': json.dumps(m.get('bbox', [])), 'product': m.get('product', ''),
            'n_bands': len(m.get('bands', [])), 'bands': ','.join(m.get('bands', [])),
            'crs': g.get('crs', ''), 'res_m': g.get('res_m', ''), 'patch_px': m.get('patch', ''),
            'n_tiles': m.get('n_tiles', ''), 'dnbr_threshold': _r(m.get('dnbr_threshold', DNBR_BURNED)),
            'dnbr_offset': _r(m.get('dnbr_offset', '')),
            'burned_fraction': _r(m.get('burned_fraction', '')),
            'burned_area_ha_box': _r(m.get('burned_area_ha_box', '')),
            'source': str(m.get('source', ''))[:240], 'verified': m.get('verified', ''),
            'synthetic': synthetic})
    if not any(synthetic_flags):
        for row in out:
            row.pop('synthetic')
    return out


def data_gaps_md(inv, event_dir, repo_files, synthetic):
    missing = [r for r in inv if r['status'] != 'ok' and r['asset_type'] != 'quick-look PNG']
    optional_missing = [r for r in inv if r['status'] != 'ok' and r['asset_type'] == 'quick-look PNG']
    lines = ['# Data gaps and flagged items (A1)', '',
             f'_Inventory generated {datetime.date.today().isoformat()} against `{event_dir}` '
             f'(repo files: `{repo_files}`). Full file list: `data_inventory.csv`._', '',
             '## Missing / flagged assets']
    if not missing and not optional_missing:
        lines.append('- None: every expected event archive, metadata file and split file is present.')
    for r in missing:
        lines.append(f'- `{r["path"]}` ({r["asset_type"]}) - MISSING')
    if optional_missing:
        lines.append(f'- {len(optional_missing)} optional quick-look PNG(s) not present (A2 can '
                     f'generate QA previews).')
    if synthetic:
        lines += ['', '> **This inventory describes a SYNTHETIC project** built by '
                 '`src.evaluation.synthetic` so the pipeline runs without the team Drive. '
                 'Its numbers are not real burned-area measurements. For the real events, pass '
                 '`--event_dir` pointing at the Drive `algeria_processed` folder.']
    lines += ['', '## Known data-quality findings (detailed audit in A3: src.mask_audit)',
              '- **F1 - label provenance is dNBR, not an independent product.** The reference masks '
              'are produced by thresholding offset-corrected dNBR (0.27, morphological opening, '
              'small-hole fill, water/cloud -> 255). They are *provisional* labels; scores of the '
              'dNBR baseline against them are an upper bound, not an independent accuracy claim.',
              '- **F2 - internal consistency.** The stored dNBR is reproducible from the delivered '
              'pre/post tiles with NBR(B08, B12); A2/A3 recompute it and report the regression.',
              '- **F3 - no SCL band in the 12-band tiles.** Cloud/shadow/water invalid pixels are '
              'folded into mask 255, but per-pixel cloud flags for new predictions cannot be derived; '
              'the valid mask uses the DN>0 rule.',
              '- **F4 - hand correction pending.** `manual_correction` records are empty; A3 writes '
              'the review-priority list and `src.masks.correct_mask` consumes `drop_ids`, '
              '`erase_boxes` and `add_boxes`.',
              '- **F5 - one Task 2 land-cover prediction file** (`preds/rf_b0.01_seed0_test.csv`) is '
              'not part of Task 5 and does not affect it.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', default=str(DEFAULT_ROOT / 'data' / 'processed' / 'events'),
                    help='folder with the <event>.npz fire tiles (full Drive data or generated fixture)')
    ap.add_argument('--data_meta', default=None, help='folder with <event>.json (default: the event folder)')
    ap.add_argument('--splits', default=None, help='split file (default: task5_part1/splits/events_split.json)')
    ap.add_argument('--events', nargs='+', default=None, help='restrict to these events (default: the split)')
    ap.add_argument('--repo_files', default=None, help='folder with splits/ (default: the repo splits/)')
    ap.add_argument('--out', default=str(DEFAULT_ROOT), help='output folder for the inventory CSVs and DATA_GAPS.md')
    a = ap.parse_args(argv)

    event_dir = Path(a.event_dir)
    if not event_dir.exists():
        raise SystemExit(f'event folder not found: {event_dir}\nProvide a local copy of the full event '
                         'tiles with --event_dir. For an isolated offline fixture, run '
                         'python scripts/make_synthetic_event.py --all and point --event_dir at '
                         'synthetic_data/data/processed/events (those outputs are synthetic).')
    data_meta = Path(a.data_meta) if a.data_meta else event_dir
    split_path = a.splits or str(DEFAULT_ROOT / 'splits' / 'events_split.json')
    if Path(split_path).exists():
        splits = load_split(split_path)
        events = a.events or all_events(splits)
    else:
        events = a.events or EVENTS
    repo_files = Path(a.repo_files) if a.repo_files else Path('splits')

    inv = inventory_rows(event_dir, data_meta, events, repo_files if repo_files.exists() else None)
    evs = event_rows(event_dir, data_meta, events)
    out = Path(a.out)
    write_csv(out / 'data_inventory.csv', inv)
    write_csv(out / 'event_list.csv', evs)
    synthetic = any(is_synthetic(load_event_meta(event_dir, e, data_meta)) for e in events)
    (out / 'DATA_GAPS.md').write_text(data_gaps_md(inv, event_dir, repo_files, synthetic))
    missing = sum(1 for r in inv if r['status'] != 'ok')
    print(f'data_inventory.csv: {len(inv)} rows; event_list.csv: {len(evs)} events; '
          f'missing/optional: {missing}; synthetic: {synthetic}')
    print(f'DATA_GAPS.md -> {out / "DATA_GAPS.md"}')


if __name__ == '__main__':
    main()
