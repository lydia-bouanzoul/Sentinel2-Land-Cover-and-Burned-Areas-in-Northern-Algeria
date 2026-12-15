"""A1 - Repository inventory and data audit for Task 5 (Student 1).

Walks the shared Drive folder, lists every Task-5-relevant asset with size / format / CRS /
band count / acquisition dates, and writes:
    data_inventory.csv   one row per file or array asset (fire events + repo files + hand-offs)
    event_list.csv       one row per fire event with dates, georef, tile counts, burned stats
    DATA_GAPS.md         what is missing / flagged, with the exact consequence for Task 5

Run:  python -m src.inventory --drive /path/to/pattern_recognition
"""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

from .common import seed_everything,  PKG_ROOT, event_dir, load_config, load_event_meta, repo_files_dir

EVENTS = ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023', 'event_C_Eltarf_2022', 'event_D_jijel_2026']


def sha256_head(path, n=1 << 20):
    """Hash of the first n bytes + file size, as a light provenance fingerprint."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read(n))
    return f"{h.hexdigest()[:12]}:{path.stat().st_size}"


def inventory_rows(cfg):
    rows = []
    edir, rdir = event_dir(cfg), repo_files_dir(cfg)

    def add(path, kind, event='', detail=''):
        p = Path(path)
        rows.append({
            'path': str(p.relative_to(cfg['_drive'])) if p.is_relative_to(cfg['_drive']) else str(p),
            'asset_type': kind, 'event': event, 'size_bytes': p.stat().st_size if p.exists() else -1,
            'detail': detail, 'fingerprint': sha256_head(p) if p.exists() and kind == 'file' else '',
            'checked_at': datetime.date.today().isoformat()})

    for ev in EVENTS:
        meta = load_event_meta(cfg, ev)
        for suffix, kind in [('.npz', 'tile archive (X, X_pre, mask, origins, dnbr)'),
                             ('_full.npz', 'full-scene archive (dnbr, mask, post)'),
                             ('.json', 'event metadata'), ('_check.png', 'quick-look PNG')]:
            p = edir / f'{ev}{suffix}'
            if not p.exists():
                rows.append({'path': f'algeria_processed/{ev}{suffix}', 'asset_type': kind, 'event': ev,
                             'size_bytes': -1, 'detail': 'MISSING', 'fingerprint': '',
                             'checked_at': datetime.date.today().isoformat()})
                continue
            detail = kind
            if suffix == '.json':
                detail = (f"{meta['product']}; bands={','.join(meta['bands'])}; "
                          f"pre={meta['pre'][0]}..{meta['pre'][1]} post={meta['post'][0]}..{meta['post'][1]}; "
                          f"{meta['georef']['crs']} @ {meta['georef']['res_m']} m")
            add(p, kind, ev, detail)

    for rel in ['splits/events_split.json', 'splits/events_loeo.json',
                'data_meta/event_A_Tizi_Ouzou_2021.json', 'data_meta/event_B_Bejaia_2023.json',
                'data_meta/event_C_Eltarf_2022.json', 'data_meta/event_D_jijel_2026.json']:
        add(rdir / rel, 'repo file', '', rel)

    t3 = cfg['_drive'] / 'upload_task3' / 'task3_for_T5'
    for p in sorted(t3.glob('*')):
        add(p, 'Task 3 hand-off (encoder for the U-Net)', '', p.name)

    t2 = cfg['_drive'] / 'preds' / 'pixelrf_fixed_event_D_jijel_2026.npy'
    if t2.exists():
        add(t2, 'Task 2 pixel-RF prediction (event D, continuity check)', 'event_D_jijel_2026')
    return rows


def event_rows(cfg):
    out = []
    for ev in EVENTS:
        m = load_event_meta(cfg, ev)
        g = m['georef']
        out.append({
            'event': ev, 'region': m['region'], 'fire_date': m['fire_date'],
            'pre_window': f"{m['pre'][0]} .. {m['pre'][1]}", 'post_window': f"{m['post'][0]} .. {m['post'][1]}",
            'bbox_lonlat': json.dumps(m['bbox']), 'product': m['product'],
            'n_bands': len(m['bands']), 'bands': ','.join(m['bands']),
            'crs': g['crs'], 'res_m': g['res_m'], 'patch_px': m['patch'],
            'n_tiles': m['n_tiles'], 'dnbr_threshold': m['dnbr_threshold'], 'dnbr_offset': m['dnbr_offset'],
            'burned_fraction': round(m['burned_fraction'], 4), 'burned_area_ha_box': m['burned_area_ha_box'],
            'source': m['source'], 'verified': m['verified']})
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--drive', default=None)
    args = ap.parse_args()
    cfg = load_config()
    if args.drive:
        cfg['_drive'] = str(args.drive)
    seed_everything(cfg['evaluation']['seed'])

    out_root = PKG_ROOT
    inv, evs = inventory_rows(cfg), event_rows(cfg)
    write_csv(out_root / 'data_inventory.csv', inv)
    write_csv(out_root / 'event_list.csv', evs)

    missing = [r for r in inv if r['size_bytes'] == -1]
    lines = ['# Data gaps and flagged items (A1)', '',
             f'_Inventory generated {datetime.date.today().isoformat()} against '
             f'`{cfg["_drive"]}`. Full file list: `data_inventory.csv`._', '',
             '## Missing / flagged assets']
    if not missing:
        lines.append('- None: every expected fire-event archive, metadata file, split file and '
                     'Task 3 hand-off is present.')
    else:
        for r in missing:
            lines.append(f'- `{r["path"]}` ({r["asset_type"]}) - MISSING')

    lines += ['', '## Known data-quality findings (detailed audit in A3: src/mask_audit.py)',
              '- **F1 - label provenance is dNBR, not an independent product.** The reference masks in',
              '  `algeria_processed/event_*.npz` were produced by thresholding offset-corrected dNBR',
              '  (0.27, morphological opening, small-hole fill, water/SCL -> 255). They are the team\'s',
              '  *provisional* labels; scores of the dNBR baseline against them are an upper bound, not',
              '  an independent accuracy claim. The independent reference to obtain is the Copernicus',
              '  EMS rapid-mapping product quoted in each event\'s `source` field (e.g. EMSR533 for',
              '  Tizi Ouzou / Bejaia); `src.evaluation.metrics` accepts such masks as drop-in.',
              '- **F2 - internal consistency VERIFIED.** The stored dNBR is exactly reproducible from',
              '  the delivered pre/post tiles with the documented formula (NBR(B08,B12), correlation 1.00,',
              '  regression slope 1.00; float16 storage only). Tiles match the full-scene arrays at their',
              '  origins (max diff = 0 for dNBR, float16 rounding for reflectance). The ~2-4 % mask-vs-',
              '  plain-threshold disagreements are the documented cleanup steps (opening, small-hole',
              '  fill, water/cloud -> 255), not a data mismatch.',
              '- **F3 - no SCL band in the delivered 12-band tiles.** Cloud/shadow/water invalid pixels',
              '  are already folded into the mask value 255 (unknown), but per-pixel cloud flags for',
              '  *new* predictions cannot be derived; the valid mask is built from reflectance > 0',
              '  across bands. Documented as a limitation.',
              '- **F4 - hand correction of tiles (30-50 planned) has not been done by a human yet.**',
              '  The `manual_correction` record of event D is empty (drop_ids / erase_boxes /',
              '  add_boxes all empty). A3 produces the review-priority list',
              '  (`results/task5_review_priority.csv`) and the correction workflow (src/masks.py:',
              '  `correct_mask`) so the team can execute it quickly.',
              '- **F5 - one Task 2 land-cover prediction file failed to download from the Drive**',
              '  (`preds/rf_b0.01_seed0_test.csv`); it belongs to the classification workstream and does',
              '  not affect Task 5.']

    (out_root / 'DATA_GAPS.md').write_text('\n'.join(lines) + '\n')
    print(f'data_inventory.csv: {len(inv)} rows; event_list.csv: {len(evs)} events; '
          f'missing: {len(missing)}')
    print((out_root / 'DATA_GAPS.md').read_text()[:400])


if __name__ == '__main__':
    main()
