"""Download the REAL fire-event tiles from Planetary Computer (the team's own pipeline).

Calls src.fire_events.build_event with the exact boxes/dates of the team's data_meta
(lydia-bouanzoul/Sentinel2-Land-Cover-and-Burned-Areas-in-Northern-Algeria), so the delivered
tiles are real Sentinel-2 L2A composites with real burn scars - NOT synthetic circles.

Usage (from the bundle root):
    python ../scripts/download_real_events.py event_A_Tizi_Ouzou_2021 [...]
    python ../scripts/download_real_events.py --all
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'work' / 't5app'
sys.path.insert(0, str(ROOT))

from src.fire_events import build_event  # noqa: E402  (team code, imported not reimplemented)

OUT = ROOT / 'task5_part1' / 'data' / 'processed' / 'events'

# Exact event configs from the team's data_meta/*.json (repo commit 342aa95).
EVENTS = {
    'event_A_Tizi_Ouzou_2021': {
        'region': 'Tizi Ouzou',
        'bbox': [4.1427, 36.4851, 4.2993, 36.6109],
        'pre': ['2021-07-15', '2021-08-05'],
        'post': ['2021-08-20', '2021-09-15'],
        'fire_date': '2021-08-09',
        'source': 'Copernicus EMS rapid mapping EMSR533: https://emergency.copernicus.eu/mapping/list-of-components/EMSR533',
        'verified': True,
    },
    'event_B_Bejaia_2023': {
        'region': 'Bejaia (Toudja / Beni Ksila)',
        'bbox': [4.7112, 36.7488, 4.8682, 36.8746],
        'pre': ['2023-07-01', '2023-07-20'],
        'post': ['2023-08-01', '2023-08-25'],
        'fire_date': '2023-07-24',
        'source': 'International Charter activation 831 (24 Jul 2023); DLR ZKI ACT160: https://activations.zki.dlr.de/en/activations/items/ACT160/',
        'verified': True,
    },
    'event_C_Eltarf_2022': {
        'region': 'El Tarf',
        'bbox': [8.2358, 36.6862, 8.3928, 36.8120],
        'pre': ['2022-07-20', '2022-08-10'],
        'post': ['2022-08-22', '2022-09-15'],
        'fire_date': '2022-08-15',
        'source': 'ECHO Daily Flash 19 Aug 2022 (JRC EFFIS, GWIS): https://reliefweb.int/report/algeria/algeria-wildfires-update-aps-jrc-effis-jrc-gwis-media-echo-daily-flash-19-august-2022',
        'verified': True,
    },
    'event_D_jijel_2026': {
        'region': 'Jijel',
        'bbox': [5.5637, 36.5421, 5.7203, 36.6679],
        'pre': ['2026-08-01', '2026-08-22'],
        'post': ['2026-09-05', '2026-09-30'],
        'fire_date': '2026-08-26',
        'source': 'Fires 26-29 Aug 2026 in Jijel (APS 29 Aug 2026; AP/Africanews 28 Aug 2026)',
        'verified': True,
    },
}


def main(argv):
    names = argv or list(EVENTS)
    if names == ['--all']:
        names = list(EVENTS)
    for name in names:
        print(f'\n########## {name} ##########', flush=True)
        t0 = time.time()
        build_event(name, EVENTS[name], OUT, show=False, rebuild=True)
        print(f'>> {name} done in {time.time() - t0:.0f}s', flush=True)
    # summary
    for name in names:
        meta = json.loads((OUT / f'{name}.json').read_text())
        print(name, '->', {k: meta[k] for k in ('n_tiles', 'burned_fraction', 'burned_area_ha_box', 'dnbr_offset')})


if __name__ == '__main__':
    main(sys.argv[1:])
