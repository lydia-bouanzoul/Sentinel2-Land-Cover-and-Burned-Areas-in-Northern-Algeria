"""Task 5 part 1 demonstration application (student 1) - Tkinter GUI + headless self-test.

A desktop app for the Task 5 defense: pick a tile of a fire event (or upload a .npz tile), choose the
methods (U-Net, dNBR, pixel RF), and see the post-fire RGB, the reference mask, the probability /
dNBR maps and the prediction overlays next to the reference, with the frozen thresholds, the tile
metrics and the burned area in hectares when the pixel size is known.

Interface (v4, Dec 2026): a refined dark dashboard that opens showing REAL satellite imagery of the
actual Algerian fire events instead of a placeholder. The data layer resolves the source in order
(1) the full events folder on disk, (2) the bundled `task5_part1/app_samples/` sample tiles (REAL
Sentinel-2 L2A tiles of the four events, committed to git), so a fresh clone of the repository runs
the app with real imagery and real inference out of the box - the compact demo models
(`app_samples/demo_unet.pt`, `app_samples/demo_pixel_rf.joblib`) are bundled with the samples and are
auto-discovered by `src.demo_predict`. A slim gradient brand bar, carded controls with hover states,
per-method status pills with live values, an event gallery (key G) for the live demo, and the 2x3
results panel with a caption bar scale with the window. Keyboard shortcuts (arrows, Enter, Ctrl+S, R,
G) drive the whole demo without the mouse.

Every control of the v3 layout is kept: event combo, tile stepper with prev / next / random, Load
tile, Upload .npz, three method toggles, both thresholds with live values and reset-to-frozen
buttons, checkpoint and RF paths with Browse, Reload models, Predict and Save PNG.

It calls ONLY `src.demo_predict.predict_tile` (the prediction contract) - it never reimplements
preprocessing. Input: a 12-band Sentinel-2 tile (64x64 or any HxW, H/W multiples of 16 for the U-Net),
bands in `src.bands.BANDS_12` order, reflectance DN (uint16, x10000) or float reflectance. An
arbitrary RGB JPEG is not valid input: the app reports it instead of crashing.

Why Tkinter and not Streamlit: tkinter is in the Python standard library on Windows, macOS and most
Linux distributions, so a fresh clone runs the app on any PC without installing a web framework. The
prediction path is identical to the CLI (`python -m src.demo_predict`) and is covered by
`--selftest` and `tests/test_task5_part1.py`.

    python -m src.task5_app                 # open the window (needs a display)
    python -m src.task5_app --selftest      # headless: predict one tile, print JSON (CI / no display)
    python -m src.task5_app --figure demo.png   # headless: render the same panel to a PNG
    python -m src.task5_app --gui-test      # construct the window and exit (used under xvfb-run)

On a fresh clone (no `data/processed/events`, no `models/`) the app automatically falls back to the
bundled app_samples tiles and demo models, so the very first window already shows actual Sentinel-2
burn tiles of the four events (A Tizi Ouzou 2021, B Bejaia 2023, C El Tarf 2022, D Jijel 2026).
"""
import argparse
import base64
import io
import json
from pathlib import Path
import queue
import re
import threading
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, ttk

import matplotlib
matplotlib.use('Agg')                    # render the figure to a PNG buffer; no TkAgg needed
import matplotlib.figure
import numpy as np

from .bands import BANDS_12
from .demo_predict import (DEFAULT_ROOT, BurnDemo, find_checkpoint, find_rf_model, predict_tile)
from .evaluation.evaluator import Event
from .evaluation.metrics import burned_area_ha, confusion_counts, metrics_from_counts
from .masks import DNBR_BURNED
from .task5_common import (EVENTS, SHORT, all_events, is_synthetic, load_event_meta,
                           load_split, mask_overlay, rgb_quicklook)

# --------------------------------------------------------------------------- theme
THEME = {
    'bg':     '#0b101b',   # window background (near-black navy)
    'bg2':    '#0d1424',   # slightly raised strips (header, status bar)
    'panel':  '#131a2b',   # cards / figure background
    'panel2': '#1b2439',   # inputs, buttons
    'panel3': '#27334e',   # hover
    'border': '#25334e',
    'border2':'#303f5f',   # focus borders
    'text':   '#eef2f8',
    'muted':  '#8fa1bd',
    'accent': '#38bdf8',   # primary (sky)
    'accent2':'#0ea5e9',
    'accent3':'#7dd3fc',
    'violet': '#a78bfa',   # brand bar gradient end
    'ok':     '#34d399',
    'warn':   '#fbbf24',
    'err':    '#f87171',
    'unet':   '#8bb8ff',   # per-method metric colors
    'dnbr':   '#f5b06c',
    'rf':     '#5fd68d',
}
METHOD_LABEL = {'unet': 'U-Net', 'dnbr': 'dNBR', 'rf': 'pixel RF'}
DEFAULT_PROB_THRESHOLD = 0.55
GRADIENT = ('#38bdf8', '#7cc7fd', '#a78bfa')      # brand bar: sky -> violet

# Regions / dates of the four ACTUAL fire events, used when no data_meta JSON is reachable
# (fresh clone of the team repository ships data_meta/<event>.json with the same values).
EVENTS_INFO = {
    'event_A_Tizi_Ouzou_2021': ('Tizi Ouzou', '2021-08-09'),
    'event_B_Bejaia_2023': ('Bejaia', '2023-07-24'),
    'event_C_Eltarf_2022': ('El Tarf', '2022-08-15'),
    'event_D_jijel_2026': ('Jijel', '2026-08-26'),
}


def _pick_font(candidates, default):
    try:
        families = set(tkfont.families())
        for name in candidates:
            if name in families:
                return name
    except Exception:
        pass
    return default


def _res_m(meta):
    return meta.get('res_m') or meta.get('georef', {}).get('res_m')


# --------------------------------------------------------------------------- data sources
class EventSource:
    """Full events folder: one <event>.npz with all tiles (the team Drive copy / the local install)."""

    kind = 'events'
    label = 'full events on disk'

    def __init__(self, root, splits_path=None):
        self.root = Path(root)
        self.events = _available_events(self.root, splits_path)

    def n_tiles(self, event):
        return len(np.load(self.root / f'{event}.npz')['X'])

    def load(self, event, tile):
        ev = Event(self.root, event, 'mask_manual')
        z = np.load(self.root / f'{event}.npz')
        i = int(tile) % len(ev.X)
        meta = load_event_meta(self.root, event)
        meta.setdefault('event', event)
        return {'ev': ev, 'x': z['X'][i], 'x_pre': z['X_pre'][i] if 'X_pre' in z.files else None,
                'ref': ev.ref[i], 'valid': ev.valid[i], 'meta': meta,
                'tile': i, 'event': event, 'n_tiles': len(ev.X), 'source': self}


class SampleSource:
    """Bundled app_samples folder: REAL Sentinel-2 tiles of the four events, one tile per file."""

    kind = 'samples'
    label = 'bundled app_samples tiles'

    def __init__(self, root, meta_dirs=()):
        self.root = Path(root)
        self.meta_dirs = [Path(d) for d in meta_dirs]
        self.files = {}
        for p in sorted(self.root.glob('sample_*.npz')):
            m = re.match(r'^sample_(event_.+?)(?:_t(\d+))?$', p.stem)
            if not m:
                continue
            event, tidx = m.group(1), (int(m.group(2)) if m.group(2) else -1)
            self.files.setdefault(event, []).append((tidx, p))
        for e in self.files:
            self.files[e].sort(key=lambda tp: (0 if tp[0] < 0 else 1, tp[0]))  # showcase tile first
        self.events = [e for e in EVENTS if e in self.files] or list(self.files)

    def n_tiles(self, event):
        return len(self.files.get(event, ()))

    def _meta(self, event):
        meta = {}
        for d in self.meta_dirs:
            meta.update(load_event_meta(d, event) or {})
        if not (meta.get('region') and meta.get('fire_date')):
            region, date = EVENTS_INFO.get(event, ('', ''))
            meta.setdefault('region', region)
            meta.setdefault('fire_date', date)
        if not meta.get('product'):
            meta['product'] = 'Sentinel-2 L2A (Planetary Computer)'
        meta.setdefault('synthetic', False)
        meta['event'] = event
        return meta

    def load(self, event, tile):
        lst = self.files[event]
        i = int(tile) % len(lst)
        _, path = lst[i]
        z = np.load(path)
        x, x_pre, ref = z['X'], z['X_pre'] if 'X_pre' in z.files else None, z['mask']
        zero = (x == 0).any(axis=0)
        if x_pre is not None:
            zero = zero | (x_pre == 0).any(axis=0)
        meta = self._meta(event)
        meta['res_m'] = int(z['res_m']) if 'res_m' in z.files else meta.get('res_m', 10)
        if 'dnbr_offset' in z.files:
            meta['dnbr_offset'] = float(z['dnbr_offset'])
        if 'tile_index' in z.files:
            meta['tile_index'] = int(z['tile_index'])
        return {'ev': None, 'x': x, 'x_pre': x_pre, 'ref': ref, 'valid': ~zero,
                'meta': meta, 'tile': i, 'event': event, 'n_tiles': len(lst), 'source': self}


def resolve_data_source(event_dir=None, splits=None):
    """The data the app runs on, best available: full events folder, else the bundled samples.

    Returns a source object (EventSource / SampleSource) or None when nothing is usable. The
    bundled samples are REAL Sentinel-2 tiles of the four events committed with the repository,
    so a fresh clone always gets real imagery - never a placeholder.
    """
    explicit = Path(event_dir) if event_dir else None
    splits_path = splits or (DEFAULT_ROOT / 'splits' / 'events_split.json')
    if explicit and explicit.exists() and list(explicit.glob('*.npz')):
        return EventSource(explicit, splits_path)
    default = DEFAULT_ROOT / 'data' / 'processed' / 'events'
    if default.exists() and list(default.glob('*.npz')):
        return EventSource(default, splits_path)
    samples = DEFAULT_ROOT / 'app_samples'
    if samples.exists() and list(samples.glob('sample_*.npz')):
        meta_dirs = [DEFAULT_ROOT / 'data' / 'processed' / 'data_meta',
                     DEFAULT_ROOT.parent / 'data_meta', DEFAULT_ROOT / 'data_meta']
        return SampleSource(samples, [d for d in meta_dirs if d.exists()])
    return None


def _available_events(event_dir, splits_path=None):
    events = []
    if splits_path and Path(splits_path).exists():
        events = all_events(load_split(splits_path))
    for e in EVENTS:
        if e not in events:
            events.append(e)
    return [e for e in events if (Path(event_dir) / f'{e}.npz').exists()] or EVENTS


def _upload_tile(path):
    z = np.load(path)
    if 'X' not in z.files:
        raise ValueError('the npz has no X (post-fire 12-band tile)')
    x = z['X']
    if x.ndim == 4:
        x = x[0]
    x_pre = z['X_pre'] if 'X_pre' in z.files else None
    if x_pre is not None and x_pre.ndim == 4:
        x_pre = x_pre[0]
    ref = z['mask'] if 'mask' in z.files else None
    if ref is not None and ref.ndim == 3:
        ref = ref[0]
    zero = (x == 0).any(axis=0)
    if x_pre is not None:
        zero = zero | (x_pre == 0).any(axis=0)
    return {'ev': None, 'x': x, 'x_pre': x_pre, 'ref': ref, 'valid': ~zero,
            'meta': {'res_m': None, 'dnbr_offset': None, 'event': Path(path).stem}, 'tile': -1,
            'event': 'upload', 'n_tiles': 1, 'source': None}


def _metrics_line(ref, valid, mask):
    if ref is None:
        return 'no reference in the upload'
    c = confusion_counts((np.asarray(mask) == 1).astype(np.uint8), ref, valid)
    m = metrics_from_counts(c)
    return (f"IoU {m['iou']:.3f}  Dice {m['dice']:.3f}  precision {m['precision']:.3f}  "
            f"recall {m['recall']:.3f}  (valid px {c['n_valid_px']})")


def _method_status(results, method):
    return results.get(method) or results.get('pixel_rf' if method == 'rf' else method)


def _provenance(meta):
    """(chip text, theme color) for the header: what the tiles actually are."""
    if not meta or not meta.get('event'):
        return ('\u25cf  no data loaded', THEME['muted'])
    if meta.get('event') == 'upload':
        return ('\u25cf  uploaded tile', THEME['accent'])
    synthetic = is_synthetic(meta)
    if synthetic:
        return ('\u25cf  SYNTHETIC demo tiles', THEME['warn'])
    product = str(meta.get('product', ''))
    if 'Planetary' in product or 'Sentinel' in product:
        return ('\u25cf  REAL Sentinel-2 L2A', THEME['ok'])
    return ('\u25cf  event tiles', THEME['accent'])


# --------------------------------------------------------------------- figure builders
def _caption(state):
    """The caption bar line: event, region, date, tile, provenance."""
    meta = state.get('meta') or {}
    ev_name = state['event'] if state['tile'] >= 0 else str(meta.get('event', 'upload'))
    n = state.get('n_tiles') or 1
    tile_txt = f"tile {state['tile'] + 1}/{n}" if state['tile'] >= 0 else 'uploaded tile'
    region, date = meta.get('region', ''), meta.get('fire_date', '')
    place = ' \u00b7 '.join(x for x in (region, date) if x)
    synthetic = is_synthetic(meta)
    prov = 'SYNTHETIC demo tiles' if synthetic else 'REAL Sentinel-2 L2A'
    color = THEME['warn'] if synthetic else THEME['ok']
    return ev_name, tile_txt, place, prov, color


def build_panel_figure(state, results, figsize=(13.0, 8.2), threshold=0.55):
    """The shared 2x3 results panel: post-fire RGB, reference, then one axes per selected method."""
    fig = matplotlib.figure.Figure(figsize=figsize)
    x, ref, valid = state['x'], state['ref'], state['valid']
    rgb = np.clip(rgb_quicklook(x, gain=3.0), 0, 1)
    methods = [m for m in ('unet', 'dnbr', 'rf') if m in results]
    axes = fig.subplots(2, 3)
    fig.patch.set_facecolor(THEME['panel'])
    meta = state.get('meta') or {}

    # ---- row 0: the observation and the reference
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title('POST-FIRE RGB  \u00b7  B4-B3-B2', color=THEME['muted'], fontsize=9,
                         loc='left', pad=6)
    if ref is not None:
        axes[0, 1].imshow(mask_overlay(rgb, np.where(valid, ref, 255)))
        axes[0, 1].set_title('REFERENCE MASK  \u00b7  red burned, grey unknown',
                              color=THEME['muted'], fontsize=9, loc='left', pad=6)
    else:
        axes[0, 1].text(0.5, 0.5, 'no reference\nin this upload', ha='center', va='center',
                         color=THEME['muted'], fontsize=12)
        axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

    # ---- selected methods fill the remaining slots; the last slot is the tile summary
    slots = [axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]]
    for k, m in enumerate(methods):
        res = results[m]
        ax = slots[k]
        if 'proba' in res:
            ax.imshow(res['proba'], cmap='magma', vmin=0, vmax=1)
            sub = 'probability'
        else:
            ax.imshow(res['score'], cmap='RdBu_r', vmin=-0.4, vmax=0.9)
            sub = 'corrected dNBR'
        ax.imshow(np.ma.masked_where((res['mask'] != 1) | ~valid, res['mask']),
                  cmap='autumn', alpha=0.45)
        ax.set_title(f"{METHOD_LABEL.get(m, m).upper()}  \u00b7  {sub} \u2265 {res['threshold']:.2f}",
                     color=THEME.get(m, THEME['text']), fontsize=9, loc='left', pad=6)
    for ax in slots[len(methods) + 1:]:                  # trailing unused slots: quiet placeholder
        ax.set_facecolor(THEME['panel'])
        ax.text(0.5, 0.5, 'method off', ha='center', va='center', color=THEME['muted'], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    summary_ax = slots[min(len(methods), len(slots) - 1)]
    summary_ax.set_facecolor(THEME['panel'])
    _summary_panel(summary_ax, state, results, methods, ref, valid)
    for a in axes.ravel():
        a.axis('off')

    # ---- caption bar: event / region / date / tile / provenance, and the burned share
    ev_name, tile_txt, place, prov, prov_color = _caption(state)
    if ref is not None and valid is not None:
        bshare = float(((np.asarray(ref) == 1) & valid).sum()) / max(1, int(valid.sum()))
        btxt = f"reference burned {bshare * 100:.0f}%"
    else:
        btxt = 'no reference'
    head = f"{ev_name}  \u00b7  {tile_txt}  \u00b7  {btxt}"
    fig.text(0.5, 0.965, head, color=THEME['text'], fontsize=11, ha='center',
             fontweight='bold')
    if place:
        fig.text(0.5, 0.938, place, color='#b7c5d9', fontsize=9, ha='center')
    fig.text(0.5, 0.016, prov, color=prov_color, fontsize=8.5, ha='center')
    fig.subplots_adjust(top=0.90, bottom=0.055, left=0.02, right=0.98, hspace=0.18, wspace=0.06)
    return fig


def _summary_panel(ax, state, results, methods, ref, valid):
    """Compact per-method summary in the last panel slot: IoU / Dice / burned area."""
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('TILE SUMMARY', color=THEME['muted'], fontsize=9, loc='left', pad=6)
    res_m = _res_m(state.get('meta') or {})
    lines = []
    if ref is not None and valid is not None:
        for m in methods:
            c = confusion_counts((np.asarray(results[m]['mask']) == 1).astype(np.uint8), ref, valid)
            mm = metrics_from_counts(c)
            ha = (burned_area_ha(results[m]['mask'], res_m) if res_m else None)
            lines.append((m, mm['iou'], mm['dice'], ha))
        ref_share = float(((np.asarray(ref) == 1) & valid).sum()) / max(1, int(valid.sum()))
        header = f"reference burned {ref_share * 100:.0f}% of valid pixels"
    else:
        for m in methods:
            ha = (burned_area_ha(results[m]['mask'], res_m) if res_m else None)
            lines.append((m, None, None, ha))
        header = 'no reference in this upload'
    ax.text(0.5, 0.94, header, ha='center', va='top', color=THEME['muted'], fontsize=9)
    y = 0.70 if len(lines) <= 3 else 0.78
    for m, iou, dice, ha in lines:
        score_txt = (f"IoU {iou:.3f}  Dice {dice:.3f}" if iou is not None else 'no reference')
        ha_txt = f"{ha:,.1f} ha" if ha is not None else ''
        ax.text(0.04, y, METHOD_LABEL.get(m, m), ha='left', va='center',
                color=THEME.get(m, THEME['text']), fontsize=10, fontweight='bold')
        ax.text(0.28, y, score_txt, ha='left', va='center', color=THEME['text'], fontsize=9)
        ax.text(0.96, y, ha_txt, ha='right', va='center',
                color=THEME.get(m, THEME['text']), fontsize=9)
        y -= 0.24 if len(lines) <= 3 else 0.26
    if res_m:
        ax.text(0.04, 0.06, f'ha = hectares at the event pixel size ({res_m:g} m)', ha='left',
                va='bottom', color=THEME['muted'], fontsize=8)


def build_preview_figure(state, figsize=(11.8, 4.4)):
    """Loaded-tile preview shown before Predict: the post-fire RGB (and the reference when present)."""
    fig = matplotlib.figure.Figure(figsize=figsize)
    fig.patch.set_facecolor(THEME['panel'])
    x, ref, valid = state['x'], state['ref'], state['valid']
    rgb = np.clip(rgb_quicklook(x, gain=3.0), 0, 1)
    if ref is not None:
        axes = fig.subplots(1, 2)
        axes[0].imshow(rgb)
        axes[0].set_title('POST-FIRE RGB  \u00b7  B4-B3-B2', color=THEME['muted'], fontsize=9,
                          loc='left', pad=6)
        axes[1].imshow(mask_overlay(rgb, np.where(valid, ref, 255)))
        axes[1].set_title('REFERENCE MASK  \u00b7  red burned, grey unknown',
                          color=THEME['muted'], fontsize=9, loc='left', pad=6)
        for a in axes:
            a.axis('off')
    else:
        ax = fig.add_subplot(111)
        ax.imshow(rgb)
        ax.set_title('POST-FIRE RGB  \u00b7  B4-B3-B2', color=THEME['muted'], fontsize=9,
                     loc='left', pad=6)
        ax.axis('off')
    ev_name, tile_txt, place, prov, prov_color = _caption(state)
    fig.text(0.5, 0.95, f"{ev_name}  \u00b7  {tile_txt}", color=THEME['text'], fontsize=11,
             ha='center', fontweight='bold')
    if place:
        fig.text(0.5, 0.895, place, color='#b7c5d9', fontsize=9, ha='center')
    fig.text(0.5, 0.835, f"{prov}  -  press Predict (or Enter)", color=prov_color, fontsize=9,
             ha='center')
    fig.subplots_adjust(top=0.70, bottom=0.02, left=0.02, right=0.98, wspace=0.06)
    return fig


def build_gallery_figure(source, figsize=(13.0, 3.9)):
    """One quicklook per event: the live-demo overview of the ACTUAL fire events (key G / button)."""
    fig = matplotlib.figure.Figure(figsize=figsize)
    fig.patch.set_facecolor(THEME['panel'])
    events = source.events
    n = max(1, len(events))
    axes = fig.subplots(1, n)
    if n == 1:
        axes = [axes]
    for ax, ev in zip(axes, events):
        st = source.load(ev, 0)
        rgb = np.clip(rgb_quicklook(st['x'], gain=3.0), 0, 1)
        if st['ref'] is not None:
            ax.imshow(mask_overlay(rgb, np.where(st['valid'], st['ref'], 255)))
        else:
            ax.imshow(rgb)
        region, date = EVENTS_INFO.get(ev, ('', ''))
        tiles_txt = f"{source.n_tiles(ev)} tiles" + (' (bundled samples)' if source.kind == 'samples'
                                                     else ' on disk')
        ax.set_title(f"{SHORT.get(ev, ev)}\n{region} \u00b7 {date} \u00b7 {tiles_txt}",
                     color=THEME['text'], fontsize=9, pad=8)
        ax.axis('off')
    synthetic = is_synthetic(source.load(events[0], 0)['meta']) if events else False
    prov = 'SYNTHETIC demo tiles' if synthetic else 'REAL Sentinel-2 L2A'
    fig.text(0.5, 0.955, 'The four fire events of Task 5 \u00b7 post-fire RGB with the reference mask',
             color=THEME['text'], fontsize=11, ha='center', fontweight='bold')
    fig.text(0.5, 0.018, prov, color=THEME['warn'] if synthetic else THEME['ok'], fontsize=8.5,
             ha='center')
    fig.subplots_adjust(top=0.80, bottom=0.06, left=0.02, right=0.98, wspace=0.08)
    return fig


def render_figure(state, results, out_png, threshold=0.55):
    """Headless version of the GUI panel: 2 rows x 3 columns (RGB, GT, each method)."""
    fig = build_panel_figure(state, results, threshold=threshold)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, facecolor=THEME['panel'])
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out_png


# --------------------------------------------------------------------------- the GUI
class Task5App:
    """The Tkinter window. Heavy work happens in `predict_tile`, run on a background thread."""

    def __init__(self, root, source, event, checkpoint, rf_model, splits=None):
        self.root = root
        self.source = source
        self.events = source.events if source else list(EVENTS)
        self.ck = tk.StringVar(value=checkpoint or '')
        self.rf = tk.StringVar(value=rf_model or '')
        self.threshold = tk.DoubleVar(value=DEFAULT_PROB_THRESHOLD)
        self.dnbr_threshold = tk.DoubleVar(value=DNBR_BURNED)
        self.tile_index = tk.IntVar(value=0)
        self.event_var = tk.StringVar(value=event if event in self.events
                                       else (self.events[0] if self.events else event))
        self.methods = {m: tk.BooleanVar(value=True) for m in ('unet', 'dnbr', 'rf')}
        self.status = tk.StringVar(value='Loading the first tile\u2026')
        self.demo = BurnDemo(find_checkpoint(checkpoint), find_rf_model(rf_model))
        self.state = None
        self.results = None
        self._busy = False
        self._busy_step = 0
        self._results_q = queue.Queue()
        self._dnbr_skipped = False

        root.title('Task 5 \u00b7 Burned-Area Segmentation \u00b7 Sentinel-2 Northern Algeria')
        root.geometry('1440x920')
        root.minsize(1200, 820)
        root.configure(bg=THEME['bg'])
        self._set_window_icon(root)

        self.fonts = self._make_fonts()
        self._apply_style()
        self._build()
        self._bind_keys()
        self._refresh_models(initial=True)
        if self.source is not None:
            self._auto_load()            # the window opens on a REAL tile, never on a placeholder
        else:
            self._show_placeholder('nodata')
            self._set_status('no event tiles found - see the canvas for how to get the data', 'warn')

    # ------------------------------------------------------------------ chrome
    def _set_window_icon(self, root):
        """A tiny flame pixel-art icon, drawn with put() - no external image file needed."""
        try:
            img = tk.PhotoImage(width=24, height=24)
            flame = {
                'r': ['#f87171'], 'o': ['#fb923c'], 'y': ['#fde047'], 'b': ['#0ea5e9'],
            }
            rows = [
                '.....oo.........',
                '....oyyo........',
                '...oyyyo..o.....',
                '..oyyyyo.oo.....',
                '.oyrryyoooy.....',
                '.oyrrryyyyoo....',
                '..orrryyyyyo....',
                '..orrryyyyyyo...',
                '.oorrbbbyyyyoo..',
                '.oorbbbbbyyyoo..',
                '..obbbbbbyyoo...',
                '...obbbbbyyo....',
                '....obbbbyo.....',
                '.....ooooo......',
            ]
            yy = len(rows)
            for j, row in enumerate(rows):
                for i, ch in enumerate(row):
                    if ch in flame:
                        img.put(flame[ch][0], to=(4 + i, 4 + j))
            root.iconphoto(True, img)
            self._icon_img = img                     # keep a reference alive
        except Exception:
            pass                                     # icon is cosmetic; never break startup

    def _make_fonts(self):
        base = _pick_font(['Segoe UI Variable Display', 'Segoe UI Variable', 'Segoe UI', 'SF Pro Display',
                           'SF Pro Text', 'Helvetica Neue', 'Noto Sans', 'DejaVu Sans', 'Arial'],
                          'TkDefaultFont')
        mono = _pick_font(['Cascadia Mono', 'Consolas', 'Menlo', 'DejaVu Sans Mono', 'Courier New'],
                          'TkFixedFont')
        return {
            'brand':   (base, 15, 'bold'),
            'sub':     (base, 9),
            'body':    (base, 10),
            'small':   (base, 9),
            'smallb':  (base, 9, 'bold'),
            'pill':    (base, 10, 'bold'),
            'btn':     (base, 10),
            'btnbig':  (base, 12, 'bold'),
            'metric':  (mono, 10),
            'status':  (base, 10),
            'value':   (base, 11, 'bold'),
        }

    def _apply_style(self):
        root = self.root
        root.option_add('*TCombobox*Listbox.background', THEME['panel2'])
        root.option_add('*TCombobox*Listbox.foreground', THEME['text'])
        root.option_add('*TCombobox*Listbox.selectBackground', THEME['accent'])
        root.option_add('*TCombobox*Listbox.selectForeground', '#ffffff')
        root.option_add('*TCombobox*Listbox.font', self.fonts['body'])
        root.option_add('*TCombobox*Listbox.borderWidth', 0)
        style = ttk.Style(root)
        try:
            style.theme_use('clam')
        except Exception:
            pass
        style.configure('.', background=THEME['bg'], foreground=THEME['text'])
        style.configure('TFrame', background=THEME['bg'])
        style.configure('Card.TFrame', background=THEME['panel'])
        style.configure('TLabel', background=THEME['panel'], foreground=THEME['text'])
        style.configure('Bg.TLabel', background=THEME['bg'], foreground=THEME['text'])
        style.configure('Muted.TLabel', foreground=THEME['muted'])
        style.configure('TButton', background=THEME['panel2'], foreground=THEME['text'],
                        borderwidth=0, focusthickness=0, padding=(10, 6))
        style.map('TButton',
                  background=[('active', THEME['panel3']), ('pressed', THEME['border'])],
                  foreground=[('active', THEME['text']), ('pressed', THEME['text'])])
        style.configure('TCombobox', fieldbackground=THEME['panel2'], background=THEME['panel2'],
                        foreground=THEME['text'], arrowcolor=THEME['muted'], borderwidth=0,
                        selectbackground=THEME['panel3'], selectforeground=THEME['text'],
                        lightcolor=THEME['panel2'], darkcolor=THEME['panel2'],
                        bordercolor=THEME['panel2'], padding=6)
        style.map('TCombobox', fieldbackground=[('readonly', THEME['panel2'])],
                  foreground=[('readonly', THEME['text'])])
        style.configure('TSpinbox', fieldbackground=THEME['panel2'], background=THEME['panel2'],
                        foreground=THEME['text'], arrowcolor=THEME['muted'], borderwidth=0,
                        lightcolor=THEME['panel2'], darkcolor=THEME['panel2'],
                        bordercolor=THEME['panel2'], padding=3)
        style.configure('Horizontal.TScale', troughcolor=THEME['panel2'], background=THEME['accent'],
                        lightcolor=THEME['accent'], darkcolor=THEME['accent'],
                        bordercolor=THEME['panel2'], borderwidth=0)

    # ------------------------------------------------------------------ widgets
    def _gradient_bar(self, parent, height=4):
        """Slim brand bar: sky -> violet, drawn as stacked 1px canvas lines."""
        bar = tk.Canvas(parent, bg=THEME['bg'], height=height, highlightthickness=0, bd=0)
        n = 120
        c0, c1 = THEME['accent'], THEME['violet']
        for i in range(n):
            t = i / (n - 1)
            r = int(_lerp(int(c0[1:3], 16), int(c1[1:3], 16), t))
            g = int(_lerp(int(c0[3:5], 16), int(c1[3:5], 16), t))
            b = int(_lerp(int(c0[5:7], 16), int(c1[5:7], 16), t))
            color = f'#{r:02x}{g:02x}{b:02x}'
            bar.create_rectangle(i * 4, 0, i * 4 + 4, height, fill=color, outline='')
        return bar

    def _card(self, parent, title, hint=''):
        card = tk.Frame(parent, bg=THEME['panel'], highlightbackground=THEME['border'],
                        highlightthickness=1)
        head = tk.Frame(card, bg=THEME['panel'])
        head.pack(fill='x', padx=14, pady=(10, 2))
        tk.Canvas(head, width=3, height=12, bg=THEME['accent'], highlightthickness=0).pack(
            side='left', padx=(0, 8))
        tk.Label(head, text=title.upper(), bg=THEME['panel'], fg=THEME['muted'],
                 font=self.fonts['smallb'], anchor='w').pack(side='left')
        if hint:
            tk.Label(head, text=hint, bg=THEME['panel'], fg='#9fb0c9',
                     font=self.fonts['sub'], anchor='e').pack(side='right')
        body = tk.Frame(card, bg=THEME['panel'])
        body.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        return card, body

    def _row(self, parent, pady=3):
        r = tk.Frame(parent, bg=THEME['panel'])
        r.pack(fill='x', pady=pady)
        return r

    def _lbl(self, parent, text, muted=False, small=False, bg=THEME['panel']):
        return tk.Label(parent, text=text, bg=bg, fg=THEME['muted'] if muted else THEME['text'],
                        font=self.fonts['small'] if small else self.fonts['body'])

    def _button(self, parent, text, command, accent=False, small=False, state='normal', font=None):
        btn = tk.Button(parent, text=text, command=command, font=font or self.fonts['btn' if small else 'btnbig'],
                        bg=THEME['accent'] if accent else THEME['panel2'],
                        fg='#06121f' if accent else THEME['text'],
                        activebackground=THEME['accent2'] if accent else THEME['panel3'],
                        activeforeground='#06121f' if accent else THEME['text'],
                        relief='flat', bd=0, cursor='hand2', state=state,
                        padx=14 if not small else 10, pady=8 if not small else 5)
        btn.bind('<Enter>', lambda e, b=btn, a=accent: b.config(
            bg=THEME['accent2'] if a else THEME['panel3']))
        btn.bind('<Leave>', lambda e, b=btn, a=accent: b.config(
            bg=THEME['accent'] if a else THEME['panel2']))
        return btn

    def _chip(self, parent, text, color, bg=None):
        """A small status chip with a leading dot, used in the header."""
        lab = tk.Label(parent, text=f'\u25cf  {text}', bg=bg or THEME['panel2'], fg=color,
                       font=self.fonts['small'], padx=10, pady=4,
                       highlightthickness=1, highlightbackground=THEME['border'])
        return lab

    def _pill(self, parent, method):
        var = self.methods[method]
        # indicatoron=0: Tk paints the SELECTED background from selectcolor -> per-method color
        pill = tk.Checkbutton(parent, text=METHOD_LABEL[method], variable=var, indicatoron=0,
                              bg=THEME['panel2'], fg='#c9d6e8', selectcolor=THEME.get(method, THEME['accent']),
                              activebackground=THEME['panel3'], activeforeground='#ffffff',
                              font=self.fonts['pill'], relief='flat', bd=0, cursor='hand2',
                              padx=14, pady=7, highlightthickness=1,
                              highlightbackground=THEME['border'], anchor='center')
        pill.pack(side='left', expand=True, fill='x', padx=3)
        self._available[method] = True

        def _repaint(*_):
            on = bool(var.get())
            avail = self._available.get(method, True)
            if on:
                pill.config(fg='#06121f', bg=THEME.get(method, THEME['accent']))
            else:
                pill.config(fg='#c9d6e8' if avail else THEME['err'], bg=THEME['panel2'])
            pill.unbind('<Enter>'); pill.unbind('<Leave>')
            pill.bind('<Enter>', lambda e, p=pill, o=on: p.config(
                bg=THEME.get(method, THEME['accent2']) if o else THEME['panel3']))
            pill.bind('<Leave>', lambda e, p=pill, o=on: p.config(
                bg=THEME.get(method, THEME['accent']) if o else THEME['panel2']))
        var.trace_add('write', _repaint)

        def _guard():                       # clicking an unavailable method back on: explain
            if var.get() and not self._available.get(method, True):
                self._set_status(f'{METHOD_LABEL[method]} unavailable: model not found '
                                 f'(see Models below / Reload models)', 'warn')
        pill.config(command=lambda: (_guard(), _repaint()))
        _repaint()
        return pill

    def _slider_row(self, parent, label, var, lo, hi, res, default=None, fmt='{:.2f}'):
        r = self._row(parent, pady=4)
        self._lbl(r, label, muted=True, small=True).pack(side='left', anchor='n', pady=(4, 0))
        val = tk.StringVar(value=fmt.format(var.get()))
        badge = tk.Label(r, textvariable=val, bg=THEME['panel2'], fg=THEME['accent'],
                         font=self.fonts['value'], width=6, anchor='e', padx=6, pady=2,
                         highlightthickness=1, highlightbackground=THEME['border'])
        badge.pack(side='right')
        scale = ttk.Scale(r, from_=lo, to=hi, variable=var, orient='horizontal',
                          style='Horizontal.TScale')
        scale.pack(side='right', fill='x', expand=True, padx=(8, 6))
        scale.config(command=lambda v: val.set(fmt.format(float(v))))
        if default is not None:
            reset = self._button(r, 'reset', lambda: var.set(default), small=True,
                                 font=self.fonts['small'])
            reset.configure(padx=6, pady=2)
            reset.pack(side='right', padx=(6, 0))
        return r

    def _entry_row(self, parent, textvariable, browse_cmd):
        r = self._row(parent)
        ent = tk.Entry(r, textvariable=textvariable, bg=THEME['panel2'], fg=THEME['text'],
                       insertbackground=THEME['text'], relief='flat', bd=0,
                       font=self.fonts['small'], highlightthickness=1,
                       highlightbackground=THEME['border'], highlightcolor=THEME['accent'])
        ent.pack(side='left', fill='x', expand=True, ipady=5, ipadx=6)
        self._button(r, 'Browse', browse_cmd, small=True).pack(side='left', padx=(6, 0))
        return r

    # ------------------------------------------------------------------ layout
    def _build(self):
        # ---- slim brand bar across the very top
        self.brand_bar = self._gradient_bar(self.root, height=4)
        self.brand_bar.pack(side='top', fill='x')

        # ---- bottom stack first (reserved before the expanding canvas)
        statusbar = tk.Frame(self.root, bg=THEME['bg2'], highlightbackground=THEME['border'],
                             highlightthickness=1)
        statusbar.pack(side='bottom', fill='x')
        self.status_dot = tk.Label(statusbar, text='\u25cf', bg=THEME['bg2'], fg=THEME['muted'],
                                   font=(self.fonts['body'][0], 11))
        self.status_dot.pack(side='left', padx=(12, 6), pady=6)
        tk.Label(statusbar, textvariable=self.status, bg=THEME['bg2'], fg=THEME['text'],
                 font=self.fonts['status'], anchor='w').pack(side='left', fill='x', expand=True)
        self.prov_status = tk.Label(statusbar, text='', bg=THEME['bg2'], fg=THEME['muted'],
                                    font=self.fonts['small'], anchor='e')
        self.prov_status.pack(side='right', padx=12)

        self.text = tk.Text(self.root, height=6, wrap='word', bg=THEME['bg2'], fg=THEME['text'],
                            font=self.fonts['metric'], bd=0, highlightthickness=1,
                            highlightbackground=THEME['border'], padx=14, pady=8,
                            state='disabled', cursor='arrow')
        self.text.tag_config('unet', foreground=THEME['unet'])
        self.text.tag_config('dnbr', foreground=THEME['dnbr'])
        self.text.tag_config('rf', foreground=THEME['rf'])
        self.text.tag_config('note', foreground=THEME['muted'])
        self.text.tag_config('head', foreground=THEME['accent'])
        self.text.pack(side='bottom', fill='x')

        # ---- header bar across the top
        header = tk.Frame(self.root, bg=THEME['bg2'], highlightbackground=THEME['border'],
                          highlightthickness=1)
        header.pack(side='top', fill='x', padx=10, pady=(8, 6))
        hrow = tk.Frame(header, bg=THEME['bg2'])
        hrow.pack(fill='x', padx=16, pady=(12, 4))
        logo = tk.Canvas(hrow, width=38, height=38, bg=THEME['bg2'], highlightthickness=0)
        logo.pack(side='left')
        for i, (pad, col) in enumerate([(0, THEME['border2']), (2, THEME['accent']),
                                        (4, THEME['violet'])]):
            logo.create_rectangle(3 + pad, 3 + pad, 35 - pad, 35 - pad, fill=col,
                                  outline=THEME['bg2'])
        logo.create_text(19, 19, text='T5', fill='#06121f',
                         font=(self.fonts['smallb'][0], 11, 'bold'))
        tcol = tk.Frame(hrow, bg=THEME['bg2'])
        tcol.pack(side='left', padx=(12, 0))
        tk.Label(tcol, text='Task 5 \u00b7 Burned-Area Segmentation', bg=THEME['bg2'],
                 fg=THEME['text'], font=self.fonts['brand'], anchor='w').pack(anchor='w')
        tk.Label(tcol, text='dNBR \u00b7 pixel RF \u00b7 U-Net  -  Sentinel-2 fire tiles, Northern Algeria',
                 bg=THEME['bg2'], fg=THEME['muted'], font=self.fonts['sub'], anchor='w').pack(anchor='w')
        self.prov_chip = self._chip(hrow, 'no data loaded', THEME['muted'], bg=THEME['bg2'])
        self.prov_chip.pack(side='right')
        self.badges = {}
        brow = tk.Frame(header, bg=THEME['bg2'])
        brow.pack(fill='x', padx=16, pady=(4, 12))
        for m in ('unet', 'dnbr', 'rf'):
            lab = tk.Label(brow, text=f'{METHOD_LABEL[m]}', bg=THEME['bg2'],
                           fg=THEME['muted'], font=self.fonts['small'], padx=10, pady=4)
            lab.pack(side='left', padx=(0, 6))
            self.badges[m] = lab
        hint = tk.Label(brow, text='keys: \u2190/\u2192 tiles \u00b7 Enter predict \u00b7 R random \u00b7 G gallery \u00b7 Ctrl+S save',
                        bg=THEME['bg2'], fg='#6d7f9b', font=self.fonts['small'], anchor='e')
        hint.pack(side='right')

        # ---- left control panel
        panel = tk.Frame(self.root, bg=THEME['bg'], width=336)
        panel.pack(side='left', fill='y', padx=(10, 6), pady=6)
        panel.pack_propagate(False)
        self._available = {}

        # ---- actions, anchored to the bottom of the rail
        self.btn_predict = self._button(panel, 'Predict', self.predict, accent=True)
        self.btn_predict.pack(side='bottom', fill='x', pady=(0, 2), ipady=3)
        self.btn_save = self._button(panel, 'Save PNG', self.save_png, small=True)
        self.btn_save.pack(side='bottom', fill='x', pady=(2, 6))

        # DATA card
        card, body = self._card(panel, 'Data', self.source.label if self.source else 'no source')
        card.pack(fill='x', pady=(0, 8))
        r = self._row(body)
        self._lbl(r, 'Event', muted=True, small=True).pack(side='left', pady=(2, 0))
        self.event_box = ttk.Combobox(r, textvariable=self.event_var, values=self.events,
                                      width=24, state='readonly', font=self.fonts['body'])
        self.event_box.pack(side='right', fill='x', expand=True, padx=(8, 0))
        r = self._row(body)
        self._lbl(r, 'Tile', muted=True, small=True).pack(side='left', pady=(2, 0))
        mid = tk.Frame(r, bg=THEME['panel'])
        mid.pack(side='left', padx=8)
        self.btn_prev = self._button(mid, '\u2039', self.prev_tile, small=True, font=self.fonts['value'])
        self.btn_prev.configure(padx=8, pady=4)
        self.btn_prev.pack(side='left', padx=(0, 2))
        vcmd = (self.root.register(lambda s: s == '' or s.isdigit()), '%P')
        self.tile_entry = tk.Entry(mid, textvariable=self.tile_index, width=5, justify='center',
                                   bg=THEME['panel2'], fg=THEME['text'], relief='flat', bd=0,
                                   insertbackground=THEME['text'], font=self.fonts['value'],
                                   highlightthickness=1, highlightbackground=THEME['border'],
                                   highlightcolor=THEME['accent'], validate='key',
                                   validatecommand=vcmd)
        self.tile_entry.pack(side='left', ipady=4, ipadx=4)
        self.btn_next = self._button(mid, '\u203a', self.next_tile, small=True, font=self.fonts['value'])
        self.btn_next.configure(padx=8, pady=4)
        self.btn_next.pack(side='left', padx=2)
        self.btn_random = self._button(mid, '\u21c4', self.random_tile, small=True, font=self.fonts['value'])
        self.btn_random.configure(padx=8, pady=4)
        self.btn_random.pack(side='left', padx=(8, 0))
        self.tile_info = self._lbl(r, '', muted=True, small=True)
        self.tile_info.pack(side='right')
        r = self._row(body, pady=(8, 3))
        self.btn_load = self._button(r, 'Load tile', self.load_event_tile, small=True)
        self.btn_load.pack(side='left', expand=True, fill='x', padx=(0, 3))
        self.btn_upload = self._button(r, 'Upload .npz', self.upload, small=True)
        self.btn_upload.pack(side='left', expand=True, fill='x', padx=(3, 0))
        r = self._row(body)
        self.btn_gallery = self._button(r, 'Events gallery  (G)', self.show_gallery, small=True)
        self.btn_gallery.pack(fill='x')

        # METHODS card
        card, body = self._card(panel, 'Methods', 'toggle per model')
        card.pack(fill='x', pady=(0, 8))
        mrow = self._row(body)
        for m in ('unet', 'dnbr', 'rf'):
            self._pill(mrow, m)

        # THRESHOLDS card
        card, body = self._card(panel, 'Thresholds', 'defaults frozen \u00b7 live values')
        card.pack(fill='x', pady=(0, 8))
        self._slider_row(body, 'Prob threshold', self.threshold, 0.05, 0.95, 0.05,
                         default=DEFAULT_PROB_THRESHOLD)
        self._slider_row(body, 'dNBR threshold', self.dnbr_threshold, 0.05, 0.60, 0.01,
                         default=DNBR_BURNED)

        # MODELS card
        card, body = self._card(panel, 'Models', 'auto-discovered')
        card.pack(fill='x', pady=(0, 8))
        self._lbl(body, 'U-Net checkpoint', muted=True, small=True).pack(anchor='w')
        self._entry_row(body, self.ck, self.browse_checkpoint)
        self._lbl(body, 'Pixel RF model', muted=True, small=True).pack(anchor='w', pady=(6, 0))
        self._entry_row(body, self.rf, self.browse_rf)
        r = self._row(body)
        self.btn_reload = self._button(r, 'Reload models', self._refresh_models_user, small=True)
        self.btn_reload.pack(fill='x')

        # DEMO card (fills the rail between the cards and the action buttons)
        card, body = self._card(panel, 'Demo', 'one key per move')
        card.pack(fill='both', expand=True, pady=(0, 8))
        for keys, what in ((('\u2190', '\u2192'), 'previous / next tile'), (('Enter', ''), 'predict the loaded tile'),
                           (('R', ''), 'random tile (live demo)'), (('G', ''), 'event gallery'),
                           (('Ctrl+S', ''), 'save the panel PNG')):
            row = tk.Frame(body, bg=THEME['panel'])
            row.pack(fill='x', pady=1)
            k1 = self._lbl(row, keys[0], small=True)
            k1.config(fg=THEME['accent'], font=self.fonts['smallb'])
            k1.pack(side='left', padx=(0, 2))
            if keys[1]:
                k2 = self._lbl(row, keys[1], small=True)
                k2.config(fg=THEME['accent'], font=self.fonts['smallb'])
                k2.pack(side='left', padx=(0, 4))
            else:
                self._lbl(row, '     ', small=True).pack(side='left', padx=(0, 4))
            self._lbl(row, what, muted=True, small=True).pack(side='left', padx=(6, 0))

        # ---- figure canvas (fills the rest)
        self.fig = matplotlib.figure.Figure(figsize=(10.2, 6.9))
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.canvas_fig = FigureCanvasAgg(self.fig)
        self.canvas = tk.Canvas(self.root, bg=THEME['bg'], highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=(6, 10), pady=(0, 6))
        self.canvas.bind('<Configure>', self._on_canvas_resize)

    def _bind_keys(self):
        def typing():
            w = self.root.focus_get()
            return isinstance(w, (tk.Entry, tk.Text, ttk.Combobox, ttk.Spinbox))
        self.root.bind('<Left>', lambda e: None if typing() else self.prev_tile())
        self.root.bind('<Right>', lambda e: None if typing() else self.next_tile())
        self.root.bind('<Return>', lambda e: None if typing() else self.predict())
        self.root.bind('<Control-s>', lambda e: None if typing() else self.save_png())
        self.root.bind('<r>', lambda e: None if typing() else self.random_tile())
        self.root.bind('<g>', lambda e: None if typing() else self.show_gallery())

    # ------------------------------------------------------------------ status helpers
    def _set_status(self, msg, kind='info'):
        color = {'ok': THEME['ok'], 'warn': THEME['warn'], 'err': THEME['err'],
                 'info': THEME['muted'], 'busy': THEME['accent']}.get(kind, THEME['muted'])
        self.status_dot.config(fg=color)
        self.status.set(msg)

    def _set_provenance(self, meta):
        """Header + status-bar provenance chip: REAL Sentinel-2 vs synthetic demo tiles."""
        if not meta:
            self.prov_chip.config(text='\u25cf  no data loaded', fg=THEME['muted'])
            self.prov_status.config(text='')
            return
        txt, color = _provenance(meta)
        self.prov_chip.config(text=txt, fg=color)
        region = meta.get('region') or ''
        date = meta.get('fire_date') or ''
        self.prov_status.config(text=' '.join(x for x in (region, date) if x))

    def _animate_busy(self):
        if not self._busy:
            return
        self._busy_step = (self._busy_step + 1) % 4
        self.status.set('Predicting' + '.' * (self._busy_step + 1) +
                        '   (U-Net on CPU takes a few seconds)')
        self.root.after(350, self._animate_busy)

    def _set_busy(self, busy):
        self._busy = busy
        for b in (self.btn_predict, self.btn_load, self.btn_upload, self.btn_prev,
                  self.btn_next, self.btn_reload, self.btn_save, self.btn_random,
                  self.btn_gallery):
            b.config(state='disabled' if busy else 'normal')

    # ------------------------------------------------------------------ placeholder / refit
    def _on_canvas_resize(self, _event=None):
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        if (cw, ch) == getattr(self, '_last_canvas_size', None):
            return                              # same size (or pre-map): nothing to refit
        self._last_canvas_size = (cw, ch)
        if getattr(self, '_png_bytes', None) is not None:      # a figure image is up
            self._show_png(self._png_bytes)
        elif self.state is not None:
            self._show_placeholder('ready')
        else:
            self._show_placeholder('nodata')

    def _show_png(self, png_bytes):
        """Decode the rendered figure, scale it EXACTLY to fit the canvas (aspect kept), show it."""
        from PIL import Image                      # matplotlib already depends on Pillow
        im = Image.open(io.BytesIO(png_bytes))
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 200)
        s = min(cw / im.width, ch / im.height)
        if s < 1.0:                                  # only ever shrink: upscaling would blur
            im = im.resize((max(1, int(im.width * s + 0.5)), max(1, int(im.height * s + 0.5))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        self.photo = tk.PhotoImage(data=b64, master=self.root)
        self.canvas.delete('all')
        self._img_item = self.canvas.create_image(10, 10, anchor='nw', image=self.photo,
                                                   tags=('panel_img',))
        self._recenter_image()

    def _recenter_image(self):
        cw = max(self.canvas.winfo_width(), 200)
        ch = max(self.canvas.winfo_height(), 200)
        x = max(10, (cw - self.photo.width()) // 2)
        y = max(10, (ch - self.photo.height()) // 2)
        self.canvas.coords(self._img_item, x, y)

    def _show_placeholder(self, mode):
        c = self.canvas
        c.delete('all')
        self._img_item = None
        self._png_bytes = None
        if mode == 'ready':
            self._display(build_preview_figure(self.state))
            return
        w = max(c.winfo_width(), 300)
        h = max(c.winfo_height(), 200)
        c.create_rectangle(8, 8, w - 8, h - 8, fill=THEME['panel'], outline=THEME['border'])
        cx = w / 2
        c.create_text(cx, h / 2 - 60, text='No event tiles found on this machine', fill=THEME['text'],
                      font=(self.fonts['brand'][0], 16, 'bold'))
        steps = [
            'the demo tiles are bundled: task5_part1/app_samples/ (fresh clones) - press Load tile',
            'or point the app at the full events:  python -m src.task5_app --event_dir <folder>',
            'or rebuild the demo project:  python scripts/make_synthetic_event.py --all',
        ]
        for i, s in enumerate(steps):
            y = h / 2 + 10 + i * 34
            c.create_rectangle(cx - 11, y - 11, cx + 11, y + 11, fill=THEME['panel2'],
                               outline=THEME['border'])
            c.create_text(cx, y, text=str(i + 1), fill=THEME['accent'],
                          font=(self.fonts['smallb'][0], 9, 'bold'))
            c.create_text(cx + 22, y, text=s, anchor='w', fill=THEME['muted'],
                          font=(self.fonts['body'][0], 11))

    # ------------------------------------------------------------------ model management
    def browse_checkpoint(self):
        p = filedialog.askopenfilename(title='Task 5 U-Net checkpoint', filetypes=[('PyTorch', '*.pt')])
        if p:
            self.ck.set(p)
            self._refresh_models()

    def browse_rf(self):
        p = filedialog.askopenfilename(title='Pixel RF model', filetypes=[('joblib', '*.joblib')])
        if p:
            self.rf.set(p)
            self._refresh_models()

    def _refresh_models_user(self):
        self._refresh_models()
        self._set_status('models reloaded', 'ok')

    def _refresh_models(self, initial=False):
        try:
            ck_path = find_checkpoint(self.ck.get() or None)
            rf_path = find_rf_model(self.rf.get() or None)
            self.demo = BurnDemo(ck_path, rf_path)
            if not self.ck.get() and self.demo.segmenter is not None:
                self.ck.set(str(ck_path))
            if not self.rf.get() and self.demo.rf is not None:
                self.rf.set(str(rf_path))
            for m in ('unet', 'dnbr', 'rf'):
                available = (m == 'dnbr' or (m == 'unet' and self.demo.segmenter is not None)
                             or (m == 'rf' and self.demo.rf is not None))
                self._available[m] = available
                self.methods[m].set(available)
                self.badges[m].config(text=f'{METHOD_LABEL[m]} {"ready" if available else "missing"}',
                                      fg=THEME['ok'] if available else THEME['err'])
            if not initial:
                self._set_status('models reloaded', 'ok')
        except Exception as exc:
            for lab in self.badges.values():
                lab.config(fg=THEME['err'])
            self._set_status(f'model error: {exc}', 'err')

    # ------------------------------------------------------------------ data loading
    def _update_tile_info(self):
        st = self.state
        if st is None:
            self.tile_info.config(text='')
            return
        n = st.get('n_tiles') or 1
        idx = st['tile'] if st['tile'] >= 0 else 0
        self.tile_info.config(text=f'{idx + 1}/{n} \u00b7 valid {st["valid"].mean() * 100:.0f}%')

    def _load(self):
        ev = self.event_var.get()
        self.state = self.source.load(ev, self.tile_index.get())
        self.results = None
        st = self.state
        self._update_tile_info()
        self._set_provenance(st['meta'])
        self._set_status(f"loaded {ev} \u00b7 tile {st['tile']} "
                        f"({st['x'].shape[1]}x{st['x'].shape[2]}, "
                        f"valid {st['valid'].mean() * 100:.0f}%)", 'ok')
        self._show_placeholder('ready')
        self._clear_text()

    def _auto_load(self):
        """On startup: load tile 0 of the current event so the window opens on a real tile."""
        try:
            self._load()
            self._set_status('ready - press Predict (Enter) \u00b7 G shows the event gallery', 'info')
        except Exception as exc:
            self._set_status(f'auto-load failed: {exc}', 'err')

    def load_event_tile(self):
        if self._busy:
            self._set_status('busy - wait for the current prediction', 'warn')
            return
        if self.source is None:
            self._set_status('no event tiles on this machine - see the canvas for how to get them',
                             'warn')
            return
        try:
            self._load()
        except Exception as exc:
            self.state = None
            self._show_placeholder('nodata')
            self._set_provenance({})
            self.tile_info.config(text='')
            self._set_status(f'load error: {exc}', 'err')

    def prev_tile(self):
        if self.source is None:
            return
        if self.state is not None and self.state['tile'] >= 0:
            self.tile_index.set(max(0, self.state['tile'] - 1))
        self.load_event_tile()

    def next_tile(self):
        if self.source is None:
            return
        if self.state is not None and self.state['tile'] >= 0:
            self.tile_index.set(self.state['tile'] + 1)
        self.load_event_tile()

    def random_tile(self):
        """Jump to a random tile of the current event - nice for a live demo."""
        if self._busy:
            self._set_status('busy - wait for the current prediction', 'warn')
            return
        if self.source is None:
            return
        try:
            ev = self.event_var.get()
            n = self.source.n_tiles(ev)
            import random as _r
            self.tile_index.set(_r.randrange(n))
            self._load()
        except Exception as exc:
            self._set_status(f'random tile error: {exc}', 'err')

    def show_gallery(self):
        """The one-quicklook-per-event overview of the actual fire events (live demo opener)."""
        if self._busy:
            return
        if self.source is None:
            self._set_status('no events to show', 'warn')
            return
        try:
            fig = build_gallery_figure(self.source)
            self.results = None
            self._display(fig)
            self._set_status('event gallery - pick an event, Load tile, then Predict', 'info')
        except Exception as exc:
            self._set_status(f'gallery error: {exc}', 'err')

    def upload(self):
        if self._busy:
            self._set_status('busy - wait for the current prediction', 'warn')
            return
        p = filedialog.askopenfilename(title='12-band tile .npz', filetypes=[('numpy', '*.npz')])
        if not p:
            return
        try:
            self.state = _upload_tile(p)
            self.results = None
            self._update_tile_info()
            self._set_provenance(self.state['meta'])
            self._set_status(f"uploaded {Path(p).name}: {self.state['x'].shape}", 'ok')
            self._show_placeholder('ready')
            self._clear_text()
        except Exception as exc:
            self.state = None
            self._show_placeholder('nodata')
            self._set_provenance({})
            self.tile_info.config(text='')
            self._set_status(f'upload error: {exc}', 'err')

    # ------------------------------------------------------------------ rendering
    def _render(self):
        """Draw the current matplotlib Figure into an in-memory PNG and show it on the Tk canvas.

        TkAgg is deliberately not used: on some systems the Tk/Tcl build of matplotlib cannot be
        loaded (ImportError: Failed to load Tcl_SetVar), while rendering to PNG and displaying it
        with the standard library works everywhere.
        """
        self._display(self.fig)

    def _display(self, fig):
        """Render a matplotlib figure to PNG and put it on the Tk canvas, fitted to the view."""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=110, facecolor=THEME['panel'])
        self._png_bytes = buf.getvalue()
        self._show_png(self._png_bytes)

    def draw_placeholder(self):
        """Compatibility helper: keep the canvas in the pre-predict state."""
        mode = 'ready' if self.state is not None else 'nodata'
        self._show_placeholder(mode)
        self._clear_text()

    def _clear_text(self):
        self.text.config(state='normal')
        self.text.delete('1.0', 'end')
        self.text.insert('end', 'no predictions yet - per-method metrics appear here after Predict\n',
                         'note')
        self.text.config(state='disabled')

    def predict(self):
        if self._busy:
            return
        if self.state is None:
            self._set_status('load a tile first', 'warn')
            return
        methods = tuple(m for m in ('unet', 'dnbr', 'rf') if self.methods[m].get())
        if not methods:
            self._set_status('select at least one method', 'warn')
            return
        st = self.state
        # dNBR is computed from (pre-fire, post-fire): without X_pre it cannot run - skip it with a
        # clear note instead of failing the whole prediction.
        self._dnbr_skipped = False
        if st['x_pre'] is None and 'dnbr' in methods:
            methods = tuple(m for m in methods if m != 'dnbr')
            self._dnbr_skipped = True
            if not methods:
                self._set_status('this tile has no pre-fire image (X_pre) - dNBR needs it; '
                                 'select U-Net or pixel RF', 'warn')
                return
            self._set_status('dNBR skipped: this tile has no pre-fire image (X_pre)', 'warn')
        x, x_pre, valid = st['x'], st['x_pre'], st['valid']
        offset = st['meta'].get('dnbr_offset')
        threshold = float(self.threshold.get())
        dnbr_threshold = float(self.dnbr_threshold.get())
        demo = self.demo
        self._set_busy(True)
        self._set_status('Predicting.', 'busy')
        self._animate_busy()

        def worker():
            try:
                results = demo.predict_tile(x, methods, x_pre=x_pre, threshold=threshold,
                                            offset=offset, dnbr_threshold=dnbr_threshold,
                                            valid=valid)
            except Exception as exc:                          # noqa: BLE001 - surfaced in the status bar
                results = exc
            self._results_q.put(results)

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, self._poll_results)

    def _poll_results(self):
        """Main-thread poller: the only safe bridge from the worker thread to the widgets."""
        if not self._busy:
            return
        try:
            outcome = self._results_q.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_results)
            return
        self._predict_done(outcome if not isinstance(outcome, Exception) else None,
                           outcome if isinstance(outcome, Exception) else None)

    def _predict_done(self, results, exc):
        self._set_busy(False)
        if exc is not None:
            self._set_status(f'prediction error: {exc}', 'err')
            return
        self.results = results
        extra = '  (dNBR skipped: no X_pre)' if self._dnbr_skipped else ''
        self._set_status('predicted: ' + ', '.join(results) + extra, 'ok')
        self.draw_results(results)

    def draw_results(self, results):
        self.fig.clear()
        st = self.state
        self.fig = build_panel_figure(st, results, figsize=(10.2, 6.9),
                                       threshold=float(self.threshold.get()))
        self._render()
        self._write_metrics(results, st)

    def _write_metrics(self, results, st):
        self.text.config(state='normal')
        self.text.delete('1.0', 'end')
        if st['ref'] is None:
            self.text.insert('end', 'no reference in the upload - predictions shown, no scores\n', 'note')
        if getattr(self, '_dnbr_skipped', False):
            self.text.insert('end', 'note: dNBR skipped - this tile has no pre-fire image (X_pre)\n', 'note')
        wrote = False
        for m in ('unet', 'dnbr', 'rf'):
            if m not in results:
                continue
            res = results[m]
            if st['ref'] is not None:
                self.text.insert('end', f"{METHOD_LABEL[m]:>9}: ", m)
                self.text.insert('end', _metrics_line(st['ref'], st['valid'], res['mask']) + '\n')
                wrote = True
                ref_pos = int(((np.asarray(st['ref']) == 1) & st['valid']).sum())
                if ref_pos > 0 and int((np.asarray(res['mask']) == 1).sum()) == 0:
                    self.text.insert('end', f"{'':>9}  note: predicted no burned pixels at threshold "
                                            f"{res['threshold']:.2f} - try lowering it\n", 'note')
            if _res_m(st['meta']):
                res_m = _res_m(st['meta'])
                self.text.insert('end', f"{'':>9}  burned area ", 'note')
                self.text.insert('end',
                                 f"{burned_area_ha(res['mask'], res_m):,.1f} ha "
                                 f"(pixels x {res_m} m x {res_m} m)\n", m)
                wrote = True
            for w in res.get('metadata', {}).get('warnings', []):
                self.text.insert('end', f"{'':>9}  note: {w}\n", 'note')
                wrote = True
        if not wrote:
            self.text.insert('end', 'no metrics (no reference)', 'note')
        self.text.config(state='disabled')

    def save_png(self):
        if self.results is None or self.state is None:
            self._set_status('run Predict first - nothing to save yet', 'warn')
            return
        st = self.state
        default = f"{st['event']}_tile{st['tile']}_panel.png"
        p = filedialog.asksaveasfilename(defaultextension='.png', initialfile=default,
                                         filetypes=[('PNG image', '*.png')])
        if not p:
            return
        try:
            self.fig.savefig(p, dpi=140, facecolor=THEME['panel'])
            self._set_status(f'figure saved: {p}', 'ok')
        except Exception as exc:
            self._set_status(f'save error: {exc}', 'err')


def _lerp(a, b, t):
    return a + (b - a) * t


def _run_headless(args):
    """Headless prediction of one tile + the rendered panel PNG; works on a fresh clone too."""
    source = resolve_data_source(args.event_dir)
    if source is None:
        raise SystemExit('no event tiles found: pass --event_dir, or run on a repository clone '
                         '(task5_part1/app_samples), or build the demo project with '
                         'python scripts/make_synthetic_event.py --all')
    event = args.event if args.event in source.events else source.events[0]
    state = source.load(event, args.tile)
    methods = []
    if find_checkpoint(args.checkpoint):
        methods.append('unet')
    methods += ['dnbr']
    if find_rf_model(args.rf_model):
        methods.append('rf')
    results = predict_tile(state['x'], tuple(methods), x_pre=state['x_pre'],
                          threshold=args.threshold, offset=state['meta'].get('dnbr_offset'),
                          dnbr_threshold=args.dnbr_threshold, valid=state['valid'],
                          checkpoint=find_checkpoint(args.checkpoint), rf_model=find_rf_model(args.rf_model))
    report = {'event': event, 'tile': state['tile'], 'methods': list(results),
              'source': source.kind, 'synthetic': is_synthetic(state['meta'])}
    for m, res in results.items():
        report[m] = {'threshold': res['threshold'],
                     'metrics': _metrics_line(state['ref'], state['valid'], res['mask']) if state['ref'] is not None else None,
                     'burned_area_ha': (round(burned_area_ha(res['mask'], _res_m(state['meta'])), 2)
                                        if _res_m(state['meta']) else None)}
    out = args.figure or str(DEFAULT_ROOT / 'figures' / 'task5_app_selftest.png')
    render_figure(state, results, out, args.threshold)
    report['figure'] = out
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event_dir', default=None,
                    help='folder with the <event>.npz fire tiles (default: the local project data, '
                         'else the bundled app_samples tiles - so a fresh clone works out of the box)')
    ap.add_argument('--event', default=None, help='e.g. event_D_jijel_2026 (default: first available)')
    ap.add_argument('--tile', type=int, default=0)
    ap.add_argument('--checkpoint', default=None, help='Task 5 checkpoint (default: auto-discovered)')
    ap.add_argument('--rf_model', default=None, help='pixel RF model (default: auto-discovered)')
    ap.add_argument('--threshold', type=float, default=DEFAULT_PROB_THRESHOLD)
    ap.add_argument('--dnbr_threshold', type=float, default=DNBR_BURNED)
    ap.add_argument('--splits', default=str(DEFAULT_ROOT / 'splits' / 'events_split.json'))
    ap.add_argument('--selftest', action='store_true', help='headless prediction + JSON (no display)')
    ap.add_argument('--figure', default=None, help='render the GUI panel to this PNG (headless)')
    ap.add_argument('--gui-test', action='store_true', help='construct the window and exit (xvfb-run)')
    a = ap.parse_args(argv)

    source = resolve_data_source(a.event_dir, a.splits)
    if not a.event:
        a.event = source.events[0] if source else 'event_D_jijel_2026'
    checkpoint, rf_model = find_checkpoint(a.checkpoint), find_rf_model(a.rf_model)
    if checkpoint and not a.checkpoint:
        a.checkpoint = checkpoint                 # show the discovered path in the GUI
    if rf_model and not a.rf_model:
        a.rf_model = rf_model

    if a.selftest or a.figure:
        _run_headless(a)
        return
    if a.gui_test:
        root = tk.Tk()
        app = Task5App(root, source, a.event, checkpoint, rf_model, a.splits)
        root.update()
        root.after(300, root.destroy)
        root.mainloop()
        print('GUI constructed and destroyed cleanly')
        return
    root = tk.Tk()
    app = Task5App(root, source, a.event, checkpoint, rf_model, a.splits)
    root.mainloop()


if __name__ == '__main__':
    main()
