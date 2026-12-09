"""Click-to-label tool for the Algerian test set, inside Colab.

Each annotator runs it with their own name. Labels are saved to Drive after EVERY click, so you
can stop at any time and continue later. The WorldCover hint is hidden by default, so that it does
not bias the annotator (we measure afterwards how often WorldCover agrees with people).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .bands import BANDS_13, SHARED_CLASSES

B = {b: i for i, b in enumerate(BANDS_13)}
CHOICES = SHARED_CLASSES + ['?']
HELP = {'Forest': 'trees, dense canopy', 'Crops': 'fields, orchards, olive groves in rows',
        'Grass': 'grassland, pasture, meadows', 'BuiltUp': 'towns, villages, roads, industry',
        'Water': 'sea, lakes, reservoirs, rivers', 'Other': 'maquis shrubland, bare soil, rock',
        '?': 'too mixed or unclear: dropped'}


def _rgb(x, bands=('B04', 'B03', 'B02'), gain=3.5):
    return np.clip(x[[B[b] for b in bands]].transpose(1, 2, 0) / 10000 * gain, 0, 1)


def label_tool(candidates_csv, shard_dir, out_csv, annotator, show_hint=False):
    import ipywidgets as W
    import matplotlib.pyplot as plt
    from IPython.display import display, clear_output

    cand = pd.read_csv(candidates_csv)
    out_csv = Path(out_csv)
    if out_csv.exists():
        lab = pd.read_csv(out_csv)
    else:
        lab = cand[['shard', 'i', 'box_id', 'region', 'season', 'hint', 'purity']].copy()
        lab['label'] = ''
        lab['annotator'] = annotator
    lab['label'] = lab['label'].fillna('').astype(str)
    cache = {}                                            # each shard is unpacked once, when first needed

    def patch(shard, i):
        if shard not in cache:
            cache[shard] = np.load(Path(shard_dir) / f'{shard}.npz')['X']
        return cache[shard][i]
    state = {'k': next((k for k in range(len(lab)) if lab.at[k, 'label'] == ''), len(lab)), 'hist': []}
    out, info = W.Output(), W.HTML()

    def show():
        k = state['k']
        done = int((lab['label'] != '').sum())
        with out:
            clear_output(wait=True)
            if k >= len(lab):
                print(f'All {len(lab)} patches labelled. Saved to {out_csv}')
                return
            r = lab.iloc[k]
            x = patch(r['shard'], int(r['i']))
            fig, ax = plt.subplots(1, 2, figsize=(8, 4))
            ax[0].imshow(_rgb(x), interpolation='nearest'); ax[0].set_title('true colour (640 m wide)')
            ax[1].imshow(_rgb(x, ('B12', 'B08', 'B04'), 2.5), interpolation='nearest')
            ax[1].set_title('B12-B8-B4: vegetation green, bare soil pink')
            for a in ax:
                a.axis('off')
            plt.tight_layout(); plt.show()
        hint = f" | WorldCover says: <b>{lab.at[k, 'hint']}</b>" if show_hint else ''
        info.value = f'Patch {k + 1} of {len(lab)} ({done} labelled) | region {lab.at[k, "region"]}{hint}'

    def pick(cls):
        def f(_):
            k = state['k']
            if k >= len(lab):
                return
            lab.at[k, 'label'] = cls
            lab.to_csv(out_csv, index=False)              # saved after every click
            state['hist'].append(k)
            state['k'] = next((j for j in range(k + 1, len(lab)) if lab.at[j, 'label'] == ''), len(lab))
            show()
        return f

    def back(_):
        if state['hist']:
            state['k'] = state['hist'].pop()
            lab.at[state['k'], 'label'] = ''
            lab.to_csv(out_csv, index=False)
            show()

    buttons = []
    for c in CHOICES:
        btn = W.Button(description=c, tooltip=HELP[c], layout=W.Layout(width='100px'))
        btn.on_click(pick(c)); buttons.append(btn)
    undo = W.Button(description='Undo', button_style='warning', layout=W.Layout(width='80px'))
    undo.on_click(back)
    legend = W.HTML('<br>'.join(f'<b>{c}</b>: {HELP[c]}' for c in CHOICES))
    display(W.VBox([info, out, W.HBox(buttons + [undo]), legend]))
    show()


def gather_patches(table, shard_dir):
    """Stack the patches listed in a table with columns shard and i, unpacking each shard once."""
    out = [None] * len(table)
    for shard, grp in table.reset_index(drop=True).groupby('shard'):
        X = np.load(Path(shard_dir) / f'{shard}.npz')['X']
        for pos, i in zip(grp.index, grp['i']):
            out[pos] = X[int(i)]
    return np.stack(out)


def merge_annotations(csv_1, csv_2):
    """Join two annotators' files; returns the merged table, Cohen's kappa and the agreed test set."""
    from sklearn.metrics import cohen_kappa_score
    a, b = pd.read_csv(csv_1), pd.read_csv(csv_2)
    m = a.merge(b[['shard', 'i', 'label']], on=['shard', 'i'], suffixes=('_1', '_2'))
    both = m[(m.label_1.notna()) & (m.label_2.notna()) & (m.label_1 != '') & (m.label_2 != '')]
    kappa = cohen_kappa_score(both.label_1, both.label_2)
    agreed = both[(both.label_1 == both.label_2) & (both.label_1 != '?')].copy()
    agreed['label'] = agreed.label_1.map({c: i for i, c in enumerate(SHARED_CLASSES)})
    return both, kappa, agreed
