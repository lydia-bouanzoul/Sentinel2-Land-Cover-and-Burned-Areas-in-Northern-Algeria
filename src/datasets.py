"""PyTorch datasets for the whole team. Everyone loads data through these classes, so splits,
label budgets and normalisation are identical in every experiment.

Files (made by Part1 and Part1b, kept on Google Drive, NOT in git):
    eurosat_processed/eurosat_ms.npz        X (27000, 13, 64, 64) uint16 DN, y (27000,)
    algeria_processed/<event>.npz           X (n, 12, 64, 64) uint16 post-fire, mask (n, 64, 64) uint8
                                            (+ X_pre if built with the updated build_event)
    algeria_unlabeled/shard_*.npz           X (n, 13, 64, 64) uint16 L1C, for self-supervised learning
Files in git:
    splits/eurosat_splits.csv               one row per EuroSAT file, same order as X
    splits/norm_stats.json                  per-band mean / std on the EuroSAT TRAIN split only
    splits/events_split.json                fire events per split

Usage:
    ds = EuroSATDataset(NPZ, 'splits/eurosat_splits.csv', 'splits/norm_stats.json',
                        split='train', budget=0.01, seed=0)
    x, y = ds[0]          # x: float32 tensor (13, 64, 64), y: int
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .bands import BANDS_13, DROP_B10, eurosat_to_shared_index

_CACHE = {}


def _load_npz(path, keys):
    """Load arrays once per Colab session (EuroSAT is 1.4 GB in memory)."""
    path = str(path)
    if path not in _CACHE:
        z = np.load(path)
        _CACHE[path] = {k: z[k] for k in keys if k in z.files}
    return _CACHE[path]


def load_norm_stats(path, drop_b10=False):
    s = json.loads(Path(path).read_text())
    assert s['bands_in_file_order'] == BANDS_13, 'norm_stats band order differs from BANDS_13'
    mean, std = np.array(s['mean'], np.float32), np.array(s['std'], np.float32)
    if drop_b10:
        mean, std = mean[DROP_B10], std[DROP_B10]
    return mean, std


def budget_indices(splits_csv, split='train', budget=1.0, seed=0):
    """Row indices of the frozen split, restricted to a label budget (0.01, 0.1 or 1.0)."""
    df = pd.read_csv(splits_csv)
    rows = df.index[df['split'] == split].to_numpy()
    if split != 'train' or budget >= 1.0:
        return rows
    col = f'frac{budget}_seed{seed}'
    if col not in df.columns:
        raise KeyError(f'{col} not in {splits_csv}; available: {[c for c in df.columns if c.startswith("frac")]}')
    return df.index[(df['split'] == 'train') & (df[col] == 1)].to_numpy()


def _augment(x, m=None):
    """Random flips and 90-degree rotations, applied identically to the image and its mask.
    No colour jitter: hue makes no sense on 13 bands."""
    k = np.random.randint(4)
    x = np.rot90(x, k, axes=(-2, -1))
    if m is not None:
        m = np.rot90(m, k, axes=(-2, -1))
    if np.random.rand() < 0.5:
        x = x[..., ::-1]
        if m is not None:
            m = m[..., ::-1]
    return np.ascontiguousarray(x), (None if m is None else np.ascontiguousarray(m))


class EuroSATDataset(Dataset):
    """EuroSAT MS with the frozen split and label budgets.

    split      'train' | 'val' | 'test'
    budget     1.0, 0.1 or 0.01 (train only; ignored for val and test)
    seed       0, 1 or 2: which frozen 1% / 10% subset
    drop_b10   True to get the 12 bands of Level-2A data (for models shared with fire tiles)
    shared     True to return shared-class labels (0..4) for the transfer test
    """

    def __init__(self, npz_path, splits_csv, norm_json, split='train', budget=1.0, seed=0,
                 drop_b10=False, shared=False, augment=False):
        data = _load_npz(npz_path, ['X', 'y'])
        self.X, self.y = data['X'], data['y']
        df = pd.read_csv(splits_csv)
        assert len(df) == len(self.X), 'splits CSV and npz have different lengths'
        assert (df['label'].to_numpy() == self.y).all(), 'splits CSV rows are not in the npz order'
        self.idx = budget_indices(splits_csv, split, budget, seed)
        self.mean, self.std = load_norm_stats(norm_json, drop_b10)
        self.bands = DROP_B10 if drop_b10 else list(range(13))
        self.labels = eurosat_to_shared_index(self.y) if shared else self.y
        self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = self.X[j, self.bands].astype(np.float32)
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        if self.augment:
            x, _ = _augment(x)
        return torch.from_numpy(x), int(self.labels[j])


class BurnedAreaDataset(Dataset):
    """Fire-event tiles with dNBR masks, split by event (never by tile).

    split        'train' | 'val' | 'test', read from events_split.json
    events       or give an explicit list of event names (for leave-one-event-out)
    use_pre      False (default): post-fire bands only. True: pre + post stacked (24 bands).
                 Post-only is the main setting: with both dates a model can relearn dNBR,
                 which is exactly how the masks were made (circularity).
    norm         (mean, std) arrays; default = computed on the TRAIN events only
    mask_key     'mask' (automatic dNBR mask, for training) or 'mask_manual' (hand-corrected,
                 for scoring val / test events; falls back to 'mask' when absent)
    Mask values: 0 unburned, 1 burned, 255 ignore (use ignore_index=255 in the loss).
    """

    def __init__(self, event_dir, events_split_json=None, split='train', events=None,
                 use_pre=False, norm=None, augment=False, mask_key='mask'):
        event_dir = Path(event_dir)
        if events is None:
            events = json.loads(Path(events_split_json).read_text())[split]
        Xs, Ms, E = [], [], []
        for e in events:
            z = np.load(event_dir / f'{e}.npz')
            x = z['X']
            if use_pre:
                if 'X_pre' not in z.files:
                    raise KeyError(f'{e}.npz has no X_pre: rebuild it with the updated build_event')
                x = np.concatenate([z['X_pre'], x], axis=1)
            Xs.append(x); Ms.append(z[mask_key] if mask_key in z.files else z['mask']); E += [e] * len(x)
        self.X, self.M, self.events = np.concatenate(Xs), np.concatenate(Ms), np.array(E)
        if norm is None:
            norm = event_norm_stats(event_dir, json.loads(Path(events_split_json).read_text())['train'], use_pre) \
                if events_split_json else event_norm_stats(event_dir, events, use_pre)
        self.mean, self.std = norm
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32)
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        m = self.M[i]
        if self.augment:
            x, m = _augment(x, m)
        return torch.from_numpy(x), torch.from_numpy(m.astype(np.int64))

    def burned_fraction(self):
        return float((self.M == 1).sum() / max(1, (self.M != 255).sum()))


def event_norm_stats(event_dir, train_events, use_pre=False):
    """Per-band mean / std over the training events only (no information from val / test)."""
    s1 = s2 = None
    n = 0
    for e in train_events:
        z = np.load(Path(event_dir) / f'{e}.npz')
        x = z['X']
        if use_pre:
            x = np.concatenate([z['X_pre'], x], axis=1)
        x = x.astype(np.float64)
        a, b = x.sum(axis=(0, 2, 3)), (x ** 2).sum(axis=(0, 2, 3))
        s1 = a if s1 is None else s1 + a
        s2 = b if s2 is None else s2 + b
        n += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


class UnlabeledTilesDataset(Dataset):
    """Unlabelled Algerian L1C patches for self-supervised learning (SimCLR / MoCo).

    regions        e.g. ['west', 'centre'] to keep one region out for the transfer test.
    exclude_boxes  box ids of the Algerian land-cover TEST set (splits/algeria_test_boxes.json):
                   those boxes are never seen during pretraining.
    Returns the normalised patch only; the SSL code applies its own two random views.
    """

    def __init__(self, shard_dir, norm_json, regions=None, exclude_boxes=()):
        Xs = []
        for f in sorted(Path(shard_dir).glob('shard_*.npz')):
            z = np.load(f)
            keep = np.ones(len(z['X']), bool) if regions is None else np.isin(z['region'], regions)
            keep &= ~np.isin(z['box_id'], list(exclude_boxes))
            Xs.append(z['X'][keep])
        self.X = np.concatenate(Xs) if Xs else np.empty((0, 13, 64, 64), np.uint16)
        self.mean, self.std = load_norm_stats(norm_json)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].astype(np.float32)
        return torch.from_numpy((x - self.mean[:, None, None]) / self.std[:, None, None])
