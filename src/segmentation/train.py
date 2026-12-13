"""One training loop for the three U-Net variants (Task 5, student 2).

The variants differ only by the encoder's starting weights (and its learning-rate multiplier, set per
variant in the config). Split, tiles, augmentations, loss, optimiser, schedule and stopping rule are shared.

Colab:
    !python -m src.segmentation.train --config configs/task5_unet.json --model unet_scratch \
        --event_dir /content/drive/MyDrive/pattern_recognition/algeria_processed --out /content/drive/MyDrive/task5_runs

Each run folder gets: config.json, init_report.json, history.csv, best.pt (best validation Dice).
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..bands import BANDS_12
from ..evaluate import segmentation_metrics
from .losses import dice_bce_loss, pos_weight_from_loader
from .unet import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def subsample(ds, fraction, seed):
    """Fixed random fraction of the training tiles (25 / 50 / 100 % experiment)."""
    if fraction >= 1.0:
        return ds
    n = max(1, int(round(len(ds) * fraction)))
    idx = np.sort(np.random.default_rng(seed).choice(len(ds), n, replace=False))
    return Subset(ds, idx.tolist())


@torch.no_grad()
def predict_proba(model, loader, device):
    """Probabilities [N, H, W] and masks [N, H, W] for every tile of the loader, in loader order."""
    model.eval()
    P, M = [], []
    for x, m in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            logits = model(x.to(device))
        P.append(torch.sigmoid(logits.float())[:, 0].cpu().numpy())
        M.append(m.numpy())
    return np.concatenate(P), np.concatenate(M)


def train(cfg, model_name, train_ds, val_ds, out_dir, device=None):
    """Train one variant; returns (model with the best weights, summary dict)."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    mcfg = cfg['models'][model_name]
    seed_everything(cfg['seed'])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = subsample(train_ds, cfg['train_fraction'], cfg['seed'])
    g = torch.Generator().manual_seed(cfg['seed'])
    train_dl = DataLoader(train_ds, cfg['batch_size'], shuffle=True, drop_last=True, generator=g)
    val_dl = DataLoader(val_ds, cfg['batch_size'], shuffle=False)
    pos_weight = cfg['pos_weight'] or pos_weight_from_loader(DataLoader(train_ds, 256))

    model, report = build_model(model_name, simclr_checkpoint=mcfg.get('checkpoint'))
    model.to(device)
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    dec = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{'params': enc, 'lr': cfg['lr'] * mcfg['encoder_lr_mult']},
                             {'params': dec, 'lr': cfg['lr']}], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    use_amp = cfg['amp'] and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    run_cfg = dict(cfg, model=model_name, model_cfg=mcfg, pos_weight_used=pos_weight,
                   n_train_tiles=len(train_ds), n_val_tiles=len(val_ds), device=str(device))
    (out_dir / 'config.json').write_text(json.dumps(run_cfg, indent=2))
    (out_dir / 'init_report.json').write_text(json.dumps(report, indent=2))
    norm = {k: [float(v) for v in getattr(getattr(val_ds, 'dataset', val_ds), k)]
            for k in ('mean', 'std') if hasattr(getattr(val_ds, 'dataset', val_ds), k)}

    history, best, bad = [], {'dice': -1.0}, 0
    for epoch in range(1, cfg['epochs'] + 1):
        t0 = time.time()
        model.train()
        losses = []
        for x, m in train_dl:
            x, m = x.to(device), m.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = dice_bce_loss(logits, m, pos_weight, cfg['dice_weight'])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        P, M = predict_proba(model, val_dl, device)
        val_loss = float(dice_bce_loss(torch.logit(torch.from_numpy(P).clamp(1e-6, 1 - 1e-6))[:, None],
                                       torch.from_numpy(M), pos_weight, cfg['dice_weight']))
        met = segmentation_metrics((P >= cfg['threshold']).astype(np.uint8), M)
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_loss': val_loss,
               **{f'val_{k}': met[k] for k in ('iou', 'dice', 'precision', 'recall')},
               'lr_decoder': opt.param_groups[1]['lr'], 'seconds': round(time.time() - t0, 1)}
        history.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

        if met['dice'] > best['dice']:
            best, bad = dict(met, epoch=epoch), 0
            torch.save({'model': model.state_dict(), 'model_name': model_name, 'epoch': epoch, 'val': met,
                        'threshold': cfg['threshold'], 'bands': BANDS_12, 'in_channels': model.in_ch,
                        'norm': norm, 'config': run_cfg, 'init_report': report}, out_dir / 'best.pt')
        else:
            bad += 1
            if bad >= cfg['patience']:
                print(f'early stop: no validation Dice gain for {bad} epochs')
                break

    with open(out_dir / 'history.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    ck = torch.load(out_dir / 'best.pt', map_location=device)
    model.load_state_dict(ck['model'])

    # decision threshold chosen on the validation events only (test events are never used here)
    P, M = predict_proba(model, val_dl, device)
    sweep = {round(float(t), 2): segmentation_metrics((P >= t).astype(np.uint8), M)
             for t in np.arange(0.1, 0.91, 0.05)}
    thr = max(sweep, key=lambda t: sweep[t]['dice'])
    ck['threshold'], ck['val_at_threshold'] = thr, sweep[thr]
    torch.save(ck, out_dir / 'best.pt')

    summary = {'model': model_name, 'seed': cfg['seed'], 'train_fraction': cfg['train_fraction'],
               'best_epoch': best['epoch'], 'best_val': best, 'epochs_run': len(history),
               'threshold': thr, 'val_at_threshold': sweep[thr], 'out_dir': str(out_dir)}
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    return model, summary


def main():
    from ..datasets import BurnedAreaDataset

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='configs/task5_unet.json')
    ap.add_argument('--model', required=True, choices=['unet_scratch', 'unet_imagenet', 'unet_simclr'])
    ap.add_argument('--event_dir', required=True, help='folder with <event>.npz fire tiles (team Drive)')
    ap.add_argument('--out', required=True, help='parent folder for run folders')
    ap.add_argument('--splits', default='splits/events_split.json')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--train_fraction', type=float)
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--simclr_checkpoint')
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text())
    for k in ('seed', 'train_fraction', 'epochs'):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.simclr_checkpoint:
        cfg['models']['unet_simclr']['checkpoint'] = a.simclr_checkpoint

    train_ds = BurnedAreaDataset(a.event_dir, a.splits, 'train', augment=True, mask_key=cfg['train_mask'])
    val_ds = BurnedAreaDataset(a.event_dir, a.splits, 'val', norm=(train_ds.mean, train_ds.std),
                               mask_key=cfg['eval_mask'])
    run = f"{a.model}_seed{cfg['seed']}_frac{cfg['train_fraction']}"
    train(cfg, a.model, train_ds, val_ds, Path(a.out) / run)


if __name__ == '__main__':
    main()
