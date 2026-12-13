"""Loss for burned-area segmentation: soft Dice + weighted binary cross-entropy, on valid pixels only.

Mask convention (src.masks / BurnedAreaDataset): 0 unburned, 1 burned, 255 ignore (cloud, shadow, no data,
water). Ignored pixels add nothing to the loss and get no gradient.
"""
import torch
import torch.nn.functional as F

IGNORE = 255


def dice_bce_loss(logits, target, pos_weight=1.0, dice_weight=1.0, eps=1.0):
    """logits [B, 1, H, W] (raw), target [B, H, W] int with values 0 / 1 / 255.

    BCE: mean over valid pixels, burned pixels weighted by pos_weight (n_unburned / n_burned of the train set).
    Dice: one soft Dice over all valid pixels of the batch, so tiles with no burned pixel do not explode it.
    """
    logits = logits[:, 0].float()
    valid = (target != IGNORE).float()
    t = (target == 1).float()
    pw = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=pw, reduction='none')
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    tv = t * valid
    dice = 1 - (2 * (p * tv).sum() + eps) / (p.sum() + tv.sum() + eps)
    return bce + dice_weight * dice


def pos_weight_from_loader(loader):
    """n_unburned / n_burned over the valid pixels of a (training) loader."""
    pos = neg = 0
    for _, m in loader:
        pos += int((m == 1).sum())
        neg += int((m == 0).sum())
    if pos == 0:
        raise ValueError('no burned pixel in the training data: check the masks before training')
    return neg / pos
