"""Stub loader for the U-Net handed to student 1 (Task 5 hand-off contract).

load_unet(path) returns the U-Net in eval mode: a float32 tensor [B, 12, H, W], bands in
src.bands.BANDS_12 order, each band ALREADY standardised, gives the raw logits [B, 1, H, W]
(sigmoid(logits) = probability of 'burned'). This is the exact contract of code/resnet_stub.py
in the hand-off zip (MyDrive/task5/for_student1/code/), kept so code written against that zip
still runs inside the repository.

The demo application (src/demo_predict.py) normally goes through src.segmentation.predict.Segmenter
instead, which also applies the normalisation stored in the checkpoint; for the raw model use:

    import numpy as np, torch
    from src.resnet_stub import load_unet
    from src.bands import BANDS_12
    model = load_unet('models/unet_best.pt')
    z = np.load('event_C_Eltarf_2022.npz')
    mean, std = event_norm_stats(EVENT_DIR, ['event_A_Tizi_Ouzou_2021', 'event_B_Bejaia_2023'])
    x = torch.tensor((z['X'][:4].astype(np.float32) - mean[:, None, None]) / std[:, None, None])
    logits = model(x)                    # [4, 1, 64, 64]
"""
import torch

from .bands import BANDS_12
from .segmentation.unet import MODEL_NAMES, UNet


def load_unet(path):
    """The U-Net of a Task 5 checkpoint in eval mode: standardised [B, 12, H, W] -> logits [B, 1, H, W]."""
    ck = torch.load(path, map_location='cpu')
    for k in ('model', 'model_name', 'bands'):
        if not isinstance(ck, dict) or k not in ck:
            raise ValueError(f'{path} is not a Task 5 U-Net checkpoint: missing {k!r}')
    if ck['model_name'] not in MODEL_NAMES or list(ck['bands']) != BANDS_12:
        raise ValueError(f'{path}: model {ck["model_name"]!r} on bands {ck["bands"]} is not one of '
                         f'{MODEL_NAMES} on BANDS_12')
    model = UNet(len(BANDS_12))
    try:
        model.load_state_dict(ck['model'])
    except RuntimeError as e:
        raise ValueError(f'{path}: weights do not fit the U-Net ({e})') from None
    return model.eval()
