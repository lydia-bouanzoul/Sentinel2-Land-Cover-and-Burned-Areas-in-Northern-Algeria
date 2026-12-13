"""U-Net for burned-area segmentation (Task 5, student 2).

The three variants use the SAME network. Only the starting weights of the encoder differ:
    unet_scratch    random init
    unet_imagenet   torchvision ResNet-18 ImageNet weights, first convolution adapted to 12 bands
    unet_simclr     Task 3 SimCLR encoder (simclr_B_encoder_12bands.pt, class src.resnet18_ms.ResNet18)

Input contract   float32 tensor [B, 12, H, W], bands in src.bands.BANDS_12 order, each band standardised
                 with the mean / std of the TRAIN events (BurnedAreaDataset does this). H and W must be
                 multiples of 16 (the encoder downsamples 4 times). Fire tiles are 64 x 64.
Output contract  raw logits [B, 1, H, W]; sigmoid(logits) = probability of 'burned'.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bands import BANDS_12
from ..resnet18_ms import ResNet18

MODEL_NAMES = ('unet_scratch', 'unet_imagenet', 'unet_simclr')
IN_CHANNELS = len(BANDS_12)


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def up2(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)


class UNet(nn.Module):
    """ResNet-18 encoder (Task 3 architecture: 3x3 stem, stride 2, no max-pool) + U-Net decoder.

    Encoder maps for an H x W input: x0 64 ch and x1 64 ch at H/2, x2 128 at H/4, x3 256 at H/8, x4 512 at H/16.
    The encoder never sees full resolution, so a small full-resolution branch on the input (`full`, always
    randomly initialised, identical in the three variants) feeds the last decoder block: without it the
    mask could not follow 10 m pixel edges.
    """

    def __init__(self, in_ch=IN_CHANNELS):
        super().__init__()
        self.in_ch = in_ch
        self.encoder = ResNet18(in_ch)
        self.full = conv_block(in_ch, 32)           # H, not part of the encoder
        self.dec3 = conv_block(512 + 256, 256)      # H/8
        self.dec2 = conv_block(256 + 128, 128)      # H/4
        self.dec1 = conv_block(128 + 64 + 64, 64)   # H/2: skips from layer1 and from the stem
        self.dec0 = conv_block(64 + 32, 32)         # H: skip from the full-resolution branch
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_ch:
            raise ValueError(f'expected [B, {self.in_ch}, H, W], got {tuple(x.shape)}')
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError(f'H and W must be multiples of 16, got {tuple(x.shape[-2:])}')
        x0, x1, x2, x3, x4 = self.encoder.feature_maps(x)
        d = self.dec3(torch.cat([up2(x4), x3], 1))
        d = self.dec2(torch.cat([up2(d), x2], 1))
        d = self.dec1(torch.cat([up2(d), x1, x0], 1))
        d = self.dec0(torch.cat([up2(d), self.full(x)], 1))
        return self.head(d)


def adapt_imagenet_conv1(w_rgb, bands=BANDS_12, kernel=3):
    """torchvision conv1 [64, 3, 7, 7] -> [64, len(bands), kernel, kernel] for our 3x3 multispectral stem.

    Spatial: 7x7 is average-pooled to 3x3 and rescaled by 49/9, so each filter keeps roughly the same
    magnitude. Bands: B04, B03, B02 take the R, G, B filters; every other band takes their mean. The kernel
    is then scaled by 3 / n_bands, so a patch where all bands are equal gives the same activation as the
    3-band pooled kernel. No band is dropped.
    """
    if tuple(w_rgb.shape[:2]) != (64, 3):
        raise ValueError(f'expected an ImageNet conv1 of shape [64, 3, k, k], got {tuple(w_rgb.shape)}')
    k_in = w_rgb.shape[-1]
    w = F.adaptive_avg_pool2d(w_rgb, kernel) * (k_in * k_in) / (kernel * kernel)
    rgb_index = {'B04': 0, 'B03': 1, 'B02': 2}
    mean = w.mean(1)
    out = torch.stack([w[:, rgb_index[b]] if b in rgb_index else mean for b in bands], 1)
    return out * (3.0 / len(bands))


def load_imagenet_encoder(encoder, imagenet_state=None):
    """Copy torchvision ResNet-18 ImageNet weights into our encoder (same layer names, see resnet18_ms.py).

    imagenet_state: a torchvision resnet18 state_dict; None downloads IMAGENET1K_V1 (needs internet).
    Returns a report: which weights were copied, adapted and skipped.
    """
    if imagenet_state is None:
        import torchvision
        imagenet_state = torchvision.models.resnet18(weights='IMAGENET1K_V1').state_dict()
    own = encoder.state_dict()
    new, copied, skipped = {}, [], []
    for k, v in imagenet_state.items():
        if k == 'conv1.weight':
            new[k] = adapt_imagenet_conv1(v, kernel=own[k].shape[-1])
        elif k in own and own[k].shape == v.shape:
            new[k] = v
            copied.append(k)
        else:
            skipped.append(k)                     # fc.* (classifier), not part of the encoder
    res = encoder.load_state_dict(new, strict=False)
    if res.missing_keys:
        raise RuntimeError(f'ImageNet weights missing for encoder keys: {res.missing_keys}')
    return {'source': 'torchvision resnet18 IMAGENET1K_V1', 'copied': len(copied),
            'adapted': ['conv1.weight'], 'skipped': skipped}


def load_simclr_encoder(encoder, checkpoint):
    """Load the Task 3 SimCLR encoder (a plain state_dict of src.resnet18_ms.ResNet18, 12 bands).

    Every encoder weight must be present: a partly random encoder must never be reported as SimCLR.
    """
    sd = torch.load(checkpoint, map_location='cpu')
    if isinstance(sd, dict) and 'encoder' in sd and isinstance(sd['encoder'], dict):
        sd = sd['encoder']                        # a raw Task 3 training checkpoint, not the T5 export
    w = sd.get('conv1.weight')
    if w is None or w.shape[1] != encoder.in_ch:
        got = None if w is None else w.shape[1]
        raise ValueError(f'{checkpoint}: conv1 expects {got} bands, the U-Net uses {encoder.in_ch}. '
                         f'Use the 12-band export (simclr_B_encoder_12bands.pt).')
    res = encoder.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f'{checkpoint} does not match the encoder: missing {res.missing_keys}, '
                           f'unexpected {res.unexpected_keys}')
    return {'source': str(checkpoint), 'copied': len(sd), 'adapted': [], 'skipped': []}


def build_model(name, simclr_checkpoint=None, imagenet_state=None, in_ch=IN_CHANNELS):
    """Return (model, init_report). name is one of MODEL_NAMES."""
    if name not in MODEL_NAMES:
        raise ValueError(f'unknown model {name!r}; choose from {MODEL_NAMES}')
    model = UNet(in_ch)
    if name == 'unet_scratch':
        report = {'source': 'random (PyTorch default init of src.resnet18_ms.ResNet18)'}
    elif name == 'unet_imagenet':
        report = load_imagenet_encoder(model.encoder, imagenet_state)
    else:
        if simclr_checkpoint is None:
            raise ValueError('unet_simclr needs simclr_checkpoint (Task 3 file simclr_B_encoder_12bands.pt)')
        report = load_simclr_encoder(model.encoder, simclr_checkpoint)
    report['model'] = name
    return model, report
