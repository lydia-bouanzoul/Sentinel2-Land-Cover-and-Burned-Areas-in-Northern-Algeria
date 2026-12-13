"""Task 5 (student 2) checks on synthetic tensors: no real data or internet needed.

    python -m pytest tests/test_segmentation.py -q
"""
import json

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from src.bands import BANDS_12
from src.evaluate import segmentation_metrics
from src.resnet18_ms import ResNet18
from src.segmentation.losses import dice_bce_loss
from src.segmentation.predict import Segmenter, score_runs
from src.segmentation.train import train
from src.segmentation.unet import UNet, adapt_imagenet_conv1, build_model, load_imagenet_encoder

B12 = BANDS_12.index('B12')


class SyntheticTiles(Dataset):
    """Learnable toy task: a pixel is 'burned' when its B12 value is high; a few pixels are 255."""

    def __init__(self, n, seed, size=64):
        g = torch.Generator().manual_seed(seed)
        self.X = torch.randn(n, 12, size, size, generator=g)
        self.M = (self.X[:, B12] > 0.3).long()
        self.M[torch.rand(n, size, size, generator=g) < 0.05] = 255
        self.mean, self.std = np.zeros(12, np.float32), np.ones(12, np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.M[i]


def test_output_shape_matches_input():
    model = UNet().eval()
    for size in (64, 128):
        with torch.no_grad():
            assert model(torch.randn(2, 12, size, size)).shape == (2, 1, size, size)


@pytest.mark.parametrize('shape', [(2, 13, 64, 64), (2, 12, 60, 64), (12, 64, 64)])
def test_wrong_input_is_refused(shape):
    with pytest.raises(ValueError):
        UNet()(torch.randn(*shape))


def test_forward_backward_reaches_encoder_and_head():
    model = UNet()
    x, m = torch.randn(2, 12, 64, 64), torch.randint(0, 2, (2, 64, 64))
    dice_bce_loss(model(x), m).backward()
    assert model.encoder.conv1.weight.grad.abs().sum() > 0
    assert model.head.weight.grad.abs().sum() > 0


def test_ignored_pixels_do_not_change_the_loss():
    logits, m = torch.randn(2, 1, 64, 64), torch.randint(0, 2, (2, 64, 64))
    m[:, :10] = 255
    other = logits.clone()
    other[:, 0, :10] = 50.0                       # change only ignored pixels
    assert torch.isclose(dice_bce_loss(logits, m, 2.0), dice_bce_loss(other, m, 2.0))
    logits.requires_grad_(True)
    dice_bce_loss(logits, m, 2.0).backward()
    assert logits.grad[:, 0, :10].abs().sum() == 0


def test_loss_is_lower_for_a_perfect_prediction():
    m = torch.randint(0, 2, (2, 64, 64))
    perfect = (m.float() * 2 - 1)[:, None] * 20
    assert dice_bce_loss(perfect, m) < 0.01 < dice_bce_loss(torch.zeros(2, 1, 64, 64), m)


def test_imagenet_mapping_copies_every_layer_and_adapts_conv1():
    import torchvision
    ref = torchvision.models.resnet18(weights=None).state_dict()   # same keys and shapes as the ImageNet file
    enc = ResNet18(12)
    report = load_imagenet_encoder(enc, ref)
    sd = enc.state_dict()
    assert sd['conv1.weight'].shape == (64, 12, 3, 3)
    for k in ('layer1.0.conv1.weight', 'layer4.1.bn2.running_var', 'layer3.0.downsample.0.weight'):
        assert torch.equal(sd[k], ref[k])
    assert report['skipped'] == ['fc.weight', 'fc.bias']


def test_imagenet_conv1_keeps_rgb_filters_and_uniform_response():
    w = torch.randn(64, 3, 7, 7)
    out = adapt_imagenet_conv1(w)
    assert out.shape == (64, 12, 3, 3)
    pooled = torch.nn.functional.adaptive_avg_pool2d(w, 3) * 49 / 9
    for band, rgb in (('B04', 0), ('B03', 1), ('B02', 2)):
        assert torch.allclose(out[:, BANDS_12.index(band)], pooled[:, rgb] * 3 / 12, atol=1e-6)
    assert torch.allclose(out.sum(1), pooled.sum(1), atol=1e-5)   # all bands equal -> same as the RGB kernel


def test_simclr_checkpoint_is_loaded_exactly(tmp_path):
    enc = ResNet18(12)
    torch.save(enc.state_dict(), tmp_path / 'simclr_12.pt')
    model, report = build_model('unet_simclr', simclr_checkpoint=tmp_path / 'simclr_12.pt')
    for k, v in enc.state_dict().items():
        assert torch.equal(model.encoder.state_dict()[k], v)
    assert report['copied'] == len(enc.state_dict())


def test_simclr_13_band_or_partial_checkpoint_is_refused(tmp_path):
    torch.save(ResNet18(13).state_dict(), tmp_path / 'b13.pt')
    with pytest.raises(ValueError):
        build_model('unet_simclr', simclr_checkpoint=tmp_path / 'b13.pt')
    sd = ResNet18(12).state_dict()
    sd.pop('layer4.1.conv2.weight')
    torch.save(sd, tmp_path / 'partial.pt')
    with pytest.raises(RuntimeError):
        build_model('unet_simclr', simclr_checkpoint=tmp_path / 'partial.pt')


def test_model_can_overfit_one_batch():
    torch.manual_seed(0)
    ds = SyntheticTiles(4, seed=1)
    x, m = ds.X, ds.M
    model = UNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(100):
        opt.zero_grad()
        loss = dice_bce_loss(model(x), m)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = (model(x)[:, 0] > 0).long()
    ok = m != 255
    assert (pred[ok] == m[ok]).float().mean() > 0.95, loss.item()


CFG = {'seed': 0, 'train_fraction': 1.0, 'epochs': 3, 'patience': 5, 'batch_size': 8, 'lr': 1e-3,
       'weight_decay': 1e-4, 'pos_weight': None, 'dice_weight': 1.0, 'threshold': 0.5, 'amp': True,
       'models': {'unet_scratch': {'encoder_lr_mult': 1.0}}}


def test_training_run_writes_reloadable_outputs(tmp_path):
    model, summary = train(CFG, 'unet_scratch', SyntheticTiles(32, 1), SyntheticTiles(8, 2), tmp_path, 'cpu')
    for f in ('config.json', 'init_report.json', 'history.csv', 'best.pt', 'summary.json'):
        assert (tmp_path / f).exists(), f
    ck = torch.load(tmp_path / 'best.pt', map_location='cpu')
    assert ck['bands'] == BANDS_12 and ck['model_name'] == 'unet_scratch' and ck['norm']['mean'] == [0.0] * 12
    reloaded = UNet()
    reloaded.load_state_dict(ck['model'])
    assert 1 <= summary['best_epoch'] <= 3
    assert json.loads((tmp_path / 'config.json').read_text())['pos_weight_used'] > 0
    assert 0.1 <= summary['threshold'] <= 0.9 and ck['threshold'] == summary['threshold']
    assert summary['val_at_threshold']['dice'] >= summary['best_val']['dice'] - 1e-9   # 0.5 is in the sweep
    assert Segmenter(tmp_path / 'best.pt').threshold == summary['threshold']   # the API loads a real run


def test_training_is_reproducible(tmp_path):
    cfg = dict(CFG, epochs=1)
    _, a = train(cfg, 'unet_scratch', SyntheticTiles(16, 1), SyntheticTiles(8, 2), tmp_path / 'a', 'cpu')
    _, b = train(cfg, 'unet_scratch', SyntheticTiles(16, 1), SyntheticTiles(8, 2), tmp_path / 'b', 'cpu')
    assert a['best_val'] == b['best_val']


def _fake_run(run_dir, threshold=0.5, **changes):
    """A best.pt with the fields train() saves, random weights, DN-scale normalisation."""
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    ck = {'model': UNet().state_dict(), 'model_name': 'unet_scratch', 'epoch': 3, 'bands': BANDS_12,
          'norm': {'mean': [1000.0] * 12, 'std': [500.0] * 12}, 'threshold': threshold,
          'config': {'seed': 0, 'eval_mask': 'mask_manual'}, **changes}
    torch.save(ck, run_dir / 'best.pt')
    return run_dir / 'best.pt'


def _dn_tiles(n, seed=0, size=64):
    return np.random.default_rng(seed).integers(0, 3000, (n, 12, size, size)).astype(np.uint16)


def test_predict_applies_training_normalisation_and_threshold(tmp_path):
    seg = Segmenter(_fake_run(tmp_path, threshold=0.4))
    x = _dn_tiles(3)
    out = seg.predict(x)
    assert out['proba'].shape == (3, 64, 64) and out['proba'].dtype == np.float32 and out['mask'].dtype == np.uint8
    with torch.no_grad():
        ref = torch.sigmoid(seg.model(torch.from_numpy((x.astype(np.float32) - 1000) / 500)))[:, 0].numpy()
    assert np.allclose(out['proba'], ref, atol=1e-6)
    assert out['threshold'] == 0.4 and np.array_equal(out['mask'], (out['proba'] >= 0.4).astype(np.uint8))
    assert np.array_equal(seg.predict(x, threshold=0.9)['mask'], (out['proba'] >= 0.9).astype(np.uint8))
    one = seg.predict(x[0])
    assert one['proba'].shape == (64, 64) and np.allclose(one['proba'], out['proba'][0], atol=1e-5)


def test_predict_is_deterministic_across_loads(tmp_path):
    path, x = _fake_run(tmp_path), _dn_tiles(2, seed=1)
    assert np.array_equal(Segmenter(path).predict(x)['proba'], Segmenter(path).predict(x)['proba'])


@pytest.mark.parametrize('tiles, word', [(np.zeros((2, 13, 64, 64), np.uint16), 'bands'),
                                         (np.zeros((2, 12, 60, 64), np.uint16), 'multiples'),
                                         (np.zeros((12, 64), np.uint16), 'shape'),
                                         (np.zeros((2, 12, 64, 64), np.float32), 'integer')])
def test_predict_refuses_bad_tiles(tmp_path, tiles, word):
    with pytest.raises(ValueError, match=word):
        Segmenter(_fake_run(tmp_path)).predict(tiles)


def test_incompatible_checkpoints_are_refused(tmp_path):
    torch.save(UNet().state_dict(), tmp_path / 'raw.pt')          # weights only, no metadata
    bad = [tmp_path / 'raw.pt',
           _fake_run(tmp_path / 'bands', bands=BANDS_12[:11] + ['B10']),
           _fake_run(tmp_path / 'norm', norm={'mean': [0.0] * 13, 'std': [1.0] * 13}),
           _fake_run(tmp_path / 'weights', model=UNet(13).state_dict())]
    for path in bad:
        with pytest.raises(ValueError):
            Segmenter(path)


def test_score_runs_writes_metrics_and_predictions(tmp_path):
    x = _dn_tiles(5, seed=2)
    manual = np.random.default_rng(3).integers(0, 2, (5, 64, 64)).astype(np.uint8)
    manual[:, :4] = 255
    origins = np.arange(10).reshape(5, 2) * 64
    np.savez(tmp_path / 'event_T.npz', X=x, mask=np.zeros_like(manual), mask_manual=manual, origins=origins)
    runs = [_fake_run(tmp_path / f'unet_scratch_seed{s}_frac1.0').parent for s in (0, 1)]
    rows = score_runs(runs, tmp_path, 'event_T', tmp_path / 'out' / 'test.csv')
    out = Segmenter(runs[0] / 'best.pt').predict(x)
    pred = np.load(runs[0] / 'pred_event_T.npz')
    assert np.array_equal(pred['mask'], out['mask']) and np.array_equal(pred['origins'], origins)
    assert rows[0] == dict(rows[0], **segmentation_metrics(out['mask'], manual))   # mask_manual, 255 ignored
    assert len((tmp_path / 'out' / 'test.csv').read_text().splitlines()) == 3
