"""ResNet-18 for Sentinel-2 patches, pretrained with SimCLR by Task 3 (13 or 12 input bands).

enc = ResNet18(in_ch=12); enc.load_state_dict(torch.load('simclr_B_encoder_12bands.pt'))
enc(x)               -> (n, 512) one vector per patch
enc.feature_maps(x)  -> [x0, x1, x2, x3, x4] for a U-Net decoder:
                        64 ch at 1/2, 64 at 1/2, 128 at 1/4, 256 at 1/8, 512 at 1/16 of the input size
Stem: 3x3 conv, stride 2, no max-pool.
"""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18(nn.Module):
    out_dim = 512

    def __init__(self, in_ch=12):
        super().__init__()
        self.in_ch = in_ch
        self.conv1 = nn.Conv2d(in_ch, 64, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def feature_maps(self, x):
        x0 = self.relu(self.bn1(self.conv1(x)))
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return [x0, x1, x2, x3, x4]

    def forward(self, x):
        return torch.flatten(self.avgpool(self.feature_maps(x)[-1]), 1)
