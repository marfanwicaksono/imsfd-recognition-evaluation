"""
AdaFace IResNet backbone.
Uses a different layer naming/structure than insightface's IResNet.

Architecture:
  input_layer: Conv2d -> BN -> PReLU
  body: Sequential of bottleneck_IR blocks
  output_layer: BN -> Dropout -> Flatten -> Linear -> BN
"""

import torch
from torch import nn
from collections import namedtuple


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class bottleneck_IR(nn.Module):
    def __init__(self, in_channel, depth, stride):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                nn.BatchNorm2d(depth),
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            nn.BatchNorm2d(depth),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        )

    def forward(self, x):
        shortcut = self.shortcut_layer(x)
        res = self.res_layer(x)
        return res + shortcut


def get_block(in_channel, depth, num_units, stride=2):
    return [bottleneck_IR(in_channel, depth, stride)] + \
           [bottleneck_IR(depth, depth, 1) for _ in range(num_units - 1)]


def get_blocks(num_layers):
    if num_layers == 50:
        blocks = [
            get_block(64, 64, 3, stride=2),
            get_block(64, 128, 4, stride=2),
            get_block(128, 256, 14, stride=2),
            get_block(256, 512, 3, stride=2),
        ]
    elif num_layers == 100:
        blocks = [
            get_block(64, 64, 3, stride=2),
            get_block(64, 128, 13, stride=2),
            get_block(128, 256, 30, stride=2),
            get_block(256, 512, 3, stride=2),
        ]
    else:
        raise ValueError(f"Unsupported num_layers: {num_layers}")
    return blocks


class AdaFaceIR(nn.Module):
    """AdaFace IR backbone (112x112 input, 512-d output)."""

    def __init__(self, num_layers=100, drop_ratio=0.4):
        super().__init__()
        blocks = get_blocks(num_layers)
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        modules = []
        for block in blocks:
            modules.extend(block)
        self.body = nn.Sequential(*modules)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(drop_ratio),
            Flatten(),
            nn.Linear(512 * 7 * 7, 512),
            nn.BatchNorm1d(512, affine=False),
        )

    def forward(self, x):
        x = self.input_layer(x)
        x = self.body(x)
        x = self.output_layer(x)
        return x


def adaface_ir50(**kwargs):
    return AdaFaceIR(num_layers=50, **kwargs)


def adaface_ir100(**kwargs):
    return AdaFaceIR(num_layers=100, **kwargs)
