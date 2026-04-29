from typing import Tuple, Sequence, Dict, Union, Optional, Callable
import math
import torch
import torch.nn as nn
import torchvision

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class SimpleResNet(nn.Module):
    def __init__(self, layers, img_channels=3, num_classes=1000):
        super(SimpleResNet, self).__init__()
        self.in_channels = 64
        # Feature dimension produced by this encoder.
        # The current implementation returns the output of the final FC layer,
        # so this must match num_classes.
        self.output_channels = int(num_classes)
        self.conv1 = nn.Conv2d(img_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(BasicBlock, 64, layers[0])
        self.layer2 = self._make_layer(BasicBlock, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, planes, stride, downsample))
        self.in_channels = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

def simple_resnet18(img_channels=3, num_classes=1000):
    return SimpleResNet([2, 2, 2, 2], img_channels, num_classes)


class TinyCNNEncoder(nn.Module):
    """Lightweight CNN encoder for 64x64 occupancy maps.

    Designed for high-throughput proposal generation: few conv layers with
    striding + global pooling.
    """

    def __init__(
        self,
        img_channels: int = 1,
        output_dim: int = 128,
        channels: Sequence[int] = (32, 64, 128),
        use_group_norm: bool = True,
    ):
        super().__init__()
        self.output_channels = int(output_dim)

        layers = []
        in_ch = int(img_channels)
        for out_ch in channels:
            out_ch = int(out_ch)
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False))
            if use_group_norm:
                # Keep num_groups valid for small channels.
                num_groups = max(1, out_ch // 16)
                layers.append(nn.GroupNorm(num_groups=num_groups, num_channels=out_ch))
            else:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_ch, self.output_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class FlattenMLPEncoder(nn.Module):
    """Simplest encoder: flatten image then MLP.

    This is the cheapest to implement but may underfit; useful as a speed-first baseline.
    """

    def __init__(
        self,
        img_channels: int = 1,
        img_size: int = 64,
        hidden_dim: int = 256,
        output_dim: int = 128,
    ):
        super().__init__()
        self.output_channels = int(output_dim)
        in_dim = int(img_channels) * int(img_size) * int(img_size)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(hidden_dim), self.output_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
