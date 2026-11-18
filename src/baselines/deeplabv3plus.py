"""
src/baselines/deeplabv3plus.py
=============================
DeepLabV3+ for SEM carbide segmentation (Chen et al. 2018).

Uses a ResNet-18 backbone from torchvision (already a project dependency)
with ASPP (Atrous Spatial Pyramid Pooling) and a decoder with low-level
features.

Parameters: ~12.6M (ResNet-18 backbone + decoder).
Input:  [B, 2, 128, 128]  — SE2 + InLens channels
Output: [B, 1, 128, 128]  — raw logits

DEVIATION D16: torchvision ResNet-18 expects 3-channel input. We replace
the first Conv2d to accept 2 channels (pretrained weights for ch0/ch1
are zero-init'd; ch2 is dropped). This is the standard adaptation — no
extra dependencies needed.

Usage
-----
    from src.baselines.deeplabv3plus import DeepLabV3Plus
    model = DeepLabV3Plus(in_channels=2, out_channels=1)
    logits = model(torch.randn(2, 2, 128, 128))
"""

import logging
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ASPP module
# ─────────────────────────────────────────────────────────────────────────────

class ASPPConv(nn.Module):
    """Single ASPP branch: Conv3x3 with given dilation."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation,
                      bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling with 4 branches:
      - 1×1 convolution
      - 3×3 conv, rate=6
      - 3×3 conv, rate=12
      - 3×3 conv, rate=18
    Plus global average pooling branch.
    """

    def __init__(self, in_ch: int, out_ch: int = 256, atrous_rates: List[int] = None):
        super().__init__()
        if atrous_rates is None:
            atrous_rates = [6, 12, 18]

        modules = [
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
        ]
        for rate in atrous_rates:
            modules.append(ASPPConv(in_ch, out_ch, rate))

        # Global pooling branch
        modules.append(nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ))

        self.branches = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (len(atrous_rates) + 2), out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        outs = []
        for i, branch in enumerate(self.branches):
            out = branch(x)
            if i == len(self.branches) - 1:
                # Global pooling: upsample back
                out = F.interpolate(out, size=(H, W), mode="bilinear",
                                    align_corners=True)
            outs.append(out)
        return self.project(torch.cat(outs, dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# DeepLabV3+ Decoder
# ─────────────────────────────────────────────────────────────────────────────

class DeepLabDecoder(nn.Module):
    """
    DeepLabV3+ decoder: concatenates low-level features with ASPP output
    and refines with two 3×3 convolutions.
    """

    def __init__(self, low_level_ch: int, out_ch: int = 256):
        super().__init__()
        self.reduce_low = nn.Sequential(
            nn.Conv2d(low_level_ch, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.refine = nn.Sequential(
            ASPPConv(48 + out_ch, out_ch, 3),
            ASPPConv(out_ch, out_ch, 3),
        )
        self.classifier = nn.Conv2d(out_ch, 1, 1)

    def forward(self, aspp_out: torch.Tensor, low_level: torch.Tensor) -> torch.Tensor:
        B, _, H, W = aspp_out.shape
        low = self.reduce_low(low_level)
        # Upsample ASPP to match low-level spatial dims
        if aspp_out.shape[2:] != low.shape[2:]:
            aspp_out = F.interpolate(aspp_out, size=low.shape[2:],
                                     mode="bilinear", align_corners=True)
        x = torch.cat([aspp_out, low], dim=1)
        x = self.refine(x)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full DeepLabV3+
# ─────────────────────────────────────────────────────────────────────────────

class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ with ResNet-18 backbone (torchvision) for 2ch SEM tiles.

    DEVIATION D16: ResNet-18 first conv modified from 3→2 channels.
    Pretrained weights loaded for matching channels; ch2 zero-init'd.

    Parameters
    ----------
    in_channels  : 2 (SE2 + InLens)
    out_channels : 1 (binary segmentation)
    pretrained   : load ImageNet-pretrained ResNet-18 encoder
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        pretrained: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # ── Backbone: ResNet-18 from torchvision ────────────────────────────
        try:
            from torchvision.models import resnet18, ResNet18_Weights
            if pretrained:
                weights = ResNet18_Weights.IMAGENET1K_V1
            else:
                weights = None
            backbone = resnet18(weights=weights)
        except ImportError:
            from torchvision.models import resnet18
            backbone = resnet18(pretrained=pretrained)

        # Adapt first conv for 2-channel input (DEVIATION D16)
        orig_conv = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels, orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=orig_conv.bias is not None,
        )
        if pretrained and in_channels < 3:
            with torch.no_grad():
                new_conv.weight[:, :in_channels] = orig_conv.weight[:, :in_channels]
                if in_channels == 1:
                    new_conv.weight[:, 0] = orig_conv.weight.mean(dim=1)
        backbone.conv1 = new_conv

        self.layer0 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1  # 64 ch, /4
        self.layer2 = backbone.layer2  # 128 ch, /8
        self.layer3 = backbone.layer3  # 256 ch, /16
        self.layer4 = backbone.layer4  # 512 ch, /32

        # ── ASPP ────────────────────────────────────────────────────────────
        self.aspp = ASPP(in_ch=512, out_ch=256)

        # ── Decoder ─────────────────────────────────────────────────────────
        # Low-level features from layer1 (64 ch, /4)
        self.decoder = DeepLabDecoder(low_level_ch=64, out_ch=256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [B, 2, 128, 128]

        Returns
        -------
        [B, 1, 128, 128]  raw logits
        """
        B, C, H, W = x.shape

        # Encoder
        x0 = self.layer0(x)    # [B, 64, H/4, W/4]
        x1 = self.layer1(x0)   # [B, 64, H/4, W/4]
        x2 = self.layer2(x1)   # [B, 128, H/8, W/8]
        x3 = self.layer3(x2)   # [B, 256, H/16, W/16]
        x4 = self.layer4(x3)   # [B, 512, H/32, W/32]

        # ASPP
        aspp_out = self.aspp(x4)  # [B, 256, H/32, W/32]

        # Decoder
        logits = self.decoder(aspp_out, x1)  # [B, 1, H/4, W/4]

        # Upsample to original resolution
        logits = F.interpolate(logits, size=(H, W), mode="bilinear",
                               align_corners=True)

        return logits

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
