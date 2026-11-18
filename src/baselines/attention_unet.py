"""
src/baselines/attention_unet.py
===============================
Attention U-Net for SEM carbide segmentation (Oktay et al. 2018).

Architecture: standard U-Net with additive attention gates on skip connections.
The attention gate learns to suppress irrelevant encoder features and
emphasise semantically relevant regions before concatenation.

Parameters: ~23.5M (2ch input, features [64,128,256,512]).
Input:  [B, 2, 128, 128]  — SE2 + InLens channels
Output: [B, 1, 128, 128]  — raw logits

Usage
-----
    from src.baselines.attention_unet import AttentionUNet
    model = AttentionUNet(in_channels=2, out_channels=1)
    logits = model(torch.randn(2, 2, 128, 128))  # [2, 1, 128, 128]
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two consecutive Conv2d → BN → ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: Optional[int] = None):
        super().__init__()
        mid = mid_ch or out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """
    Additive attention gate (Oktay et al. 2018).

    Takes skip connection (encoder features) and gating signal (decoder features),
    outputs attention-weighted skip features.

    Parameters
    ----------
    skip_ch  : channels in skip connection (encoder)
    gate_ch  : channels in gating signal (decoder)
    inter_ch : intermediate channels (default: gate_ch // 2)
    """

    def __init__(self, skip_ch: int, gate_ch: int, inter_ch: Optional[int] = None):
        super().__init__()
        inter_ch = inter_ch or gate_ch // 2

        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        skip : encoder features  [B, skip_ch, H, W]
        gate : decoder features  [B, gate_ch, h, w]  (h <= H)

        Returns
        -------
        Attention-weighted skip  [B, skip_ch, H, W]
        """
        # Upsample gating signal to match skip spatial dims
        if gate.shape[2:] != skip.shape[2:]:
            gate = F.interpolate(gate, size=skip.shape[2:],
                                 mode="bilinear", align_corners=True)

        a = self.relu(self.W_skip(skip) + self.W_gate(gate))
        a = self.psi(a)  # [B, 1, H, W]

        return skip * a


class EncoderBlock(nn.Module):
    """MaxPool2d → DoubleConv (returns skip)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skip = x
        down = self.conv(self.pool(x))
        return skip, down


class DecoderBlock(nn.Module):
    """Bilinear upsample → attention-weighted skip concat → DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, gate_ch: int):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear",
                                    align_corners=True)
        self.attn_gate = AttentionGate(skip_ch, gate_ch)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                              align_corners=True)
        skip = self.attn_gate(skip, x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full Attention U-Net
# ─────────────────────────────────────────────────────────────────────────────

class AttentionUNet(nn.Module):
    """
    Attention U-Net for 2-channel SEM carbide segmentation.

    Same channel progression as the standard U-Net baseline but with
    attention gates on every skip connection.

    Parameters
    ----------
    in_channels  : input channels (2 for SE2+InLens)
    out_channels : output channels (1 for binary segmentation)
    features     : channel counts per encoder level

    Input / Output
    --------------
    Input  : [B, 2, 128, 128]
    Output : [B, 1, 128, 128]  raw logits
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        features: List[int] = None,
    ) -> None:
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features

        # Initial conv
        self.initial = DoubleConv(in_channels, features[0])

        # Encoder
        self.encoders = nn.ModuleList()
        for i in range(len(features) - 1):
            self.encoders.append(EncoderBlock(features[i], features[i + 1]))

        # Bottleneck
        bn_ch = features[-1] * 2
        self.bottleneck = DoubleConv(features[-1], bn_ch)

        # Decoder with attention gates
        # Skip channel progression (matches standard U-Net):
        #   skips = [features[0], features[0], features[1], ..., features[-2]]
        #   reversed: [features[-2], features[-3], ..., features[0], features[0]]
        skips_ch_rev = list(reversed(
            [features[0]] + [features[i] for i in range(len(features) - 1)]
        ))
        # For [64,128,256,512]: skips_ch_rev = [256, 128, 64, 64]
        dec_in_ch = [bn_ch] + skips_ch_rev[:-1]
        # dec_in_ch = [1024, 256, 128, 64]

        self.decoders = nn.ModuleList()
        for i in range(len(features)):
            skip_ch = skips_ch_rev[i]
            in_ch = dec_in_ch[i]
            gate_ch = in_ch  # gating signal from upsampled decoder features
            out_ch = skip_ch
            self.decoders.append(DecoderBlock(in_ch, skip_ch, out_ch, gate_ch))

        # Output
        self.output_conv = nn.Conv2d(features[0], out_channels, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [B, 2, H, W]

        Returns
        -------
        [B, 1, H, W]  raw logits
        """
        x = self.initial(x)

        skips = [x]
        for enc in self.encoders:
            skip, x = enc(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for i, dec in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            x = dec(x, skip)

        return self.output_conv(x)

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
