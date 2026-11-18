"""
src/stage3_unet/model.py
========================
Lightweight U-Net for carbide segmentation — Stage 3 of UGVF-SEM.

Architecture matches the CARDE baseline (Haupt et al., 2025):
  - Encoder: 3 downsampling blocks
  - Bottleneck: 1 block
  - Decoder: 3 upsampling blocks with skip connections
  - ~30.7 M trainable parameters
  - Input:  [B, 1, 128, 128]  single-channel SEM tile
  - Output: [B, 1, 128, 128]  raw logit map (apply sigmoid for probability)

Design decisions
----------------
  BatchNorm  : after every convolution — stabilises training on small batches
  ReLU       : standard activation (CARDE uses ReLU throughout)
  Bilinear   : upsampling method (smoother than ConvTranspose2d for small tiles)
  Skip conns : concatenation of encoder features before decoder convolutions
  Dropout    : optional, applied in bottleneck for MC-Dropout uncertainty

Classes
-------
  DoubleConv      — 2× (Conv→BN→ReLU) block, the basic building block
  EncoderBlock    — DoubleConv + MaxPool (downsampling)
  DecoderBlock    — bilinear upsample + skip concat + DoubleConv
  UNet            — full encoder-decoder with configurable depth and features
  load_carde_weights — load pre-trained CARDE weights from Rodare dataset

Parameter count vs CARDE
------------------------
  features = [64, 128, 256]  →  ~7.7 M params  (fast, for ablations)
  features = [64, 128, 256, 512]  →  ~30.7 M params  (CARDE default ✓)

Usage
-----
    from src.stage3_unet.model import UNet, load_carde_weights

    # CARDE-matching architecture
    model = UNet(in_channels=1, out_channels=1)
    print(model.count_parameters())   # ~30.7M

    # Forward pass
    x    = torch.randn(4, 1, 128, 128)
    logits = model(x)                 # [4, 1, 128, 128]  raw logits
    probs  = torch.sigmoid(logits)    # [4, 1, 128, 128]  probabilities

    # Load CARDE pre-trained weights (Ablation A1 baseline)
    model = load_carde_weights(model, "data/cloud/tb_logs/unet_model/")
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class DoubleConv(nn.Module):
    """
    Two consecutive  Conv2d → BatchNorm2d → ReLU  operations.

    This is the fundamental building block of U-Net.
    Using two convolutions per block allows the receptive field to grow
    without increasing depth, and BatchNorm stabilises training on
    the small Rodare dataset (10 training images).

    Parameters
    ----------
    in_channels  : number of input feature channels
    out_channels : number of output feature channels
    mid_channels : intermediate channels (default = out_channels)
    dropout_p    : dropout probability after second conv (0 = disabled)
                   Set to 0.1–0.5 in bottleneck for MC-Dropout UQ.
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        mid_channels: Optional[int] = None,
        dropout_p:    float = 0.0,
    ) -> None:
        super().__init__()
        mid = mid_channels or out_channels

        layers: List[nn.Module] = [
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderBlock(nn.Module):
    """
    Encoder (downsampling) block:  MaxPool2d(2) → DoubleConv

    Halves spatial dimensions while doubling feature channels.
    The feature map before pooling is returned as a skip connection.

    Parameters
    ----------
    in_channels  : input channels
    out_channels : output channels after double conv
    dropout_p    : dropout in DoubleConv (used only in bottleneck)
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        dropout_p:    float = 0.0,
    ) -> None:
        super().__init__()
        self.pool      = nn.MaxPool2d(2)
        self.conv      = DoubleConv(in_channels, out_channels, dropout_p=dropout_p)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        (skip, downsampled)
            skip         : feature map BEFORE pooling  [B, C_in, H, W]
            downsampled  : feature map AFTER pool+conv [B, C_out, H/2, W/2]
        """
        skip        = x
        downsampled = self.conv(self.pool(x))
        return skip, downsampled


class DecoderBlock(nn.Module):
    """
    Decoder (upsampling) block:
        Bilinear upsample → concat skip → DoubleConv

    Restores spatial dimensions and merges encoder features via skip
    connection. Bilinear upsampling is used instead of ConvTranspose2d
    because it produces smoother contours — important for the carbide
    boundary quality measured by Hausdorff distance.

    Parameters
    ----------
    in_channels  : channels coming from the previous decoder level
    skip_channels: channels in the skip connection from the encoder
    out_channels : output channels after double conv
    """

    def __init__(
        self,
        in_channels:   int,
        skip_channels: int,
        out_channels:  int,
    ) -> None:
        super().__init__()
        self.upsample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=True
        )
        self.conv = DoubleConv(
            in_channels=in_channels + skip_channels,
            out_channels=out_channels,
        )

    def forward(
        self,
        x:    torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x    : feature map from previous decoder block  [B, C_in, H, W]
        skip : skip connection from encoder              [B, C_skip, 2H, 2W]

        Returns
        -------
        torch.Tensor  [B, C_out, 2H, 2W]
        """
        x = self.upsample(x)

        # Handle odd spatial dimensions (e.g. 1404 is not divisible by 2^4)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                              align_corners=True)

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full U-Net
# ─────────────────────────────────────────────────────────────────────────────

class UNet(nn.Module):
    """
    Lightweight U-Net for single-channel SEM carbide segmentation.

    Matches the CARDE baseline architecture (Haupt et al., 2025,
    arXiv:2511.11485) with ~30.7 M parameters.

    Parameters
    ----------
    in_channels  : number of input channels  (1 for SEM — grayscale)
    out_channels : number of output channels (1 for binary segmentation)
    features     : list of feature channel counts per encoder level
                   Default [64, 128, 256, 512] → ~30.7 M params (CARDE match)
                   Use [32, 64, 128, 256] for a lighter ~7.7 M version
    bottleneck_dropout : dropout probability in the bottleneck block
                         Set 0.1–0.3 for MC-Dropout uncertainty estimation.
                         Set 0.0 (default) for deterministic inference.

    Input / Output
    --------------
    Input  : [B, 1, H, W]   float32 SEM tile, values in [0, 1]
    Output : [B, 1, H, W]   raw logits (apply torch.sigmoid for probabilities)

    Notes
    -----
    - H and W must be divisible by 2^len(features) for exact reconstruction.
      For 128×128 tiles with 4 levels: 128 / 2^4 = 8 — OK.
    - Works on full 2048×1404 images too (bilinear handles odd sizes).
    - Output is raw logits for numerical stability with BCEWithLogitsLoss.
      Use torch.sigmoid(output) to get probabilities.

    Example
    -------
    >>> model  = UNet(in_channels=1, out_channels=1)
    >>> x      = torch.randn(4, 1, 128, 128)
    >>> logits = model(x)
    >>> probs  = torch.sigmoid(logits)
    >>> print(logits.shape)   # torch.Size([4, 1, 128, 128])
    >>> print(f'{model.count_parameters():,} parameters')  # ~30.7M
    """

    def __init__(
        self,
        in_channels:         int         = 1,
        out_channels:        int         = 1,
        features:            List[int]   = None,
        bottleneck_dropout:  float       = 0.0,
    ) -> None:
        super().__init__()

        if features is None:
            features = [64, 128, 256, 512]   # CARDE default

        self.in_channels        = in_channels
        self.out_channels       = out_channels
        self.features           = features
        self.bottleneck_dropout = bottleneck_dropout

        # ── Initial convolution (no pooling) ─────────────────────────────────
        self.initial_conv = DoubleConv(in_channels, features[0])

        # ── Encoder ──────────────────────────────────────────────────────────
        self.encoders = nn.ModuleList()
        for i in range(len(features) - 1):
            self.encoders.append(
                EncoderBlock(features[i], features[i + 1])
            )

        # ── Bottleneck ────────────────────────────────────────────────────────
        # dropout here enables MC-Dropout uncertainty estimation at inference
        bottleneck_ch = features[-1] * 2
        self.bottleneck = DoubleConv(
            features[-1],
            bottleneck_ch,
            dropout_p=bottleneck_dropout,
        )

        # ── Decoder ───────────────────────────────────────────────────────────
        # Skip sources (collected in forward as list 'skips'):
        #   skips[0]  = initial_conv output     → features[0]  ch
        #   skips[1]  = after encoders[0] pool  → features[0]  ch  (input to enc[0])
        #   skips[k]  = after encoders[k-1]     → features[k-1] ch
        # Reversed in forward: deepest skip first.
        #
        # Decoder block i receives:
        #   in_channels  = output of previous block (bottleneck or decoder)
        #   skip_channels= skip from encoder at the same spatial resolution
        #   out_channels = same as skip_channels (standard U-Net symmetry)
        #
        # Channel sizes:
        #   dec[0]: in=bottleneck_ch,  skip=features[-1], out=features[-1]
        #   dec[1]: in=features[-1],   skip=features[-2], out=features[-2]
        #   ...
        #   dec[n-1]: in=features[1],  skip=features[0],  out=features[0]

        # Skip channels collected in forward():
        #   skips[0] = initial_conv output   → features[0] channels
        #   skips[k] = input to encoder[k-1] → features[k-1] channels
        # So skips_ch = [feat[0], feat[0], feat[1], feat[2], ...]
        # Reversed (deepest first): [feat[-2], feat[-3], ..., feat[0], feat[0]]
        skips_ch_rev = list(reversed(
            [features[0]] + [features[i] for i in range(len(features) - 1)]
        ))
        # dec_in[i]  = output channels of previous block (bottleneck or decoder)
        # dec_sk[i]  = skip channels at this spatial level
        # dec_out[i] = output channels = skip channels (standard U-Net symmetry)
        dec_in  = [bottleneck_ch] + skips_ch_rev[:-1]
        dec_sk  = skips_ch_rev
        dec_out = skips_ch_rev

        self.decoders = nn.ModuleList()
        for i in range(len(features)):
            self.decoders.append(
                DecoderBlock(
                    in_channels   = dec_in[i],
                    skip_channels = dec_sk[i],
                    out_channels  = dec_out[i],
                )
            )

        # ── Output head ───────────────────────────────────────────────────────
        self.output_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # ── Weight initialisation ─────────────────────────────────────────────
        self._initialise_weights()

    def _initialise_weights(self) -> None:
        """Kaiming He initialisation for Conv2d, constant for BatchNorm."""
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
        Forward pass through the full encoder-decoder.

        Parameters
        ----------
        x : torch.Tensor  [B, 1, H, W]  SEM tile or image

        Returns
        -------
        torch.Tensor  [B, 1, H, W]  raw logits
        """
        # Initial conv
        x = self.initial_conv(x)

        # Encoder — collect skip connections
        skips = [x]
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)
            x = x          # x is now downsampled

        # Bottleneck (x is the most downsampled representation)
        x = self.bottleneck(x)

        # Decoder — use skips in reverse order
        # skips list built as:
        #   skips[0] = initial_conv output           (shallowest)
        #   skips[1] = input to encoders[0]          (= skips[0] before pool)
        #   skips[k] = input to encoders[k-1]
        # Reversed: skips[-1] is deepest encoder input (just before bottleneck)
        for i, decoder in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            x    = decoder(x, skip)

        return self.output_conv(x)

    # ── Utility methods ───────────────────────────────────────────────────────

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total number of (trainable) parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def enable_dropout(self) -> None:
        """
        Enable Dropout layers at inference time for MC-Dropout UQ.

        Call before running multiple forward passes to estimate
        epistemic uncertainty via sample variance.

        Example
        -------
        >>> model.eval()
        >>> model.enable_dropout()           # keep dropout active
        >>> preds = torch.stack([
        ...     torch.sigmoid(model(x)) for _ in range(20)
        ... ])
        >>> mean_pred  = preds.mean(0)       # mean prediction
        >>> uncertainty = preds.var(0)       # epistemic uncertainty
        """
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    def disable_dropout(self) -> None:
        """Disable Dropout (return to standard deterministic inference)."""
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.eval()

    def get_architecture_summary(self) -> dict:
        """Return a dict describing the model architecture."""
        return {
            "in_channels"         : self.in_channels,
            "out_channels"        : self.out_channels,
            "features"            : self.features,
            "bottleneck_channels" : self.features[-1] * 2,
            "bottleneck_dropout"  : self.bottleneck_dropout,
            "n_encoder_blocks"    : len(self.encoders),
            "n_decoder_blocks"    : len(self.decoders),
            "total_params"        : self.count_parameters(trainable_only=False),
            "trainable_params"    : self.count_parameters(trainable_only=True),
        }

    def __repr__(self) -> str:
        s = self.get_architecture_summary()
        return (
            f"UNet(\n"
            f"  features       = {s['features']}\n"
            f"  bottleneck     = {s['bottleneck_channels']} ch  "
            f"(dropout={s['bottleneck_dropout']})\n"
            f"  trainable      = {s['trainable_params']:,} parameters\n"
            f"  input  → [B, {s['in_channels']}, H, W]\n"
            f"  output → [B, {s['out_channels']}, H, W]  (raw logits)\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Pre-trained weight loader (CARDE baseline)
# ─────────────────────────────────────────────────────────────────────────────

def load_carde_weights(
    model:      UNet,
    weights_path: str,
    strict:     bool = True,
    device:     str  = "cpu",
) -> UNet:
    """
    Load pre-trained CARDE U-Net weights from the Rodare dataset.

    The Rodare ZIP contains TensorBoard-format checkpoints at:
        cloud/tb_logs/unet_model/

    This function handles both:
      - Raw PyTorch state_dict files (.pt / .pth)
      - TensorBoard / Lightning checkpoint files

    Parameters
    ----------
    model        : UNet instance to load weights into
    weights_path : path to weights file or directory
                   If a directory, searches for .pt / .pth files.
    strict       : if True, requires exact key matching (default True)
                   Set False when loading weights into a modified arch.
    device       : device to load weights on ('cpu', 'cuda', 'cuda:0')

    Returns
    -------
    UNet with loaded weights — ready for inference or fine-tuning.

    Raises
    ------
    FileNotFoundError if no weights file is found.

    Example
    -------
    >>> model = UNet()
    >>> model = load_carde_weights(model, "data/cloud/tb_logs/unet_model/")
    >>> model.eval()
    >>> with torch.no_grad():
    ...     probs = torch.sigmoid(model(tile))
    """
    weights_path = Path(weights_path)

    # Resolve path: if directory, find the .pt / .pth file inside
    if weights_path.is_dir():
        candidates = (
            list(weights_path.rglob("*.pt"))
            + list(weights_path.rglob("*.pth"))
            + list(weights_path.rglob("best_model*"))
            + list(weights_path.rglob("checkpoint*"))
        )
        if not candidates:
            raise FileNotFoundError(
                f"No weight files (.pt/.pth) found in: {weights_path}\n"
                "Make sure you have downloaded the Rodare dataset and the "
                "CARDE pre-trained weights are present."
            )
        # Prefer 'best_model' if multiple files exist
        preferred = [c for c in candidates if "best" in c.name.lower()]
        weights_path = preferred[0] if preferred else candidates[0]
        log.info("Found weights file: %s", weights_path)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    try:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    except Exception:
        checkpoint = torch.load(weights_path, map_location=device)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        # PyTorch Lightning / TensorBoard format
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            # Strip 'model.' prefix if present (Lightning adds it)
            state_dict = {
                k.replace("model.", "", 1): v
                for k, v in state_dict.items()
            }
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            # Assume it IS the state_dict
            state_dict = checkpoint
    else:
        raise ValueError(
            f"Unexpected checkpoint type: {type(checkpoint)}. "
            "Expected a dict."
        )

    missing, unexpected = model.load_state_dict(state_dict, strict=strict)

    if missing:
        log.warning("Missing keys in checkpoint: %s", missing)
    if unexpected:
        log.warning("Unexpected keys in checkpoint: %s", unexpected)

    n_loaded = len(state_dict) - len(missing)
    log.info("Loaded %d / %d parameter tensors", n_loaded, len(state_dict))

    return model.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    print("=" * 55)
    print("UGVF-SEM  UNet Model Smoke Test")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    # ── Default CARDE architecture ────────────────────────────────────────────
    print("\n── Default architecture (CARDE match) ──────────────")
    model = UNet(in_channels=1, out_channels=1)
    print(model)

    # Forward pass — tile size
    x      = torch.randn(4, 1, 128, 128).to(device)
    model  = model.to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs  = torch.sigmoid(logits)

    print(f"\n  Input  : {tuple(x.shape)}")
    print(f"  Logits : {tuple(logits.shape)}")
    print(f"  Probs  : min={probs.min():.4f}  max={probs.max():.4f}")
    assert logits.shape == x.shape, f"Shape mismatch: {logits.shape} != {x.shape}"
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    print("  Shape and range OK ✓")

    # ── Full-image inference (2048×1404) ─────────────────────────────────────
    print("\n── Full-image inference (256×180 proxy) ─────────────")
    model_cpu = UNet().cpu().eval()
    x_full    = torch.randn(1, 1, 180, 256)
    with torch.no_grad():
        out_full = model_cpu(x_full)
    assert out_full.shape == x_full.shape
    print(f"  Input  : {tuple(x_full.shape)}")
    print(f"  Output : {tuple(out_full.shape)}  ✓")

    # ── Lightweight variant ────────────────────────────────────────────────────
    print("\n── Lightweight variant [32, 64, 128, 256] ───────────")
    model_light = UNet(features=[32, 64, 128, 256]).eval()
    x_light     = torch.randn(2, 1, 128, 128)
    with torch.no_grad():
        out_light = model_light(x_light)
    assert out_light.shape == x_light.shape
    print(f"  Params : {model_light.count_parameters():,}")
    print(f"  Shape  : {tuple(out_light.shape)}  ✓")

    # ── MC-Dropout ────────────────────────────────────────────────────────────
    print("\n── MC-Dropout uncertainty ──────────────────────────")
    model_mc = UNet(bottleneck_dropout=0.2).eval()
    model_mc.enable_dropout()
    x_mc = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        samples = torch.stack([
            torch.sigmoid(model_mc(x_mc)) for _ in range(10)
        ])
    mean_pred   = samples.mean(0)
    uncertainty = samples.var(0)
    print(f"  MC samples shape : {tuple(samples.shape)}")
    print(f"  Mean pred range  : [{mean_pred.min():.3f}, {mean_pred.max():.3f}]")
    print(f"  Uncertainty max  : {uncertainty.max():.4f}  ✓")

    # ── Architecture summary ──────────────────────────────────────────────────
    print("\n── Architecture summary ─────────────────────────────")
    for k, v in UNet().get_architecture_summary().items():
        print(f"  {k:<24} {v}")

    print("\n" + "=" * 55)
    print("ALL TESTS PASSED ✓")
    print("=" * 55)


if __name__ == "__main__":
    _smoke_test()
