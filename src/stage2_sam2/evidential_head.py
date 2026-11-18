"""
src/stage2_sam2/evidential_head.py
===================================
Lightweight evidential uncertainty head for SAM2 — Stage 2 of UGVF-SEM.

This module attaches a small CNN to the frozen SAM2 image encoder.
Instead of predicting probabilities directly, it predicts *evidence*
values that parameterise a Dirichlet distribution, following Evidential
Deep Learning (Sensoy et al., NeurIPS 2018).

Architecture
------------
  Input  : SAM2 encoder features  [B, 256, H/16, W/16]
           (e.g. 128×128 tile → [B, 256, 8, 8])
  Layers : Conv(256→128, 3×3) → BN → ReLU
           Conv(128→64,  3×3) → BN → ReLU
           Conv(64→K,    1×1)         ← K=2 for binary segmentation
  Output : evidence logits  [B, K, H/16, W/16]

From evidence logits the Dirichlet parameters are:
  α_k(x) = exp(logit_k(x)) + 1   ∈ (1, ∞)

The evidential head is the ONLY trainable part during Stage 2.
SAM2 weights remain completely frozen.

Why evidential rather than softmax?
-------------------------------------
Softmax probabilities conflate aleatoric and epistemic uncertainty.
The Dirichlet formulation separates them:
  - High evidence → confident prediction (low total uncertainty)
  - Low evidence  → model says "I don't know" (high uncertainty → route to U-Net)

This is the theoretical basis of the uncertainty-guided routing in UGVF-SEM.

References
----------
  Sensoy et al. (2018). Evidential Deep Learning to Quantify
    Classification Uncertainty. NeurIPS.
  Kaiser et al. (2025). UncertainSAM. ICML.

Usage
-----
    from src.stage2_sam2.evidential_head import EvidentialHead

    head = EvidentialHead(in_channels=256, n_classes=2)

    # During training: features from frozen SAM2 encoder
    features = sam2_encoder(image)          # [B, 256, H/16, W/16]
    alpha    = head(features)               # [B, 2, H/16, W/16]

    # Upsample alpha to full image resolution for routing
    alpha_full = head.upsample(alpha, target_size=(H, W))  # [B, 2, H, W]
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SAM2 Feature Dimensions (for reference)
# ─────────────────────────────────────────────────────────────────────────────
#
# SAM2 ViT-H (Hiera Large) image encoder produces feature maps at:
#   Primary output: [B, 256, H/16, W/16]
#
# For UGVF-SEM input sizes:
#   128×128 tile  → [B, 256, 8,  8 ]
#   256×256       → [B, 256, 16, 16]
#   1024×1024     → [B, 256, 64, 64]  (SAM2 native resolution)
#   2048×1404     → [B, 256, 128, 88] (full SEM image)
#
SAM2_FEATURE_CHANNELS = 256   # output channels from SAM2 ViT-H encoder


# ─────────────────────────────────────────────────────────────────────────────
# Evidence activation
# ─────────────────────────────────────────────────────────────────────────────

class EvidenceActivation(nn.Module):
    """
    Convert raw logits to non-negative evidence values.

    Three options:
      'exp'     : e_k = exp(x_k)       — unbounded, gradients can explode
      'softplus': e_k = log(1+exp(x_k)) — smooth, bounded gradient
      'relu'    : e_k = max(0, x_k)    — sparse, may produce zero evidence

    Default: 'softplus' — most numerically stable for SEM data.
    """

    def __init__(self, activation: str = "softplus") -> None:
        super().__init__()
        if activation == "exp":
            self.fn = torch.exp
        elif activation == "softplus":
            self.fn = F.softplus
        elif activation == "relu":
            self.fn = F.relu
        else:
            raise ValueError(
                f"Unknown evidence activation: '{activation}'. "
                "Choose 'exp', 'softplus', or 'relu'."
            )
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)

    def __repr__(self) -> str:
        return f"EvidenceActivation(activation='{self.activation}')"


# ─────────────────────────────────────────────────────────────────────────────
# Evidential Head
# ─────────────────────────────────────────────────────────────────────────────

class EvidentialHead(nn.Module):
    """
    Three-layer CNN evidential head for SAM2 feature maps.

    Attaches to the frozen SAM2 image encoder and produces Dirichlet
    distribution parameters α ∈ (1, ∞)^K for each spatial location.

    Parameters
    ----------
    in_channels   : SAM2 encoder output channels  (default 256 for ViT-H)
    n_classes     : number of segmentation classes (default 2: background/carbide)
    hidden_dims   : list of hidden layer sizes  (default [128, 64] — paper spec)
    evidence_act  : evidence activation  ('softplus', 'exp', 'relu')
    dropout_p     : dropout before final conv  (0 = disabled)
    use_bn        : use BatchNorm after conv layers  (default True)

    Input
    -----
    features : torch.Tensor  [B, in_channels, h, w]
               SAM2 encoder feature map (NOT the full-resolution image)

    Output
    ------
    alpha    : torch.Tensor  [B, n_classes, h, w]
               Dirichlet parameters  α_k = evidence_k + 1  ∈ (1, ∞)
               Use uncertainty.py to convert to uncertainty maps.

    Notes
    -----
    - All SAM2 parameters remain frozen. Only this head is trained.
    - The output is at SAM2 feature resolution (H/16 × W/16).
      Call upsample() to get full spatial resolution if needed.
    - Dirichlet parameters satisfy α_k > 1 by construction.

    Example
    -------
    >>> head = EvidentialHead(in_channels=256, n_classes=2)
    >>> features = torch.randn(4, 256, 8, 8)  # SAM2 features for 128x128 tiles
    >>> alpha = head(features)
    >>> print(alpha.shape)    # torch.Size([4, 2, 8, 8])
    >>> print(alpha.min())    # > 1.0 always
    """

    def __init__(
        self,
        in_channels:  int        = SAM2_FEATURE_CHANNELS,
        n_classes:    int        = 2,
        hidden_dims:  list       = None,
        evidence_act: str        = "softplus",
        dropout_p:    float      = 0.0,
        use_bn:       bool       = True,
    ) -> None:
        super().__init__()

        self.in_channels  = in_channels
        self.n_classes    = n_classes
        self.hidden_dims  = hidden_dims or [128, 64]

        # Build layers: [in_ch] → hidden_dims[0] → hidden_dims[1] → n_classes
        dims = [in_channels] + self.hidden_dims

        layers = []
        for i in range(len(dims) - 1):
            layers.append(
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=3, padding=1, bias=not use_bn)
            )
            if use_bn:
                layers.append(nn.BatchNorm2d(dims[i + 1]))
            layers.append(nn.ReLU(inplace=True))

        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))

        # Final 1×1 conv: hidden[-1] → n_classes  (evidence logits)
        layers.append(nn.Conv2d(dims[-1], n_classes, kernel_size=1))

        self.conv_layers     = nn.Sequential(*layers)
        self.evidence_act    = EvidenceActivation(evidence_act)

        # Weight initialisation
        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming init for conv layers, small weights for final layer."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Small init for the final layer to start near uniform Dirichlet
        final_conv = [m for m in self.modules() if isinstance(m, nn.Conv2d)][-1]
        nn.init.normal_(final_conv.weight, mean=0.0, std=0.01)
        if final_conv.bias is not None:
            nn.init.zeros_(final_conv.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: SAM2 features → Dirichlet parameters.

        Parameters
        ----------
        features : torch.Tensor  [B, in_channels, h, w]
                   SAM2 encoder feature map

        Returns
        -------
        alpha    : torch.Tensor  [B, n_classes, h, w]
                   Dirichlet parameters  α_k ∈ (1, ∞)
        """
        logits   = self.conv_layers(features)     # [B, K, h, w]
        evidence = self.evidence_act(logits)       # evidence_k ≥ 0
        alpha    = evidence + 1.0                  # α_k ≥ 1  (valid Dirichlet)
        return alpha

    def upsample(
        self,
        alpha: torch.Tensor,
        target_size: Tuple[int, int],
        mode: str = "bilinear",
    ) -> torch.Tensor:
        """
        Upsample Dirichlet parameters to full image resolution.

        Parameters
        ----------
        alpha       : [B, K, h, w]  Dirichlet parameters at feature resolution
        target_size : (H, W)  target spatial resolution  (e.g. 128, 128 for tiles)
        mode        : interpolation mode  ('bilinear' recommended for smooth UQ)

        Returns
        -------
        torch.Tensor  [B, K, H, W]  upsampled Dirichlet parameters

        Notes
        -----
        Bilinear upsampling on α values is valid because the Dirichlet
        concentration parameters are continuous and smoothly interpolable.
        """
        return F.interpolate(
            alpha,
            size=target_size,
            mode=mode,
            align_corners=(mode == "bilinear"),
        )

    def count_parameters(self) -> int:
        """Return number of trainable parameters in the head."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_config(self) -> Dict:
        """Return architecture configuration as a dict."""
        return {
            "in_channels"  : self.in_channels,
            "n_classes"    : self.n_classes,
            "hidden_dims"  : self.hidden_dims,
            "evidence_act" : self.evidence_act.activation,
            "n_params"     : self.count_parameters(),
        }

    def __repr__(self) -> str:
        c = self.get_config()
        return (
            f"EvidentialHead(\n"
            f"  {c['in_channels']} → {c['hidden_dims']} → {c['n_classes']}\n"
            f"  evidence_act = {c['evidence_act']}\n"
            f"  trainable    = {c['n_params']:,} parameters\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Weight persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_head(
    head:      EvidentialHead,
    save_path: str,
    epoch:     int           = 0,
    val_dice:  float         = 0.0,
    val_ece:   float         = 0.0,
) -> None:
    """
    Save evidential head weights and config to disk.

    Parameters
    ----------
    head      : trained EvidentialHead
    save_path : path to .pt file
    epoch     : training epoch at save time
    val_dice  : validation Dice at save time
    val_ece   : validation ECE at save time
    """
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "state_dict" : head.state_dict(),
        "config"     : head.get_config(),
        "epoch"      : epoch,
        "val_dice"   : val_dice,
        "val_ece"    : val_ece,
    }, path)
    log.info("EvidentialHead saved: %s  (epoch=%d  dice=%.4f  ece=%.4f)",
             path, epoch, val_dice, val_ece)


def load_head(
    save_path: str,
    device:    str = "cpu",
) -> EvidentialHead:
    """
    Load a saved EvidentialHead from disk.

    Reconstructs the architecture from the saved config, then loads weights.

    Parameters
    ----------
    save_path : path to .pt file saved by save_head()
    device    : torch device string

    Returns
    -------
    EvidentialHead ready for inference

    Example
    -------
    >>> head = load_head("experiments/checkpoints/evidential_head/best_head.pt")
    """
    try:
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
    except Exception:
        ckpt = torch.load(save_path, map_location=device)

    cfg  = ckpt.get("config", {})
    if cfg.get("arch") == "fpn":
        from src.stage2_sam2.fpn_head import FPNEvidentialHead
        head = FPNEvidentialHead(n_classes=cfg.get("n_classes", 2),
                                evidence_act=cfg.get("evidence_act", "softplus"))
        head.load_state_dict(ckpt["state_dict"])
        head = head.to(device)
        log.info("FPNEvidentialHead loaded from %s (epoch=%d dice=%.4f)",
                 save_path, ckpt.get("epoch", -1), ckpt.get("val_dice", float("nan")))
        return head
    head = EvidentialHead(
        in_channels  = cfg.get("in_channels", 256),
        n_classes    = cfg.get("n_classes", 2),
        hidden_dims  = cfg.get("hidden_dims", [128, 64]),
        evidence_act = cfg.get("evidence_act", "softplus"),
    )
    head.load_state_dict(ckpt["state_dict"])
    head = head.to(device)

    log.info(
        "EvidentialHead loaded from %s  (epoch=%d  dice=%.4f  ece=%.4f)",
        save_path,
        ckpt.get("epoch", -1),
        ckpt.get("val_dice", float("nan")),
        ckpt.get("val_ece",  float("nan")),
    )
    return head


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    import tempfile, shutil
    print("=" * 55)
    print("UGVF-SEM  EvidentialHead Smoke Test")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    # ── Default config (paper spec) ───────────────────────────────────────────
    print("\n── Default config  256→[128,64]→2 ──────────────────")
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    print(head)

    # Simulate SAM2 features for 128×128 tiles (8×8 feature maps)
    feats = torch.randn(4, 256, 8, 8).to(device)
    alpha = head(feats)

    assert alpha.shape == (4, 2, 8, 8),   f"Bad shape: {alpha.shape}"
    assert alpha.min() > 1.0,              f"α must be > 1, got min={alpha.min():.4f}"
    print(f"  Input  : {tuple(feats.shape)}")
    print(f"  Alpha  : {tuple(alpha.shape)}")
    print(f"  α range: [{alpha.min():.3f}, {alpha.max():.3f}]  (all > 1.0 ✓)")

    # ── Upsample to full tile resolution ─────────────────────────────────────
    print("\n── Upsample to 128×128 ─────────────────────────────")
    alpha_full = head.upsample(alpha, target_size=(128, 128))
    assert alpha_full.shape == (4, 2, 128, 128)
    assert alpha_full.min() > 1.0
    print(f"  Upsampled: {tuple(alpha_full.shape)}  ✓")

    # ── Whole SEM image (2048×1404 → 128×88 feature map) ─────────────────────
    print("\n── Full-resolution SEM image proxy ──────────────────")
    feats_full = torch.randn(1, 256, 88, 128).to(device)
    alpha_img  = head(feats_full)
    alpha_img_up = head.upsample(alpha_img, target_size=(1404, 2048))
    assert alpha_img_up.shape == (1, 2, 1404, 2048)
    print(f"  Feature map : {tuple(feats_full.shape)}")
    print(f"  Alpha       : {tuple(alpha_img.shape)}")
    print(f"  Upsampled   : {tuple(alpha_img_up.shape)}  ✓")

    # ── Evidence activation variants ─────────────────────────────────────────
    print("\n── Evidence activation variants ─────────────────────")
    for act in ["softplus", "exp", "relu"]:
        h   = EvidentialHead(in_channels=256, n_classes=2,
                             evidence_act=act).to(device)
        a   = h(feats)
        ok  = "✓" if a.min() > (1.0 if act != "relu" else 0.999) else "✗"
        print(f"  {act:10s} α min={a.min():.4f}  max={a.max():.4f}  {ok}")

    # ── Gradient flow (head must be trainable) ────────────────────────────────
    print("\n── Gradient flow ────────────────────────────────────")
    head.train()
    feats_g = torch.randn(2, 256, 8, 8, requires_grad=False).to(device)
    alpha_g = head(feats_g)
    loss    = (alpha_g - 1.0).pow(2).mean()   # dummy loss
    loss.backward()

    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients!"
    print(f"  Gradients computed for {len(grads)} parameter tensors  ✓")

    # ── Save / load round-trip ────────────────────────────────────────────────
    print("\n── Save / load round-trip ───────────────────────────")
    tmpdir  = Path(tempfile.mkdtemp())
    ckpt_path = tmpdir / "head.pt"

    save_head(head.eval(), str(ckpt_path), epoch=5, val_dice=0.92, val_ece=0.04)
    head2   = load_head(str(ckpt_path), device=device)

    feats_t = torch.randn(2, 256, 8, 8).to(device)
    with torch.no_grad():
        a1 = head.eval()(feats_t)
        a2 = head2(feats_t)

    assert torch.allclose(a1, a2, atol=1e-5), "Load mismatch!"
    print(f"  Saved and reloaded — outputs match  ✓")
    shutil.rmtree(tmpdir)

    # ── Parameter count ───────────────────────────────────────────────────────
    print("\n── Parameter counts ─────────────────────────────────")
    configs = [
        [128, 64],
        [64,  32],
        [256, 128, 64],
    ]
    for hd in configs:
        h = EvidentialHead(hidden_dims=hd)
        print(f"  hidden={hd}  →  {h.count_parameters():>8,} params")

    print("\n" + "=" * 55)
    print("ALL TESTS PASSED ✓")
    print("=" * 55)


if __name__ == "__main__":
    _smoke_test()
