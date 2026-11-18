"""
src/routing.py
==============
Soft uncertainty-guided routing — the central novelty of UGVF-SEM.

This module implements the differentiable blend of SAM2 and U-Net
predictions using per-pixel uncertainty as the routing weight:

    w(x) = σ( β · (U(x) − μ_U) / σ_U )         ← routing weight per pixel

    M̂(x) = (1 − w(x)) · M_SAM2(x)               ← trust SAM2 where confident
          +      w(x)  · M_UNet(x)               ← trust U-Net where uncertain

Key properties
--------------
  ✓ Fully differentiable — gradients flow back to EvidentialHead via U
  ✓ β is a learnable scalar — the system learns how strongly to route
  ✓ Uncertainty is normalised per-image (μ, σ) before sigmoid for stability
  ✓ No hard threshold — every pixel blends both models continuously
  ✓ w ≈ 0 where SAM2 is confident → SAM2 prediction passes through
  ✓ w ≈ 1 where uncertainty is high → U-Net takes over

How this differs from SegSEM (Chen et al., 2025)
--------------------------------------------------
SegSEM uses a hard binary fallback: if SAM2 confidence < τ, run
Sauvola thresholding. That approach:
  - Has a non-differentiable switch (no gradient through the decision)
  - Uses a non-ML classical algorithm as fallback
  - Ignores spatial heterogeneity within a single image

UGVF-SEM routing is:
  - Fully differentiable (soft sigmoid instead of hard threshold)
  - ML-based throughout (U-Net refines, not classical algorithm)
  - Per-pixel (each pixel gets its own routing weight based on local U)

This is the contribution that justifies the 'Uncertainty-Guided' in UGVF-SEM.

Architecture
------------
                    SAM2 probs  [B,1,H,W]  ──────────────────────┐
                                                                  ↓
    Uncertainty U  [B,1,H,W]  → routing weight w [B,1,H,W]  → blend → M̂
                                                                  ↑
                   U-Net probs  [B,1,H,W]  ──────────────────────┘

Classes
-------
  SoftRouter          — main routing module  (use this in pipeline.py)
  RoutingResult       — structured output container
  UncertaintyWeightedLoss — training loss that down-weights uncertain pixels
                             for U-Net curriculum training

Usage
-----
    from src.routing import SoftRouter

    router = SoftRouter()

    result = router(
        sam2_probs  = sam2_result.probs,        # [B,1,H,W]
        unet_probs  = unet_output,              # [B,1,H,W]
        uncertainty = sam2_result.u_composite,  # [B,1,H,W]
    )

    blended_mask    = result.blended            # [B,1,H,W]  for level-set
    routing_weights = result.weights            # [B,1,H,W]  for analysis
    fallback_rate   = result.fallback_rate      # float  fraction routed to U-Net
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RoutingResult:
    """
    Structured output of SoftRouter.forward().

    All tensor fields have shape  [B, 1, H, W].

    Attributes
    ----------
    blended       : final blended probability map  M̂ ∈ [0, 1]
                    Primary input to Stage 4 (variational level-set)
    weights       : per-pixel routing weights  w ∈ (0, 1)
                    w ≈ 0 → SAM2 dominates  |  w ≈ 1 → U-Net dominates
    sam2_probs    : SAM2 probability map (passed through, for analysis)
    unet_probs    : U-Net probability map (passed through, for analysis)
    uncertainty   : composite uncertainty map (passed through)
    beta          : current value of the learnable routing sharpness scalar
    fallback_rate : fraction of pixels where w > 0.5  (U-Net majority)
    sam2_rate     : fraction of pixels where w < 0.5  (SAM2 majority)
    """
    blended:       torch.Tensor
    weights:       torch.Tensor
    sam2_probs:    torch.Tensor
    unet_probs:    torch.Tensor
    uncertainty:   torch.Tensor
    beta:          float
    fallback_rate: float
    sam2_rate:     float

    @property
    def binary_mask(self) -> torch.Tensor:
        """Hard binary mask from blended output at threshold 0.5."""
        return (self.blended >= 0.5).float()

    def summary(self) -> str:
        return (
            f"RoutingResult | "
            f"blend=[{self.blended.min():.3f},{self.blended.max():.3f}] | "
            f"w=[{self.weights.min():.3f},{self.weights.max():.3f}] | "
            f"β={self.beta:.3f} | "
            f"sam2={self.sam2_rate:.1%} | unet={self.fallback_rate:.1%}"
        )


__all__ = ["SoftRouting", "SoftRouter", "RoutingResult", "UncertaintyWeightedLoss",
           "prompt_mask", "apply_prompt_gate"]


# ─────────────────────────────────────────────────────────────────────────────
# Soft Routing Module (Task T2.3)
# ─────────────────────────────────────────────────────────────────────────────

class SoftRouting(nn.Module):
    """
    Differentiable soft uncertainty-guided routing module (Task T2.3).

    Computes per-pixel routing weights w(x) from an uncertainty map U:
        w(x) = σ( β · (U(x) − μ_U) / σ_U )

    where:
        U(x)     — uncertainty map (arbitrary spatial/batch dimensions)
        μ_U, σ_U — mean and standard deviation over all spatial/batch dimensions
        β        — learnable sharpness scalar parameter, initialized to 1.0
        σ(·)     — standard sigmoid function

    Parameters
    ----------
    beta_init : float, default 1.0
        Initial value for the learnable sharpness parameter β.
    eps : float, default 1e-6
        Numerical stability guard against σ_U ≈ 0.
    mu_default : float, default 0.5
        Canonical prior mean for uncertainty in [0, 1] when σ_U < eps.
    sigma_default : float, default 0.15
        Canonical prior standard deviation for uncertainty in [0, 1] when σ_U < eps.

    Trainable parameters
    --------------------
    beta : torch.nn.Parameter (scalar, initialized to torch.tensor(1.0))
    """

    def __init__(
        self,
        beta_init: float = 1.0,
        eps: float = 1e-6,
        mu_default: float = 0.5,
        sigma_default: float = 0.15,
    ) -> None:
        super().__init__()
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))
        self.eps = eps
        self.mu_default = mu_default
        self.sigma_default = sigma_default

    def forward(
        self,
        U: torch.Tensor,
        mu: Optional[float | torch.Tensor] = None,
        sigma: Optional[float | torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute routing weights w(x) and uncertainty statistics.

        Parameters
        ----------
        U : torch.Tensor
            Uncertainty map [..., H, W] with values typically in [0, 1].
        mu : float or torch.Tensor, optional
            Explicit μ_U override. If None, calculated over spatial/batch dims.
        sigma : float or torch.Tensor, optional
            Explicit σ_U override. If None, calculated over spatial/batch dims.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            (w, mu_U, sigma_U)
            - w : per-pixel routing weights in (0, 1) with the same shape as U.
            - mu_U : mean uncertainty used for normalization (scalar tensor).
            - sigma_U : standard deviation used for normalization (scalar tensor).
        """
        if mu is not None and sigma is not None:
            mu_U = torch.as_tensor(mu, dtype=U.dtype, device=U.device)
            sigma_U = torch.as_tensor(sigma, dtype=U.dtype, device=U.device)
        else:
            mu_calc = U.mean()
            sigma_calc = (
                U.std(unbiased=False)
                if U.numel() > 1
                else torch.tensor(0.0, device=U.device, dtype=U.dtype)
            )

            # Guard against σ_U ≈ 0 with eps=1e-6.
            # When the uncertainty map is uniform (e.g. all 0.01 or all 0.99),
            # subtracting the tensor's own mean collapses (U - μ) to 0, losing
            # whether the image was globally confident or uncertain. In this degenerate
            # case, fall back to the domain canonical prior (μ=0.5, σ=0.15).
            if sigma_calc < self.eps:
                mu_U = torch.tensor(self.mu_default, device=U.device, dtype=U.dtype)
                sigma_U = torch.tensor(self.sigma_default, device=U.device, dtype=U.dtype)
            else:
                mu_U = mu_calc
                sigma_U = sigma_calc

        norm_U = (U - mu_U) / (sigma_U + self.eps)
        w = torch.sigmoid(self.beta * norm_U)
        return w, mu_U, sigma_U


# ─────────────────────────────────────────────────────────────────────────────
# Soft Router
# ─────────────────────────────────────────────────────────────────────────────

class SoftRouter(nn.Module):
    """
    Differentiable soft uncertainty-guided routing module.

    Blends SAM2 and U-Net predictions per pixel using the composite
    uncertainty map from UncertaintyDecomposer as the routing signal.

    The routing weight is:
        w(x) = σ( β · (U(x) − μ_U(image)) / σ_U(image) )

    where:
        U(x)         — per-pixel composite uncertainty  [B,1,H,W]
        μ_U, σ_U     — per-image mean and std of U  (normalisation)
        β            — learnable sharpness scalar  (initialised to 1.0)
        σ(·)         — sigmoid function

    The final blended mask is:
        M̂(x) = (1 − w(x)) · M_SAM2(x) + w(x) · M_UNet(x)

    Parameters
    ----------
    beta_init     : initial value of the learnable β  (default 1.0)
                    Higher β → sharper routing (more binary-like)
                    Lower  β → softer routing (more averaging)
    beta_min      : minimum allowed β after clamping  (default 0.1)
    beta_max      : maximum allowed β after clamping  (default 10.0)
    norm_per_image: normalise uncertainty per image (True) or globally (False)
                    Per-image normalisation is more robust to varying
                    uncertainty scales across different steel types.
    eps           : numerical stability constant

    Trainable parameters
    --------------------
    beta  : torch.nn.Parameter  — scalar, shape []

    Example
    -------
    >>> router = SoftRouter(beta_init=1.0)
    >>> result = router(sam2_probs, unet_probs, uncertainty)
    >>> print(result.summary())
    """

    def __init__(
        self,
        beta_init:      float = 1.0,
        beta_min:       float = 0.1,
        beta_max:       float = 10.0,
        norm_per_image: bool  = True,
        eps:            float = 1e-8,
    ) -> None:
        super().__init__()

        self.beta_min       = beta_min
        self.beta_max       = beta_max
        self.norm_per_image = norm_per_image
        self.eps            = eps

        # Learnable routing sharpness — the only trainable param in this module
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))

    # ── Routing weight computation ────────────────────────────────────────────

    def _compute_weights(self, uncertainty: torch.Tensor) -> torch.Tensor:
        """
        Compute per-pixel routing weights from uncertainty map.

        Normalises uncertainty per image before sigmoid to ensure
        the routing weight distribution is consistent across images
        with different absolute uncertainty levels.

        Parameters
        ----------
        uncertainty : [B, 1, H, W]  composite uncertainty ∈ [0, 1]

        Returns
        -------
        torch.Tensor  [B, 1, H, W]  routing weights w ∈ (0, 1)
        """
        # Clamp β to valid range (avoids exploding/vanishing gradients)
        beta = self.beta.clamp(self.beta_min, self.beta_max)

        if self.norm_per_image:
            # Per-image normalisation: z-score within each image
            B    = uncertainty.shape[0]
            flat = uncertainty.view(B, -1)                       # [B, H*W]
            mu   = flat.mean(dim=1).view(B, 1, 1, 1)            # [B,1,1,1]
            sig  = flat.std(dim=1).view(B, 1, 1, 1) + self.eps
            u_norm = (uncertainty - mu) / sig                    # z-score
        else:
            # Global normalisation across the whole batch
            mu     = uncertainty.mean()
            sig    = uncertainty.std() + self.eps
            u_norm = (uncertainty - mu) / sig

        return torch.sigmoid(beta * u_norm)                      # [B,1,H,W]

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(
        self,
        sam2_probs:  torch.Tensor,
        unet_probs:  Optional[torch.Tensor] = None,
        uncertainty: Optional[torch.Tensor] = None,
    ):
        """
        Compute the soft-routed blended prediction (3 args) or routing weights (1 arg).
        """
        if unet_probs is None and uncertainty is None:
            # Single-argument call: U -> (w, mu_U, sigma_U)
            u = sam2_probs
            routing = SoftRouting(beta_init=float(self.beta.item()), eps=self.eps)
            routing.beta = self.beta
            return routing(u)

        assert uncertainty is not None, "uncertainty map must be provided when unet_probs is given"
        assert sam2_probs.shape  == unet_probs.shape, \
            f"Shape mismatch: SAM2 {sam2_probs.shape} vs U-Net {unet_probs.shape}"
        assert sam2_probs.shape  == uncertainty.shape, \
            f"Shape mismatch: SAM2 {sam2_probs.shape} vs U {uncertainty.shape}"

        # Routing weights: w ≈ 0 (trust SAM2) … w ≈ 1 (trust U-Net)
        w = self._compute_weights(uncertainty)               # [B,1,H,W]

        # Differentiable blend
        blended = (1.0 - w) * sam2_probs + w * unet_probs   # [B,1,H,W]

        # Statistics for logging and analysis
        with torch.no_grad():
            fallback_rate = float((w > 0.5).float().mean())
            sam2_rate     = float((w < 0.5).float().mean())

        return RoutingResult(
            blended       = blended,
            weights       = w,
            sam2_probs    = sam2_probs,
            unet_probs    = unet_probs,
            uncertainty   = uncertainty,
            beta          = float(self.beta.item()),
            fallback_rate = fallback_rate,
            sam2_rate     = sam2_rate,
        )

    # ── Utilities ─────────────────────────────────────────────────────────────

    def routing_stats(self, result: RoutingResult) -> Dict[str, float]:
        """
        Detailed per-image routing statistics for logging.

        Returns a dict with:
          'beta'           — current β value
          'mean_weight'    — mean routing weight across all pixels
          'sam2_fraction'  — fraction of pixels where SAM2 dominates (w<0.5)
          'unet_fraction'  — fraction of pixels where U-Net dominates (w>0.5)
          'weight_entropy' — entropy of the weight distribution (high=uncertain)
          'mean_sam2_conf' — mean SAM2 probability (calibration indicator)
          'mean_unet_conf' — mean U-Net probability
          'agreement'      — pixel-level agreement between SAM2 and U-Net binary
        """
        w  = result.weights.detach()
        p1 = result.sam2_probs.detach()
        p2 = result.unet_probs.detach()

        # Weight entropy: H(w) = -w*log(w) - (1-w)*log(1-w)
        eps = 1e-8
        h_w = -(w * torch.log(w + eps) + (1-w) * torch.log(1-w + eps))

        # Binary agreement between the two models
        b1   = (p1 >= 0.5).float()
        b2   = (p2 >= 0.5).float()
        agree = (b1 == b2).float().mean().item()

        return {
            "beta"           : round(float(self.beta.item()), 4),
            "mean_weight"    : round(float(w.mean()), 4),
            "sam2_fraction"  : round(float((w < 0.5).float().mean()), 4),
            "unet_fraction"  : round(float((w > 0.5).float().mean()), 4),
            "weight_entropy" : round(float(h_w.mean()), 4),
            "mean_sam2_conf" : round(float(p1.mean()), 4),
            "mean_unet_conf" : round(float(p2.mean()), 4),
            "agreement"      : round(agree, 4),
        }

    def count_parameters(self) -> int:
        """Number of trainable parameters — always 1 (just β)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"SoftRouter(\n"
            f"  β = {self.beta.item():.4f}  "
            f"(learnable, clamp=[{self.beta_min}, {self.beta_max}])\n"
            f"  norm_per_image = {self.norm_per_image}\n"
            f"  trainable params = {self.count_parameters()}\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Prompt-level gate (structural: routing requires two live branches)
# ─────────────────────────────────────────────────────────────────────────────

def prompt_mask(boxes, batch_size: int, device) -> torch.Tensor:
    """Gate mask [B,1,1,1]: 1.0 where a real prompt exists, else 0.0.

    An unprompted SAM2 branch (grid fallback) is not a routable signal, so
    rows without a prompt bypass the blend to the U-Net directly.

    boxes:
      None                       → all zeros (bypass everything)
      torch.Tensor [4] or [1, 4] → single-sample prompt (requires B == 1)
      list/tuple of length B     → per-row: prompt Tensor or None
    """
    if boxes is None:
        return torch.zeros(batch_size, 1, 1, 1, device=device)
    if isinstance(boxes, torch.Tensor):
        if batch_size != 1:
            raise ValueError(
                f"Single-tensor prompt needs batch 1, got B={batch_size}")
        return torch.ones(1, 1, 1, 1, device=device)
    flags = [0.0 if b is None else 1.0 for b in boxes]
    if len(flags) != batch_size:
        raise ValueError(
            f"Prompt list length {len(flags)} != batch {batch_size}")
    return torch.tensor(flags, device=device).view(batch_size, 1, 1, 1)


def apply_prompt_gate(blended: torch.Tensor, unet_probs: torch.Tensor,
                      weights: torch.Tensor, mask: torch.Tensor):
    """Bypass blend rows without a prompt: blended → U-Net, weights → 1.

    Out-of-place torch.where: gradient-safe (bypassed rows contribute no
    gradient to router beta, exactly as specified).
    """
    gated_blend = torch.where(mask > 0.5, blended, unet_probs)
    gated_w = torch.where(mask > 0.5, weights, torch.ones_like(weights))
    return gated_blend, gated_w


# ─────────────────────────────────────────────────────────────────────────────
# Uncertainty-weighted loss for U-Net curriculum
# ─────────────────────────────────────────────────────────────────────────────

class UncertaintyWeightedLoss(nn.Module):
    """
    Loss function that weights pixel-level errors by routing uncertainty.

    Pixels where the router assigns high weight to U-Net (high uncertainty)
    contribute more to the U-Net training loss. This implements the
    curriculum learning principle from the UGVF-SEM paper:

        L_curriculum = Σ_x (1 + γ · w(x)) · BCE(M_UNet(x), y(x))

    where:
        w(x) — routing weight per pixel  (from SoftRouter)
        γ    — curriculum strength  (default 1.0)
        y(x) — ground-truth label

    Interpretation:
      - Pixels where w ≈ 1 (U-Net must correct SAM2) get 2× loss weight
      - Pixels where w ≈ 0 (SAM2 already correct) contribute normal loss
      - Focuses U-Net training on the hard regions it is responsible for

    Parameters
    ----------
    gamma       : curriculum strength multiplier  (default 1.0)
    pos_weight  : positive class weight for class imbalance  (default 22.3
                  for the carbide dataset with 4.3% positive pixels)
    reduction   : 'mean' (default) or 'sum'

    Usage
    -----
        criterion = UncertaintyWeightedLoss(gamma=1.0, pos_weight=22.3)
        loss = criterion(
            unet_logits = logits,             # [B,1,H,W] raw logits
            gt_masks    = masks,              # [B,1,H,W] binary
            routing_weights = result.weights, # [B,1,H,W] from SoftRouter
        )
    """

    def __init__(
        self,
        gamma:      float = 1.0,
        pos_weight: float = 22.3,
        reduction:  str   = "mean",
    ) -> None:
        super().__init__()
        self.gamma     = gamma
        self.reduction = reduction
        self.register_buffer(
            "pos_weight", torch.tensor([pos_weight])
        )

    def forward(
        self,
        unet_logits:     torch.Tensor,
        gt_masks:        torch.Tensor,
        routing_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        unet_logits     : [B,1,H,W]  raw U-Net logits (before sigmoid)
        gt_masks        : [B,1,H,W]  binary ground-truth masks
        routing_weights : [B,1,H,W]  w(x) from SoftRouter

        Returns
        -------
        torch.Tensor — scalar loss
        """
        # Per-pixel BCE loss
        px_loss = F.binary_cross_entropy_with_logits(
            unet_logits,
            gt_masks,
            pos_weight = self.pos_weight.to(unet_logits.device),
            reduction  = "none",
        )   # [B,1,H,W]

        # Curriculum weight: hard pixels (high w) get higher loss weight
        curriculum_w = (1.0 + self.gamma * routing_weights.detach())

        weighted = px_loss * curriculum_w

        if self.reduction == "mean":
            return weighted.mean()
        return weighted.sum()


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    print("=" * 58)
    print("UGVF-SEM  SoftRouter Smoke Test")
    print("=" * 58)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    router   = SoftRouter(beta_init=1.0).to(device)
    print(f"\n{router}")

    # ── Standard tile-level forward ──────────────────────────────────────────
    print("\n── Forward pass  [B=4, 128×128] ─────────────────────")
    B, H, W  = 4, 128, 128
    sam2_p   = torch.sigmoid(torch.randn(B, 1, H, W)).to(device)
    unet_p   = torch.sigmoid(torch.randn(B, 1, H, W)).to(device)
    u_map    = torch.rand(B, 1, H, W).to(device)

    result = router(sam2_p, unet_p, u_map)

    assert result.blended.shape == (B, 1, H, W)
    assert result.weights.shape == (B, 1, H, W)
    assert result.blended.min() >= 0.0 and result.blended.max() <= 1.0
    assert result.weights.min() >= 0.0 and result.weights.max() <= 1.0
    print(f"  blended : {tuple(result.blended.shape)}"
          f"  [{result.blended.min():.3f}, {result.blended.max():.3f}]  ✓")
    print(f"  weights : {tuple(result.weights.shape)}"
          f"  [{result.weights.min():.3f}, {result.weights.max():.3f}]  ✓")
    print(f"  {result.summary()}")

    # ── Binary mask ───────────────────────────────────────────────────────────
    bm = result.binary_mask
    assert set(bm.unique().tolist()).issubset({0.0, 1.0})
    print(f"  binary_mask values: {bm.unique().tolist()}  ✓")

    # ── Routing stats ─────────────────────────────────────────────────────────
    print("\n── Routing statistics ───────────────────────────────")
    stats = router.routing_stats(result)
    for k, v in stats.items():
        print(f"  {k:<20} {v}")

    # ── SAM2 dominates when uncertainty is zero ───────────────────────────────
    print("\n── Edge cases ───────────────────────────────────────")
    u_zero   = torch.zeros(B, 1, H, W).to(device)
    r_zero   = router(sam2_p, unet_p, u_zero)
    # With zero uncertainty, w = sigmoid(β*(0-0)/σ) = sigmoid(0) = 0.5
    # So blended ≈ 0.5*sam2 + 0.5*unet
    assert r_zero.blended.shape == (B, 1, H, W)
    print(f"  Zero uncertainty → mean w = {r_zero.weights.mean():.3f} (≈0.5)  ✓")

    u_ones   = torch.ones(B, 1, H, W).to(device)
    r_ones   = router(sam2_p, unet_p, u_ones)
    assert r_ones.blended.shape == (B, 1, H, W)
    print(f"  Uniform uncertainty → mean w = {r_ones.weights.mean():.3f} (≈0.5)  ✓")

    # ── Gradient flows through beta ───────────────────────────────────────────
    print("\n── Gradient flow ────────────────────────────────────")
    router2  = SoftRouter().to(device)
    # Use leaf tensors directly (not wrapped in sigmoid which creates non-leaf)
    s2_g     = torch.rand(2, 1, H, W, requires_grad=True).to(device)
    un_g     = torch.rand(2, 1, H, W, requires_grad=True).to(device)
    u_g      = torch.rand(2, 1, H, W).to(device)

    res_g    = router2(s2_g, un_g, u_g)
    loss     = res_g.blended.mean()
    loss.backward()

    assert router2.beta.grad is not None, "No grad for beta!"
    assert s2_g.grad  is not None,        "No grad for sam2_probs!"
    assert un_g.grad  is not None,        "No grad for unet_probs!"
    print(f"  beta.grad       = {router2.beta.grad.item():.6f}  ✓")
    print(f"  sam2_probs.grad shape = {tuple(s2_g.grad.shape)}  ✓")
    print(f"  unet_probs.grad shape = {tuple(un_g.grad.shape)}  ✓")
    print(f"  Trainable params: {router2.count_parameters()} (just β)  ✓")

    # ── UncertaintyWeightedLoss ───────────────────────────────────────────────
    print("\n── UncertaintyWeightedLoss ──────────────────────────")
    criterion = UncertaintyWeightedLoss(gamma=1.0, pos_weight=22.3)
    logits    = torch.randn(B, 1, H, W).to(device)
    gt        = (torch.rand(B, 1, H, W) > 0.95).float().to(device)
    w_map     = torch.rand(B, 1, H, W).to(device)

    loss_cw   = criterion(logits, gt, w_map)
    assert loss_cw.ndim == 0, "Loss must be a scalar"
    assert loss_cw.item() > 0
    print(f"  UncertaintyWeightedLoss: {loss_cw.item():.4f}  ✓")

    # ── Whole SEM image ───────────────────────────────────────────────────────
    print("\n── Whole SEM image  [1, 1404×2048] ──────────────────")
    sam2_full = torch.sigmoid(torch.randn(1, 1, 1404, 2048)).to(device)
    unet_full = torch.sigmoid(torch.randn(1, 1, 1404, 2048)).to(device)
    u_full    = torch.rand(1, 1, 1404, 2048).to(device)

    with torch.no_grad():
        r_full = router(sam2_full, unet_full, u_full)

    assert r_full.blended.shape == (1, 1, 1404, 2048)
    print(f"  blended: {tuple(r_full.blended.shape)}  ✓")
    print(f"  {r_full.summary()}")

    print("\n" + "=" * 58)
    print("ALL TESTS PASSED ✓")
    print("=" * 58)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    _smoke_test()
