"""
src/stage2_sam2/uncertainty.py
==============================
Uncertainty decomposition from Dirichlet parameters for UGVF-SEM.

Takes the alpha output of EvidentialHead and produces four uncertainty maps:

  ┌────────────────────────────────────────────────────────────────┐
  │  Uncertainty type    │  Physical meaning for SEM carbides      │
  ├────────────────────────────────────────────────────────────────┤
  │  Aleatoric  U_al     │  Inherent image noise, low contrast,    │
  │                      │  blurred boundaries — irreducible       │
  │  Epistemic  U_ep     │  Lack of model knowledge for novel      │
  │                      │  carbide shapes or unseen steel types   │
  │  Task       U_task   │  Ambiguity in boundary definition,      │
  │  (vacuity)           │  missing evidence — guides U-Net routing│
  │  Composite  U        │  Weighted combination used for soft     │
  │                      │  routing weight w(x) in routing.py      │
  └────────────────────────────────────────────────────────────────┘

Mathematical formulation
------------------------
Given Dirichlet parameters α = [α_1, …, α_K]  (K=2 for binary segmentation):

  S(x)     = Σ_k α_k(x)                        ← total evidence

  p_k(x)   = α_k(x) / S(x)                    ← expected class probability

  U_al(x)  = -Σ_k p_k log(p_k)                ← entropy of expected probs
                                                  (aleatoric — data noise)

  U_ep(x)  = Σ_k (ψ(S+1) - ψ(α_k+1)) · p_k  ← expected entropy under Dir
                                                  (epistemic — model ignorance)

  U_task(x)= K / S(x)  ∈ (0, K]               ← vacuity — missing evidence
                                                  (task — prompt ambiguity)

  U(x) = w_al·U_al + w_ep·U_ep + w_task·(U_task/K)  ← composite, in [0,1]

This formulation follows Kaiser et al. (2025) UncertainSAM (ICML),
which shows the Bayesian entropy decomposition jointly respects all
three uncertainty sources.

How composite uncertainty is used in routing.py
------------------------------------------------
  w(x) = σ(β · (U(x) − μ_U) / σ_U)       ← soft routing weight per pixel
  M̂(x) = (1 − w(x)) · M_SAM2(x) + w(x) · M_UNet(x)

High uncertainty → w ≈ 1 → U-Net output dominates (harder regions)
Low uncertainty  → w ≈ 0 → SAM2 output trusted  (confident regions)

Classes / Functions
-------------------
  UncertaintyDecomposer   — main class, holds weights, fully differentiable
  dirichlet_to_probs()    — α → expected probability map  [free function]
  dirichlet_to_uncertainty() — α → composite uncertainty  [free function]
  uncertainty_to_errors() — predicted probs + GT → binary error map (for AUROC)

References
----------
  Kaiser et al. (2025). UncertainSAM: Fast and Efficient Uncertainty
    Quantification of the Segment Anything Model. ICML.
  Sensoy et al. (2018). Evidential Deep Learning. NeurIPS.
  Der Kiureghian & Ditlevsen (2009). Aleatory or epistemic? Struct. Saf.

Usage
-----
    from src.stage2_sam2.evidential_head import EvidentialHead
    from src.stage2_sam2.uncertainty import UncertaintyDecomposer

    head       = EvidentialHead()
    decomposer = UncertaintyDecomposer()

    alpha        = head(sam2_features)          # [B, 2, h, w]
    alpha_full   = head.upsample(alpha, (H, W)) # [B, 2, H, W]

    result       = decomposer(alpha_full)
    # result.probs       : [B, 1, H, W]  carbide probability
    # result.u_composite : [B, 1, H, W]  routing uncertainty  ∈ [0, 1]
    # result.u_aleatoric : [B, 1, H, W]
    # result.u_epistemic : [B, 1, H, W]
    # result.u_task      : [B, 1, H, W]
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class UncertaintyResult:
    """
    Container for all uncertainty maps produced by UncertaintyDecomposer.

    All tensors have shape  [B, 1, H, W]  and values in [0, 1]
    (except u_task which is in [0, K] before normalisation,
    and S which is in (K, ∞)).

    Attributes
    ----------
    probs       : expected carbide probability  = α_carbide / S
    u_aleatoric : entropy of expected distribution  (irreducible noise)
    u_epistemic : expected entropy under Dirichlet  (model ignorance)
    u_task      : vacuity = K/S  (missing evidence)
    u_composite : weighted combination used for routing  ∈ [0, 1]
    alpha       : Dirichlet parameters  [B, K, H, W]  (for loss computation)
    S           : total evidence  [B, 1, H, W]
    """
    probs:       torch.Tensor
    u_aleatoric: torch.Tensor
    u_epistemic: torch.Tensor
    u_task:      torch.Tensor
    u_composite: torch.Tensor
    alpha:       torch.Tensor
    S:           torch.Tensor

    def to(self, device) -> "UncertaintyResult":
        """Move all tensors to device."""
        return UncertaintyResult(
            probs       = self.probs.to(device),
            u_aleatoric = self.u_aleatoric.to(device),
            u_epistemic = self.u_epistemic.to(device),
            u_task      = self.u_task.to(device),
            u_composite = self.u_composite.to(device),
            alpha       = self.alpha.to(device),
            S           = self.S.to(device),
        )

    def summary(self) -> str:
        """One-line summary of uncertainty statistics."""
        return (
            f"UncertaintyResult | "
            f"p_carbide=[{self.probs.min():.3f},{self.probs.max():.3f}] | "
            f"U_al=[{self.u_aleatoric.min():.3f},{self.u_aleatoric.max():.3f}] | "
            f"U_ep=[{self.u_epistemic.min():.3f},{self.u_epistemic.max():.3f}] | "
            f"U_task=[{self.u_task.min():.3f},{self.u_task.max():.3f}] | "
            f"U=[{self.u_composite.min():.3f},{self.u_composite.max():.3f}]"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Free-function helpers (used outside the class)
# ─────────────────────────────────────────────────────────────────────────────

def dirichlet_to_probs(
    alpha:        torch.Tensor,
    carbide_idx:  int = 1,
) -> torch.Tensor:
    """
    Convert Dirichlet parameters to expected carbide probability map.

    Parameters
    ----------
    alpha       : [B, K, H, W]  Dirichlet params  (all > 1)
    carbide_idx : class index for carbide  (default 1, background=0)

    Returns
    -------
    torch.Tensor  [B, 1, H, W]  carbide probability in (0, 1)
    """
    S = alpha.sum(dim=1, keepdim=True)                    # [B,1,H,W]
    return (alpha[:, carbide_idx:carbide_idx+1, :, :] / S)


def dirichlet_to_uncertainty(
    alpha:       torch.Tensor,
    w_al:        float = 0.33,
    w_ep:        float = 0.33,
    w_task:      float = 0.34,
    normalise:   bool  = True,
) -> torch.Tensor:
    """
    Compute composite uncertainty from Dirichlet parameters.

    Quick single-call version — returns only the composite map.
    For all components, use UncertaintyDecomposer.

    Parameters
    ----------
    alpha     : [B, K, H, W]  Dirichlet parameters  (α_k > 1)
    w_al      : weight for aleatoric component
    w_ep      : weight for epistemic component
    w_task    : weight for task/vacuity component  (w_al+w_ep+w_task should = 1)
    normalise : if True, min-max normalise per image to [0, 1]

    Returns
    -------
    torch.Tensor  [B, 1, H, W]  composite uncertainty
    """
    K   = alpha.shape[1]
    S   = alpha.sum(dim=1, keepdim=True)
    p   = alpha / S

    # Aleatoric: entropy of expected probs
    u_al = -(p * torch.log(p + 1e-8)).sum(dim=1, keepdim=True)

    # Epistemic: expected entropy under Dirichlet via digamma
    digamma_S  = torch.digamma(S + 1)
    digamma_ak = torch.digamma(alpha + 1)
    u_ep = ((digamma_S - digamma_ak) * p).sum(dim=1, keepdim=True)
    u_ep = u_ep.clamp(min=0.0)

    # Task: vacuity (normalised to [0,1])
    u_task = (K / S) / K       # in (0, 1]

    # Composite
    u = w_al * u_al + w_ep * u_ep + w_task * u_task

    if normalise:
        B   = u.shape[0]
        flat = u.view(B, -1)
        u_min = flat.min(dim=1)[0].view(B, 1, 1, 1)
        u_max = flat.max(dim=1)[0].view(B, 1, 1, 1)
        u = (u - u_min) / (u_max - u_min + 1e-8)

    return u


def uncertainty_to_errors(
    probs:     torch.Tensor,
    gt_masks:  torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """
    Build a binary error map:  1 where model is wrong, 0 where correct.

    Used to compute AUROC for uncertainty-based failure detection.

    Parameters
    ----------
    probs     : [B, 1, H, W]  predicted carbide probabilities
    gt_masks  : [B, 1, H, W]  ground-truth binary masks
    threshold : binarisation threshold

    Returns
    -------
    torch.Tensor  [B, 1, H, W]  float32  {0.0, 1.0}

    Example
    -------
    >>> errors = uncertainty_to_errors(probs, masks)
    >>> auroc  = metrics.auroc_uncertainty(u_composite, errors)
    """
    pred_binary = (probs >= threshold).float()
    return (pred_binary != gt_masks.float()).float()


# ─────────────────────────────────────────────────────────────────────────────
# Main decomposer class
# ─────────────────────────────────────────────────────────────────────────────

class UncertaintyDecomposer(nn.Module):
    """
    Full uncertainty decomposition from Dirichlet parameters.

    Converts EvidentialHead output (alpha) into all four uncertainty
    components plus the carbide probability map.

    The composite uncertainty drives the soft routing weight in routing.py:
        w(x) = σ(β · (U(x) − μ_U) / σ_U)

    Parameters
    ----------
    n_classes   : number of segmentation classes  (2 for binary)
    carbide_idx : class index for carbide predictions  (default 1)
    w_aleatoric : weight for aleatoric component in composite  (default 0.33)
    w_epistemic : weight for epistemic component in composite  (default 0.33)
    w_task      : weight for task/vacuity component           (default 0.34)
    normalise   : normalise composite uncertainty per image to [0, 1]
    eps         : small constant for numerical stability

    All forward() outputs are differentiable — gradients flow back through
    alpha to the evidential head during training.

    Example
    -------
    >>> decomposer = UncertaintyDecomposer()
    >>> result     = decomposer(alpha)           # alpha: [B,2,H,W]
    >>> probs      = result.probs                # [B,1,H,W]  carbide prob
    >>> u          = result.u_composite          # [B,1,H,W]  routing signal
    """

    def __init__(
        self,
        n_classes:   int   = 2,
        carbide_idx: int   = 1,
        w_aleatoric: float = 0.33,
        w_epistemic: float = 0.33,
        w_task:      float = 0.34,
        normalise:   bool  = True,
        eps:         float = 1e-8,
        calibration_mode: str = "legacy",
    ) -> None:
        super().__init__()

        assert abs(w_aleatoric + w_epistemic + w_task - 1.0) < 1e-4, \
            (f"Uncertainty weights must sum to 1.0, "
             f"got {w_aleatoric + w_epistemic + w_task:.4f}")
        assert calibration_mode in ("legacy", "absolute"), \
            f"calibration_mode must be 'legacy' or 'absolute', got {calibration_mode}"

        self.n_classes   = n_classes
        self.carbide_idx = carbide_idx
        self.w_aleatoric = w_aleatoric
        self.w_epistemic = w_epistemic
        self.w_task      = w_task
        self.normalise   = normalise
        self.eps         = eps
        self.calibration_mode = calibration_mode

    # ── Core uncertainty components ──────────────────────────────────────────

    def _aleatoric(
        self, p: torch.Tensor
    ) -> torch.Tensor:
        """
        Aleatoric uncertainty: entropy of the expected distribution.

        U_al = H[E_Dir[p]] = -Σ_k p_k · log(p_k)

        This captures irreducible data uncertainty — noise inherent in
        SEM acquisition (shot noise, charging artifacts, focus blur).
        High U_al at carbide boundaries with noisy edges.

        Parameters
        ----------
        p : [B, K, H, W]  expected class probabilities  (= α / S)

        Returns
        -------
        torch.Tensor  [B, 1, H, W]  aleatoric uncertainty
        """
        entropy = -(p * torch.log(p + self.eps)).sum(dim=1, keepdim=True)
        return entropy   # in [0, log(K)]

    def _epistemic(
        self, alpha: torch.Tensor, S: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        """
        Epistemic uncertainty: expected entropy under the Dirichlet.

        U_ep = E_Dir[H[p]] = Σ_k (ψ(S+1) - ψ(α_k+1)) · p_k

        This captures reducible model uncertainty — high for carbide
        morphologies unseen during training (new steel types, processing
        conditions not in the 10 training images).

        Parameters
        ----------
        alpha : [B, K, H, W]  Dirichlet parameters
        S     : [B, 1, H, W]  total evidence = Σ_k α_k
        p     : [B, K, H, W]  expected class probabilities

        Returns
        -------
        torch.Tensor  [B, 1, H, W]  epistemic uncertainty  ≥ 0
        """
        digamma_S  = torch.digamma(S + 1)           # [B, 1, H, W]
        digamma_ak = torch.digamma(alpha + 1)        # [B, K, H, W]
        u_ep = ((digamma_S - digamma_ak) * p).sum(dim=1, keepdim=True)
        return u_ep.clamp(min=0.0)

    def _task(
        self, S: torch.Tensor
    ) -> torch.Tensor:
        """
        Task uncertainty (vacuity): normalised inverse of total evidence.

        U_task = K / S  ∈ (0, 1]  after dividing by K

        Captures ambiguity in the segmentation task itself — when the
        model has seen little evidence for either class, vacuity is high.
        This is the dominant signal for routing to U-Net on first pass.

        Parameters
        ----------
        S : [B, 1, H, W]  total evidence

        Returns
        -------
        torch.Tensor  [B, 1, H, W]  task uncertainty in (0, 1]
        """
        return (self.n_classes / (S + self.eps)) / self.n_classes   # normalised to (0,1]

    def _composite(
        self,
        u_al:  torch.Tensor,
        u_ep:  torch.Tensor,
        u_task: torch.Tensor,
    ) -> torch.Tensor:
        """
        Weighted composite uncertainty for soft routing.

        legacy   : U = w_al·norm(U_al) + w_ep·norm(U_ep) + w_task·norm(U_task),
                   then optional final per-image norm (historical behaviour,
                   relative not absolute — default for backward compat).
        absolute : scale by theoretical maxima (al/logK, ep clamped [0,1],
                   task already [0,1]), weighted sum, NO per-component
                   per-image norm — preserves absolute calibration (P4 fix).
                   Final norm applied only if normalise=True.
        """
        # Normalise each component to [0, 1] independently
        def _norm01(t: torch.Tensor) -> torch.Tensor:
            B    = t.shape[0]
            flat = t.view(B, -1)
            mn   = flat.min(dim=1)[0].view(B, 1, 1, 1)
            mx   = flat.max(dim=1)[0].view(B, 1, 1, 1)
            return (t - mn) / (mx - mn + self.eps)

        if getattr(self, "calibration_mode", "legacy") == "absolute":
            import math as _math
            logk = _math.log(max(int(self.n_classes), 2))
            u_al_n = (u_al / (logk + self.eps)).clamp(0.0, 1.0)
            u_ep_n = u_ep.clamp(0.0, 1.0)
            u_task_n = u_task.clamp(0.0, 1.0)
            u = (self.w_aleatoric * u_al_n
                 + self.w_epistemic * u_ep_n
                 + self.w_task * u_task_n).clamp(0.0, 1.0)
            if self.normalise:
                return u  # already absolute in [0,1]; no re-norm
            return u

        u_al_n  = _norm01(u_al)
        u_ep_n  = _norm01(u_ep)
        u_task_n = _norm01(u_task)

        u = (self.w_aleatoric * u_al_n
             + self.w_epistemic * u_ep_n
             + self.w_task      * u_task_n)

        if self.normalise:
            u = _norm01(u)

        return u

    # ── Main forward ─────────────────────────────────────────────────────────

    def forward(self, alpha: torch.Tensor) -> UncertaintyResult:
        """
        Decompose Dirichlet parameters into full uncertainty maps.

        Parameters
        ----------
        alpha : torch.Tensor  [B, K, H, W]
                Dirichlet parameters from EvidentialHead.forward()
                Must have α_k > 1 everywhere (enforced by EvidentialHead).

        Returns
        -------
        UncertaintyResult  — dataclass with all maps as [B, 1, H, W] tensors

        Example
        -------
        >>> result = decomposer(alpha)
        >>> print(result.summary())
        """
        S    = alpha.sum(dim=1, keepdim=True)    # [B, 1, H, W]
        p    = alpha / S                          # [B, K, H, W]

        # Expected carbide probability
        probs = p[:, self.carbide_idx:self.carbide_idx+1, :, :]  # [B,1,H,W]

        # Three uncertainty components
        u_al   = self._aleatoric(p)
        u_ep   = self._epistemic(alpha, S, p)
        u_task = self._task(S)

        # Composite uncertainty for routing
        u_comp = self._composite(u_al, u_ep, u_task)

        return UncertaintyResult(
            probs       = probs,
            u_aleatoric = u_al,
            u_epistemic = u_ep,
            u_task      = u_task,
            u_composite = u_comp,
            alpha       = alpha,
            S           = S,
        )

    # ── Threshold helper ─────────────────────────────────────────────────────

    def high_uncertainty_mask(
        self,
        result:    UncertaintyResult,
        percentile: float = 75.0,
    ) -> torch.Tensor:
        """
        Binary mask of high-uncertainty regions.

        Pixels above the *percentile* threshold of the composite
        uncertainty map are flagged as uncertain.  These are the pixels
        that will be strongly weighted toward U-Net output in routing.py.

        Parameters
        ----------
        result     : UncertaintyResult from forward()
        percentile : threshold percentile  (default 75 — top 25% most uncertain)

        Returns
        -------
        torch.Tensor  [B, 1, H, W]  bool  True = high uncertainty

        Example
        -------
        >>> mask = decomposer.high_uncertainty_mask(result, percentile=75)
        >>> fraction = mask.float().mean().item()
        >>> print(f"{fraction*100:.1f}% pixels routed to U-Net")
        """
        u     = result.u_composite                    # [B, 1, H, W]
        B     = u.shape[0]
        flat  = u.view(B, -1)
        thres = torch.quantile(flat, percentile / 100.0, dim=1)  # [B]
        thres = thres.view(B, 1, 1, 1)
        return u >= thres

    # ── Statistics ───────────────────────────────────────────────────────────

    def uncertainty_stats(
        self, result: UncertaintyResult
    ) -> dict:
        """
        Compute per-batch statistics of uncertainty maps.

        Useful for logging during training and for the paper results table.

        Returns
        -------
        dict with keys:
          'u_composite_mean', 'u_composite_std'
          'u_aleatoric_mean', 'u_epistemic_mean', 'u_task_mean'
          'high_unc_fraction' — fraction of pixels with U > 0.5
          'mean_evidence'     — mean total evidence S
        """
        def _ms(t):
            return float(t.detach().mean()), float(t.detach().std())

        u_mean, u_std = _ms(result.u_composite)
        high_frac     = (result.u_composite > 0.5).float().mean().item()

        return {
            "u_composite_mean" : round(u_mean, 4),
            "u_composite_std"  : round(u_std,  4),
            "u_aleatoric_mean" : round(float(result.u_aleatoric.mean()), 4),
            "u_epistemic_mean" : round(float(result.u_epistemic.mean()), 4),
            "u_task_mean"      : round(float(result.u_task.mean()), 4),
            "high_unc_fraction": round(high_frac, 4),
            "mean_evidence"    : round(float(result.S.mean()), 4),
        }

    def __repr__(self) -> str:
        return (
            f"UncertaintyDecomposer(\n"
            f"  weights = al={self.w_aleatoric}  ep={self.w_epistemic}  "
            f"task={self.w_task}\n"
            f"  normalise = {self.normalise}\n"
            f"  carbide_idx = {self.carbide_idx}\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Temperature scaling for U (domain-shift calibration)
# ─────────────────────────────────────────────────────────────────────────────

def apply_temperature(u: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Rescale uncertainty sharpness: U' = sigmoid(logit(U) / T).

    T = 1.0 is the identity (default, no behavior change). T < 1 sharpens
    (pushes confident/uncertain apart — compensates S-inflation on shifted
    domains); T > 1 softens. Output stays in [0, 1]. Fit T with
    fit_temperature() on held-out tiles; never on the eval set.
    """
    import torch.nn.functional as _F
    if float(temperature) == 1.0:
        return u
    eps = 1e-6
    uc = u.clamp(eps, 1.0 - eps)
    logit = torch.log(uc) - torch.log1p(-uc)
    return torch.sigmoid(logit / float(temperature))


def fit_temperature(u_list, err_list, grid=None) -> float:
    """Grid-search T minimizing ECE of U-as-P(error) on held-out tiles.

    u_list/err_list: iterables of same-shape float arrays in [0,1] / {0,1}.
    Returns best T (ties -> closest to 1.0). Pure numpy, no training.
    """
    import numpy as _np
    from src.utils.metrics import expected_calibration_error as _ece
    if grid is None:
        grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    u_all = _np.concatenate([_np.asarray(u, dtype=_np.float64).ravel()
                             for u in u_list])
    e_all = _np.concatenate([_np.asarray(e, dtype=_np.float64).ravel()
                             for e in err_list])
    best_t, best_ece = 1.0, _ece(_np.clip(u_all, 0.0, 1.0), e_all)
    for t in grid:
        if t == 1.0:
            continue
        lo = _np.clip(u_all, 1e-6, 1 - 1e-6)
        cal = 1.0 / (1.0 + _np.exp(-( _np.log(lo) - _np.log1p(-lo)) / t))
        ece_t = _ece(cal, e_all)
        if ece_t < best_ece - 1e-12:
            best_t, best_ece = t, ece_t
    return float(best_t)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from src.stage2_sam2.evidential_head import EvidentialHead

    print("=" * 55)
    print("UGVF-SEM  UncertaintyDecomposer Smoke Test")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    head       = EvidentialHead(in_channels=256, n_classes=2).to(device)
    decomposer = UncertaintyDecomposer().to(device)

    # ── Tile-level (SAM2 features for 128×128 tiles) ──────────────────────────
    print("\n── Tile-level  [B=4, 128×128] ───────────────────────")
    feats     = torch.randn(4, 256, 8, 8).to(device)
    alpha     = head(feats)
    alpha_up  = head.upsample(alpha, target_size=(128, 128))
    result    = decomposer(alpha_up)

    print(f"  alpha shape      : {tuple(alpha_up.shape)}")
    print(f"  probs shape      : {tuple(result.probs.shape)}")
    print(f"  u_composite shape: {tuple(result.u_composite.shape)}")

    # All shapes correct
    for name, t in [("probs",       result.probs),
                    ("u_aleatoric", result.u_aleatoric),
                    ("u_epistemic", result.u_epistemic),
                    ("u_task",      result.u_task),
                    ("u_composite", result.u_composite)]:
        assert t.shape == (4, 1, 128, 128), f"Bad shape for {name}: {t.shape}"
        assert t.min() >= 0.0,              f"{name} has negative values"
        assert t.max() <= 1.0 + 1e-4,      f"{name} exceeds 1.0: {t.max():.4f}"
        print(f"  {name:<14} [{t.min():.3f}, {t.max():.3f}]  ✓")

    print(f"\n  Summary: {result.summary()}")

    # ── Statistics ────────────────────────────────────────────────────────────
    print("\n── Uncertainty stats ────────────────────────────────")
    stats = decomposer.uncertainty_stats(result)
    for k, v in stats.items():
        print(f"  {k:<22} {v}")

    # ── High-uncertainty mask ─────────────────────────────────────────────────
    print("\n── High-uncertainty mask (75th percentile) ──────────")
    hu_mask = decomposer.high_uncertainty_mask(result, percentile=75.0)
    assert hu_mask.shape == (4, 1, 128, 128)
    frac = hu_mask.float().mean().item()
    print(f"  Mask shape    : {tuple(hu_mask.shape)}")
    print(f"  High-unc frac : {frac:.3f}  (expect ~0.25)  ✓")

    # ── Gradient flow ─────────────────────────────────────────────────────────
    print("\n── Gradient flow through decomposer ─────────────────")
    head.train()
    feats_g  = torch.randn(2, 256, 8, 8).to(device)
    alpha_g  = head(feats_g)
    alpha_gu = head.upsample(alpha_g, (128, 128))
    res_g    = decomposer(alpha_gu)

    # Loss on composite uncertainty (e.g. minimise uncertainty)
    loss = res_g.u_composite.mean()
    loss.backward()

    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients reached head!"
    print(f"  Gradients flow back to EvidentialHead  ✓  ({len(grads)} tensors)")

    # ── Whole-image proxy ─────────────────────────────────────────────────────
    print("\n── Whole-image proxy  [1, 2048×1404] ────────────────")
    feats_w  = torch.randn(1, 256, 88, 128).to(device)
    alpha_w  = head.eval()(feats_w)
    alpha_wu = head.upsample(alpha_w, target_size=(1404, 2048))
    with torch.no_grad():
        res_w = decomposer(alpha_wu)
    assert res_w.probs.shape == (1, 1, 1404, 2048)
    assert res_w.u_composite.shape == (1, 1, 1404, 2048)
    print(f"  probs       : {tuple(res_w.probs.shape)}  ✓")
    print(f"  u_composite : {tuple(res_w.u_composite.shape)}  ✓")

    # ── Free functions ────────────────────────────────────────────────────────
    print("\n── Free functions ───────────────────────────────────")
    alpha_t = torch.rand(2, 2, 64, 64) + 1.0
    probs_f = dirichlet_to_probs(alpha_t)
    u_f     = dirichlet_to_uncertainty(alpha_t, normalise=True)
    assert probs_f.shape == (2, 1, 64, 64)
    assert u_f.shape     == (2, 1, 64, 64)
    assert u_f.min() >= 0.0 and u_f.max() <= 1.0 + 1e-4
    print(f"  dirichlet_to_probs shape       : {tuple(probs_f.shape)}  ✓")
    print(f"  dirichlet_to_uncertainty shape : {tuple(u_f.shape)}  ✓")

    gt    = (torch.rand(2, 1, 64, 64) > 0.95).float()
    errs  = uncertainty_to_errors(probs_f, gt)
    assert errs.shape == gt.shape
    assert set(errs.unique().tolist()).issubset({0.0, 1.0})
    print(f"  uncertainty_to_errors  : {tuple(errs.shape)}  binary={errs.unique().tolist()}  ✓")

    print("\n" + "=" * 55)
    print("ALL TESTS PASSED ✓")
    print("=" * 55)


if __name__ == "__main__":
    _smoke_test()
