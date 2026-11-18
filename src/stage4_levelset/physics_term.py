"""
src/stage4_levelset/physics_term.py
====================================
T3.4 Part B — PDE-residual coupling "in the spirit of 3_pinns.pdf"
(El Afari, Ziani, Assaoui 2026, JMIV 68:8), required in minimal form.

What was taken from 3_pinns.pdf
--------------------------------
* Loss decomposition (their Eq. 26 / L = λ_PDE·L_PDE + λ_data·L_data + ...,
  §4.4) → OUR variational analogue::

      E_total = E_levelset + λ_PDE · E_PDE,   E_PDE = ∫|R|² over Ω,

  where R is the residual of the spatial PDE governing the
  segmentation/level-set field (below).
* Residual via automatic differentiation (§4.3) → E_PDE is evaluated with
  torch ops and its gradient ∂E_PDE/∂φ comes from torch.autograd (same
  pattern as CarbideEnergyFunctional), NOT from a numpy finite-difference
  routine that would break the gradient chain. On the pixel grid the
  residual operator is the standard 5-point Laplacian (the discrete
  counterpart of ∇², identical stencil to evolution.py); for analytic /
  continuous fields the twin helper ``pde_residual_analytic`` differentiates
  twice with pure torch.autograd, mirroring their N(x, y, t; θ) → R_PDE
  pipeline exactly (minus the network and minus time).
* Explicit λ-weighting practice (§5, their Bayesian search over
  λ_data/λ_PDE/λ_IC/λ_BC) → λ_PDE exposed in config/training_config.yaml
  (``levelset_physics_pde.lambda_pde``). Fixed per-run (see below).

NO TIME VARIABLE. Their Fisher–Kolmogorov PDE (∂u/∂t = D∇²u + ρu(1−u))
is spatiotemporal; ours is a 2D STATIC segmentation field φ: Ω → R, so
there is no ∂/∂t term and no time coordinate. The spatial PDE is the
smooth-front (Laplacian) prior::

    R(φ) = ∇²φ   (residual; E_PDE = mean(R²)).

The draft LaTeX names NO PDE for the segmentation/level-set field (its
evolution eq. is a gradient flow, not a physics PDE), so the
Laplacian/smooth-front residual is used and logged as deviation D13.

Deliberately NOT taken (justified in SUMMARY.md §B): temporal dynamics
(no time series in Rodare), IC/BC loss terms (no initial/boundary data
beyond the mask itself), MCMC/HMC parameter inference (evidential UQ is
used instead of MC-dropout/MCMC).

Bilevel note: λ_PDE is fixed per-run, NOT searched in the T3.2 outer
loop — the level-set stage sits outside the inner-loop machinery
(head+UNet+router), so adding a grid dim would multiply search cost
without gradient signal. Documented, not wired (per task allowance).

Opt-in: λ_PDE = 0 (default) ⇒ term skipped entirely ⇒ bitwise-identical
Stage-4 behaviour (T2.4 validated path untouched).
"""

import logging
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Autograd Laplacian residual of a tensor field
# ─────────────────────────────────────────────────────────────────────────────

def pde_laplacian_residual(
    phi: torch.Tensor,
    dx: float = 1.0,
) -> torch.Tensor:
    """Laplacian residual R = ∇²φ on the pixel grid (cf. 3_pinns §4.3).

    The 5-point Laplacian is evaluated with torch ops (replicate-padded,
    Neumann BC — the same stencil as ``energy_functional.laplacian``), so
    the residual stays inside the autograd graph and ∂E_PDE/∂φ is supplied
    by torch.autograd, not by a gradient-breaking numpy routine. The
    1-pixel border (where replicate padding biases the stencil) is cropped:
    the residual covers the interior, consistent with the Neumann-BC
    treatment used throughout evolution.py.

    Parameters
    ----------
    phi : [B,1,H,W] level-set / segmentation field (any real values).
    dx  : grid spacing.

    Returns
    -------
    torch.Tensor [B,1,H-2,W-2] — interior residual R.
    """
    from src.stage4_levelset.energy_functional import laplacian
    assert phi.dim() == 4 and phi.shape[1] == 1, \
        f"expected [B,1,H,W], got {tuple(phi.shape)}"
    assert phi.shape[2] >= 4 and phi.shape[3] >= 4, \
        "field too small for an interior Laplacian residual"
    full = laplacian(phi) / (dx * dx)
    return full[:, :, 1:-1, 1:-1]


def pde_energy(phi: torch.Tensor, dx: float = 1.0) -> torch.Tensor:
    """E_PDE = mean(|R|²) ≥ 0, differentiable w.r.t. ``phi``."""
    R = pde_laplacian_residual(phi, dx)
    return (R ** 2).mean()


def pde_residual_analytic(
    field_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    xs: torch.Tensor,
    ys: torch.Tensor,
) -> torch.Tensor:
    """Residual of an analytic field u = field_fn(xs, ys) via autograd.

    Direct analogue of 3_pinns Eq. 25 (their R_PDE without the ∂/∂t and
    reaction terms — no time variable here). Used to verify E_PDE = 0 for
    an exactly harmonic field.
    """
    xc = xs.clone().detach().requires_grad_(True)
    yc = ys.clone().detach().requires_grad_(True)
    u = field_fn(xc, yc)
    gx, gy = torch.autograd.grad(u.sum(), (xc, yc), create_graph=True)
    uxx = torch.autograd.grad(gx.sum(), xc, create_graph=True)[0]
    uyy = torch.autograd.grad(gy.sum(), yc, create_graph=True)[0]
    return uxx + uyy


# ─────────────────────────────────────────────────────────────────────────────
# Energy-term module (opt-in)
# ─────────────────────────────────────────────────────────────────────────────

class PDEEnergyTerm(nn.Module):
    """E_PDE term with explicit λ_PDE weighting (cf. 3_pinns §5).

    λ_PDE = 0 (default) ⇒ forward returns (0, None) WITHOUT touching the
    input graph — the validated T2.4 path is bitwise identical.
    """

    def __init__(self, lambda_pde: float = 0.0, dx: float = 1.0) -> None:
        super().__init__()
        self.lambda_pde = float(lambda_pde)
        self.dx = float(dx)

    @property
    def enabled(self) -> bool:
        return self.lambda_pde > 0

    def forward(
        self, phi: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns (E_PDE_weighted, grad_PDE).

        E_PDE_weighted = λ_PDE · mean(R²); grad_PDE = ∂/∂φ (None if off).
        """
        if not self.enabled:
            return torch.zeros((), device=phi.device), None
        if not phi.requires_grad:
            phi = phi.detach().requires_grad_(True)
        e_pde = pde_energy(phi, self.dx)
        weighted = self.lambda_pde * e_pde
        grad_pde = torch.autograd.grad(
            weighted, phi, create_graph=True, retain_graph=True)[0]
        return weighted, grad_pde

    def __repr__(self) -> str:
        state = "ON " if self.enabled else "OFF"
        return (f"PDEEnergyTerm({state}, lambda_pde={self.lambda_pde}, "
                f"dx={self.dx})")
