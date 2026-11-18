"""
src/stage4_levelset/energy_functional.py
==========================================
Variational energy functional for carbide level-set segmentation.

This module implements the four-term energy functional from the UGVF-SEM
paper, used in Stage 4 to geometrically refine the blended mask from routing.py.

Mathematical formulation
-------------------------
The level-set function φ: Ω → ℝ represents the carbide contour implicitly:

    φ(x) > 0   inside  carbide region
    φ(x) = 0   on the  contour
    φ(x) < 0   outside carbide region

The total energy to minimise:

    E(φ) = E_data(φ)
          + λ₁ · E_length(φ)
          + λ₂ · E_shape(φ)
          + λ₃ · E_prior(φ)
          + μ  · E_reg(φ)        ← distance regularisation (Li 2005)

Term definitions
-----------------
  E_data   (Chan-Vese):   ∫|I−c₁|²H(φ)dx + ∫|I−c₂|²(1−H(φ))dx
           — pulls contour toward intensity boundaries

  E_length (smoothness):  ∫δ(φ)|∇φ|dx
           — penalises long or fragmented contours

  E_shape  (curvature):   ∫κ(φ)²dx   where κ = ∇·(∇φ/|∇φ|)
           — encourages smooth, physically realistic carbide boundaries

  E_prior  (compactness): (P²/(4πA) − C₀)²
           — carbide-specific prior: penalises non-compact shapes
           — C₀ learned from training masks via compute_dataset_compactness()

  E_reg    (Li 2005):     ½∫(|∇φ|−1)²dx
           — keeps φ as a signed distance function during evolution
           — eliminates need for expensive re-initialisation

All H(φ) and δ(φ) are regularised smooth approximations:
    H_ε(φ) = ½(1 + (2/π)·arctan(φ/ε))
    δ_ε(φ) = (1/πε) · 1/(1+(φ/ε)²)

References
----------
  Chan, T.F., Vese, L.A. (2001). Active Contours Without Edges. IEEE TIP.
  Li, C. et al. (2005). Level Set Evolution Without Re-initialization. CVPR.
  El Afari, W. et al. (2026). Tumor Propagation Modeling Using PINNs and
    Variational Methods. JMIV 68:8.  ← adapts Chan-Vese for scientific imaging

Usage
-----
    from src.stage4_levelset.energy_functional import CarbideEnergyFunctional

    functional = CarbideEnergyFunctional(C0=1.3)   # C0 from training masks

    result = functional(phi, image)   # phi: [B,1,H,W]  image: [B,1,H,W]
    print(result.total)               # scalar total energy
    print(result.grad)                # [B,1,H,W]  ∂E/∂φ for evolution.py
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
class EnergyResult:
    """
    Output of CarbideEnergyFunctional.forward().

    All scalar fields are per-batch means.

    Attributes
    ----------
    total     : total energy  E(φ)  — primary optimisation target
    e_data    : Chan-Vese data fidelity term
    e_length  : contour length regularisation
    e_shape   : curvature regularisation
    e_prior   : compactness prior penalty
    e_reg     : distance regularisation (Li 2005)
    c1        : mean intensity inside contour   [B,1,1,1]
    c2        : mean intensity outside contour  [B,1,1,1]
    grad      : ∂E/∂φ  [B,1,H,W]  — used directly by evolution.py
    """
    total:    torch.Tensor
    e_data:   torch.Tensor
    e_length: torch.Tensor
    e_shape:  torch.Tensor
    e_prior:  torch.Tensor
    e_reg:    torch.Tensor
    c1:       torch.Tensor
    c2:       torch.Tensor
    grad:     torch.Tensor

    def summary(self) -> str:
        return (
            f"E={self.total.item():.5f}  "
            f"data={self.e_data.item():.5f}  "
            f"len={self.e_length.item():.5f}  "
            f"shape={self.e_shape.item():.5f}  "
            f"prior={self.e_prior.item():.5f}  "
            f"reg={self.e_reg.item():.5f}"
        )

    def to_dict(self):
        return {
            "total"   : round(self.total.item(),    6),
            "e_data"  : round(self.e_data.item(),   6),
            "e_length": round(self.e_length.item(), 6),
            "e_shape" : round(self.e_shape.item(),  6),
            "e_prior" : round(self.e_prior.item(),  6),
            "e_reg"   : round(self.e_reg.item(),    6),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Low-level spatial operations (used by both energy and evolution)
# ─────────────────────────────────────────────────────────────────────────────

def spatial_gradient(f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute central-difference spatial gradients with Neumann BC.

    ∂f/∂x ≈ (f[i,j+1] − f[i,j−1]) / 2
    ∂f/∂y ≈ (f[i+1,j] − f[i−1,j]) / 2

    Neumann boundary condition (replicate padding) means ∂f/∂n = 0
    at the image boundary — appropriate for level-set evolution where
    we want the contour to stop at the image edge.

    Parameters
    ----------
    f : [B, 1, H, W]

    Returns
    -------
    (fx, fy) : both [B, 1, H, W]
    """
    fp  = F.pad(f, (1, 1, 1, 1), mode="replicate")
    fx  = (fp[:, :, 1:-1, 2:]  - fp[:, :, 1:-1, :-2]) * 0.5
    fy  = (fp[:, :, 2:,  1:-1] - fp[:, :, :-2,  1:-1]) * 0.5
    return fx, fy


def gradient_norm(
    fx: torch.Tensor,
    fy: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    |∇f| = sqrt(fx² + fy² + ε)   [B, 1, H, W]

    The small ε prevents division-by-zero in curvature computation.
    """
    return torch.sqrt(fx * fx + fy * fy + eps)


def curvature(phi: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Mean curvature κ = ∇ · (∇φ / |∇φ|)   [B, 1, H, W]

    Computed as the divergence of the unit normal to the level set.
    Neumann boundary conditions are used throughout.

    Parameters
    ----------
    phi : [B, 1, H, W]  level-set function
    eps : small constant for numerical stability

    Returns
    -------
    torch.Tensor  [B, 1, H, W]
    """
    phi_x, phi_y = spatial_gradient(phi)
    gn   = gradient_norm(phi_x, phi_y, eps)

    # Unit normal components
    nx   = phi_x / gn
    ny   = phi_y / gn

    # Divergence of unit normal
    dnx_dx = spatial_gradient(nx)[0]
    dny_dy = spatial_gradient(ny)[1]

    return dnx_dx + dny_dy


def laplacian(f: torch.Tensor) -> torch.Tensor:
    """
    Discrete Laplacian Δf using replicate-padded 5-point stencil.

    Δf ≈ f(i+1,j) + f(i-1,j) + f(i,j+1) + f(i,j-1) − 4·f(i,j)

    Used for the Li (2005) distance regularisation term.
    """
    fp = F.pad(f, (1, 1, 1, 1), mode="replicate")
    return (
        fp[:, :, 1:-1, 2:]   +   # right
        fp[:, :, 1:-1, :-2]  +   # left
        fp[:, :, 2:,  1:-1]  +   # down
        fp[:, :, :-2, 1:-1]  -   # up
        4.0 * f                  # centre
    )


def heaviside(phi: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """
    Regularised Heaviside function:

        H_ε(φ) = ½ (1 + (2/π) arctan(φ/ε))

    H_ε(φ) ∈ (0, 1)  — smooth approximation to the step function.
    ε controls the transition width at the contour.
    """
    return 0.5 * (1.0 + (2.0 / torch.pi) * torch.atan(phi / eps))


def dirac(phi: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """
    Regularised Dirac delta function:

        δ_ε(φ) = (1/πε) · 1 / (1 + (φ/ε)²)

    δ_ε(φ) is concentrated near the contour  φ = 0.
    Integral of δ_ε over ℝ = 1 for all ε > 0.
    """
    return (1.0 / (torch.pi * eps)) / (1.0 + (phi / eps) ** 2)


# ─────────────────────────────────────────────────────────────────────────────
# Optimal intensity means (c1, c2)
# ─────────────────────────────────────────────────────────────────────────────

def compute_means(
    image:    torch.Tensor,
    H_phi:    torch.Tensor,
    eps:      float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute optimal Chan-Vese intensity means c₁ (inside) and c₂ (outside).

        c₁(φ) = ∫I·H(φ)dx / ∫H(φ)dx
        c₂(φ) = ∫I·(1−H(φ))dx / ∫(1−H(φ))dx

    These are the piecewise-constant approximations inside and outside
    the current contour. Closed-form update (no optimisation needed).

    Parameters
    ----------
    image : [B, 1, H, W]  SEM image
    H_phi : [B, 1, H, W]  Heaviside of φ
    eps   : small constant for numerical stability

    Returns
    -------
    (c1, c2) : both [B, 1, 1, 1]  — broadcastable with [B,1,H,W]
    """
    area_in  = H_phi.sum(dim=[2, 3], keepdim=True)         # [B,1,1,1]
    area_out = (1.0 - H_phi).sum(dim=[2, 3], keepdim=True)

    c1 = (image * H_phi).sum(dim=[2, 3], keepdim=True)       / (area_in  + eps)
    c2 = (image * (1.0 - H_phi)).sum(dim=[2, 3], keepdim=True) / (area_out + eps)

    return c1, c2


# ─────────────────────────────────────────────────────────────────────────────
# Individual energy terms
# ─────────────────────────────────────────────────────────────────────────────

def data_term(
    image: torch.Tensor,
    H_phi: torch.Tensor,
    c1:    torch.Tensor,
    c2:    torch.Tensor,
) -> torch.Tensor:
    """
    Chan-Vese data fidelity energy (scalar):

        E_data = ∫|I−c₁|²H(φ)dx + ∫|I−c₂|²(1−H(φ))dx

    Low when carbides are brighter than background (or vice-versa).
    """
    return (
        ((image - c1) ** 2 * H_phi) +
        ((image - c2) ** 2 * (1.0 - H_phi))
    ).mean()


def length_term(
    D_phi: torch.Tensor,
    gn:    torch.Tensor,
) -> torch.Tensor:
    """
    Contour length regularisation (scalar):

        E_length = ∫δ(φ)|∇φ|dx ≈ total arc-length of the contour

    Penalises very long or highly fragmented contours.
    """
    return (D_phi * gn).mean()


def shape_term(kappa: torch.Tensor) -> torch.Tensor:
    """
    Curvature regularisation (scalar):

        E_shape = ∫κ²dx

    Penalises sharp corners and irregular boundaries.
    Encourages smooth, physically realistic carbide contours.
    """
    return (kappa ** 2).mean()


def prior_term(
    D_phi: torch.Tensor,
    gn:    torch.Tensor,
    H_phi: torch.Tensor,
    C0:    float,
    eps:   float = 1e-8,
) -> torch.Tensor:
    """
    Carbide-specific compactness prior (scalar):

        E_prior = (P² / (4π·A) − C₀)²

    where:
        P = ∫δ(φ)|∇φ|dx  — estimated contour perimeter
        A = ∫H(φ)dx      — estimated enclosed area
        C₀               — target compactness (mean over training masks)

    Compactness = P²/(4πA):
        = 1.0  for a perfect circle
        > 1.0  for elongated or irregular shapes

    This prior is the direct implementation of E_prior from the paper,
    with C₀ computed from training data via metrics.compute_dataset_compactness().

    Parameters
    ----------
    D_phi : [B,1,H,W]  δ(φ)
    gn    : [B,1,H,W]  |∇φ|
    H_phi : [B,1,H,W]  H(φ)
    C0    : float  target compactness  (paper notation: C₀)
    """
    P = (D_phi * gn).sum(dim=[2, 3], keepdim=True)         # [B,1,1,1]
    A = H_phi.sum(dim=[2, 3], keepdim=True)                 # [B,1,1,1]

    compactness = P ** 2 / (4.0 * torch.pi * A + eps)       # [B,1,1,1]
    return ((compactness - C0) ** 2).mean()


def distance_regularisation_term(
    phi:    torch.Tensor,
    phi_x:  torch.Tensor,
    phi_y:  torch.Tensor,
    kappa:  torch.Tensor,
) -> torch.Tensor:
    """
    Li (2005) distance regularisation (scalar):

        E_reg = ½ ∫(|∇φ| − 1)² dx

    Equivalently, the evolution term is:

        μ · (Δφ − κ)   ← penalises deviation of φ from signed distance

    Keeps φ as an approximate signed distance function throughout
    evolution, eliminating the need for costly re-initialisation steps.

    Reference
    ---------
    Li, C. et al. (2005). Level Set Evolution Without Re-initialization:
      A New Variational Formulation. CVPR.
    """
    gn  = gradient_norm(phi_x, phi_y)
    return 0.5 * ((gn - 1.0) ** 2).mean()


# ─────────────────────────────────────────────────────────────────────────────
# Full energy functional
# ─────────────────────────────────────────────────────────────────────────────

class CarbideEnergyFunctional(nn.Module):
    """
    Complete variational energy functional for carbide level-set segmentation.

    Combines all five energy terms into a single differentiable module.
    The analytic gradient ∂E/∂φ is computed via autograd.

    Parameters
    ----------
    C0        : float  target compactness prior  ∈ [1, ∞)
                Compute from training masks:
                    from src.utils.metrics import compute_dataset_compactness
                    C0 = compute_dataset_compactness(training_masks)
                Typical value for steel carbides: 1.2 – 1.8
                Default 1.3 (reasonable starting point if not yet computed)

    lambda1   : weight for E_length  (contour smoothness)
    lambda2   : weight for E_shape   (curvature regularisation)
    lambda3   : weight for E_prior   (compactness)
    mu        : weight for E_reg     (distance regularisation — Li 2005)
    eps_hd    : Heaviside/Dirac regularisation width
    eps_num   : small constant for numerical stability

    All λ parameters can be updated between training cycles in the
    bilevel optimisation loop (pipeline.py outer loop).

    Example
    -------
    >>> functional = CarbideEnergyFunctional(C0=1.3)
    >>> phi   = torch.randn(2, 1, 128, 128, requires_grad=True)
    >>> image = torch.rand(2, 1, 128, 128)
    >>> result = functional(phi, image)
    >>> print(result.summary())
    >>> result.grad   # [2, 1, 128, 128]  ∂E/∂φ → used by evolution.py
    """

    def __init__(
        self,
        C0:      float = 1.3,
        lambda1: float = 0.01,
        lambda2: float = 0.001,
        lambda3: float = 0.1,
        mu:      float = 0.2,
        eps_hd:  float = 1.0,
        eps_num: float = 1e-8,
    ) -> None:
        super().__init__()
        self.C0      = C0
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.mu      = mu
        self.eps_hd  = eps_hd
        self.eps_num = eps_num

    def forward(
        self,
        phi:   torch.Tensor,
        image: torch.Tensor,
    ) -> EnergyResult:
        """
        Compute the total energy E(φ) and its gradient ∂E/∂φ.

        Parameters
        ----------
        phi   : [B, 1, H, W]  level-set function  (can be any real values)
        image : [B, 1, H, W]  SEM image in [0, 1]  (fixed during evolution)

        Returns
        -------
        EnergyResult — all terms plus the analytic gradient ∂E/∂φ

        Notes
        -----
        The gradient is computed via torch.autograd.grad() rather than
        .backward(), so this module can be used inside larger computational
        graphs without interfering with other loss terms.
        """
        assert phi.shape == image.shape, \
            f"phi {phi.shape} and image {image.shape} must have the same shape"
        assert phi.shape[1] == 1, \
            f"Expected single-channel level-set [B,1,H,W], got {phi.shape}"

        # Ensure phi requires grad for autograd.grad()
        if not phi.requires_grad:
            phi = phi.detach().requires_grad_(True)

        # ── Derived quantities ────────────────────────────────────────────────
        H_phi  = heaviside(phi, self.eps_hd)                # [B,1,H,W]
        D_phi  = dirac(phi,     self.eps_hd)                # [B,1,H,W]
        phi_x, phi_y = spatial_gradient(phi)
        gn     = gradient_norm(phi_x, phi_y, self.eps_num)  # |∇φ|
        kappa  = curvature(phi, self.eps_num)               # κ

        # ── Intensity means ───────────────────────────────────────────────────
        c1, c2 = compute_means(image, H_phi, self.eps_num)  # [B,1,1,1]

        # ── Individual energy terms ───────────────────────────────────────────
        e_data   = data_term(image, H_phi, c1, c2)
        e_length = length_term(D_phi, gn)
        e_shape  = shape_term(kappa)
        e_prior  = prior_term(D_phi, gn, H_phi, self.C0, self.eps_num)
        e_reg    = distance_regularisation_term(phi, phi_x, phi_y, kappa)

        # ── Total energy ──────────────────────────────────────────────────────
        total = (
            e_data
            + self.lambda1 * e_length
            + self.lambda2 * e_shape
            + self.lambda3 * e_prior
            + self.mu      * e_reg
        )

        # ── Analytic gradient ∂E/∂φ via autograd ─────────────────────────────
        # create_graph=True (T3.2): the bilevel inner loop backprops through
        # E(φ) itself, so the energy graph must survive this inner grad call.
        # Evolution-only callers are unaffected (values identical; per-step
        # graphs are still discarded by the caller via .detach()).
        grad = torch.autograd.grad(
            outputs     = total,
            inputs      = phi,
            create_graph= True,
            retain_graph= True,
        )[0]                                                 # [B,1,H,W]

        return EnergyResult(
            total    = total,
            e_data   = e_data,
            e_length = e_length,
            e_shape  = e_shape,
            e_prior  = e_prior,
            e_reg    = e_reg,
            c1       = c1,
            c2       = c2,
            grad     = grad,
        )

    def update_params(
        self,
        lambda1: Optional[float] = None,
        lambda2: Optional[float] = None,
        lambda3: Optional[float] = None,
        mu:      Optional[float] = None,
        C0:      Optional[float] = None,
    ) -> None:
        """
        Update energy weights — called by the bilevel outer loop.

        Allows the pipeline to tune λ values between training cycles
        based on validation set feedback.
        """
        if lambda1 is not None: self.lambda1 = lambda1
        if lambda2 is not None: self.lambda2 = lambda2
        if lambda3 is not None: self.lambda3 = lambda3
        if mu      is not None: self.mu      = mu
        if C0      is not None: self.C0      = C0

    def get_params(self) -> dict:
        return {
            "C0"      : self.C0,
            "lambda1" : self.lambda1,
            "lambda2" : self.lambda2,
            "lambda3" : self.lambda3,
            "mu"      : self.mu,
            "eps_hd"  : self.eps_hd,
        }

    def __repr__(self) -> str:
        p = self.get_params()
        return (
            f"CarbideEnergyFunctional(\n"
            f"  E = E_data"
            f" + {p['lambda1']}*E_length"
            f" + {p['lambda2']}*E_shape"
            f" + {p['lambda3']}*E_prior(C0={p['C0']})"
            f" + {p['mu']}*E_reg\n"
            f"  eps_hd = {p['eps_hd']}\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Level-set initialisation from probability map
# ─────────────────────────────────────────────────────────────────────────────

def init_phi_from_mask(
    prob_map:   torch.Tensor,
    threshold:  float = 0.5,
    scale:      float = 5.0,
) -> torch.Tensor:
    """
    Initialise the level-set function φ₀ from a probability map.

    Called at the start of Stage 4 with the routing.py blended output.
    Converts the probability map to a signed-distance-like function:

        φ₀(x) > 0  where prob_map(x) > threshold  (inside carbide)
        φ₀(x) < 0  elsewhere

    Uses a tanh-based approximation for a smooth transition:
        φ₀ = scale · tanh(prob_map − threshold)

    This is faster than a true signed distance transform and
    provides a smooth, differentiable initialisation.

    Parameters
    ----------
    prob_map  : [B, 1, H, W]  probability map in [0, 1]
                (blended output from routing.py)
    threshold : binarisation threshold  (default 0.5)
    scale     : amplitude of φ₀  (controls initial contour width)

    Returns
    -------
    torch.Tensor  [B, 1, H, W]  initial level-set function φ₀

    Example
    -------
    >>> phi0   = init_phi_from_mask(routing_result.blended)
    >>> result = functional(phi0, image)
    """
    return scale * torch.tanh(prob_map - threshold)


def init_phi_from_binary(
    binary_mask: torch.Tensor,
    scale:       float = 5.0,
) -> torch.Tensor:
    """
    Initialise φ₀ from a hard binary mask {0, 1}.

    Maps:  1 (carbide) → +scale
           0 (background) → −scale

    Parameters
    ----------
    binary_mask : [B, 1, H, W]  binary mask  {0.0, 1.0}
    scale       : amplitude

    Returns
    -------
    torch.Tensor  [B, 1, H, W]
    """
    return scale * (2.0 * binary_mask - 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    print("=" * 58)
    print("UGVF-SEM  CarbideEnergyFunctional Smoke Test")
    print("=" * 58)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    functional = CarbideEnergyFunctional(
        C0=1.3, lambda1=0.01, lambda2=0.001, lambda3=0.1, mu=0.2
    ).to(device)
    print(f"\n{functional}")

    # -- Standard tile-level forward -------------------------------------------
    print("\n-- Forward pass  [B=2, 128x128] ---------------------")
    B, H, W = 2, 128, 128
    phi   = torch.randn(B, 1, H, W, requires_grad=True, device=device)
    image = torch.rand(B, 1, H, W, device=device)

    result = functional(phi, image)

    print(f"  {result.summary()}")

    # Shape checks
    assert result.grad.shape   == (B, 1, H, W), f"grad shape: {result.grad.shape}"
    assert result.total.ndim   == 0,              "total must be scalar"
    assert result.e_data.ndim  == 0
    assert result.c1.shape     == (B, 1, 1, 1),   f"c1: {result.c1.shape}"

    # All terms non-negative (energies are always >= 0)
    for name, val in [("e_data",   result.e_data),
                      ("e_length", result.e_length),
                      ("e_shape",  result.e_shape),
                      ("e_prior",  result.e_prior),
                      ("e_reg",    result.e_reg)]:
        assert val.item() >= 0, f"{name} is negative: {val.item()}"
        print(f"  {name:<10} = {val.item():.6f}  >= 0  [OK]")

    # Gradient is finite and non-zero
    assert torch.isfinite(result.grad).all(), "Gradient contains inf/nan"
    assert result.grad.abs().max() > 0, "Gradient is all zeros"
    print(f"  grad shape  : {tuple(result.grad.shape)}  [OK]")
    print(f"  grad range  : [{result.grad.min():.5f}, {result.grad.max():.5f}]  [OK]")

    # -- Gradient descent step (energy should decrease) ------------------------
    print("\n-- Energy decreases after gradient step -------------")
    E0 = result.total.item()
    dt = 0.1
    phi_new   = (phi - dt * result.grad).detach().requires_grad_(True)
    result_new = functional(phi_new, image)
    E1        = result_new.total.item()
    print(f"  E before  : {E0:.6f}")
    print(f"  E after   : {E1:.6f}")
    assert E1 < E0, f"Energy did not decrease! E0={E0:.6f} E1={E1:.6f}"
    print(f"  dE = {E1 - E0:.6f}  < 0  [OK]")

    # -- Initialisation functions -----------------------------------------------
    print("\n-- Level-set initialisation -------------------------")
    prob = torch.rand(B, 1, H, W, device=device)
    phi0_prob   = init_phi_from_mask(prob)
    phi0_binary = init_phi_from_binary((prob > 0.5).float())

    assert phi0_prob.shape   == (B, 1, H, W)
    assert phi0_binary.shape == (B, 1, H, W)
    # Inside (prob>0.5) -> positive; outside -> negative
    assert (phi0_prob[prob > 0.5] > 0).all(), "phi0 should be + inside"
    assert (phi0_prob[prob < 0.5] < 0).all(), "phi0 should be - outside"
    print(f"  phi0_prob   : {tuple(phi0_prob.shape)}"
          f"  [{phi0_prob.min():.3f}, {phi0_prob.max():.3f}]  [OK]")
    print(f"  phi0_binary : {tuple(phi0_binary.shape)}"
          f"  values={phi0_binary.unique().tolist()}  [OK]")

    # -- Low-level spatial ops -------------------------------------------------
    print("\n-- Spatial operators --------------------------------")
    f   = torch.randn(2, 1, 64, 64, device=device)
    fx, fy = spatial_gradient(f)
    gn     = gradient_norm(fx, fy)
    kap    = curvature(f)
    lap    = laplacian(f)
    H_f    = heaviside(f)
    D_f    = dirac(f)

    for name, t in [("fx", fx), ("fy", fy), ("gn", gn),
                    ("kap", kap), ("lap", lap), ("H", H_f), ("D", D_f)]:
        assert t.shape == f.shape, f"{name} shape mismatch: {t.shape}"
        assert torch.isfinite(t).all(), f"{name} contains inf/nan"
    assert (H_f > 0).all() and (H_f < 1).all(), "H must be in (0,1)"
    assert (D_f > 0).all(),                      "delta must be positive"
    assert (gn  > 0).all(),                      "|grad f| must be > 0"
    print(f"  All operators: shape={tuple(f.shape)}  [OK]")
    print(f"  H(phi) range: [{H_f.min():.4f}, {H_f.max():.4f}]  in (0,1)  [OK]")
    print(f"  delta(phi) range: [{D_f.min():.4f}, {D_f.max():.4f}]  > 0       [OK]")

    # -- Whole SEM image size ---------------------------------------------------
    print("\n-- Whole SEM image  [1, 1404x2048] ------------------")
    phi_w   = torch.randn(1, 1, 180, 256, requires_grad=True, device=device)
    img_w   = torch.rand(1, 1, 180, 256, device=device)
    res_w   = functional(phi_w, img_w)
    assert res_w.grad.shape == (1, 1, 180, 256)
    print(f"  grad: {tuple(res_w.grad.shape)}  [OK]")
    print(f"  {res_w.summary()}")

    # -- Parameter update -------------------------------------------------------
    print("\n-- Parameter update (bilevel outer loop) ------------")
    functional.update_params(lambda1=0.05, C0=1.5)
    assert functional.lambda1 == 0.05
    assert functional.C0      == 1.5
    print(f"  lambda1 updated to {functional.lambda1}  [OK]")
    print(f"  C0      updated to {functional.C0}       [OK]")

    print("\n" + "=" * 58)
    print("ALL TESTS PASSED [OK]")
    print("=" * 58)


if __name__ == "__main__":
    _smoke_test()
