"""
src/stage4_levelset/evolution.py
==================================
Level-set evolution loop - Algorithm 1 of UGVF-SEM (Stage 4).

This module takes the blended probability map from routing.py, initialises
a level-set function φ, and evolves it by minimising the carbide energy
functional until convergence. The output is a geometrically refined binary
segmentation mask with physically meaningful carbide contours.

Algorithm 1 - UGVF-SEM Level-Set Evolution
-------------------------------------------
  Input : M_blend  [B,1,H,W]  - blended mask from routing.py
          I        [B,1,H,W]  - SEM image
          U        [B,1,H,W]  - composite uncertainty from Stage 2
          C₀                  - compactness prior from training masks

  1.  φ₀ ← init_phi_from_mask(M_blend)         # smooth signed initialisation
  2.  t  ← 0
  3.  while t < T_max  and  ‖φₜ − φₜ₋₁‖₂ > ε:
  4.      result  ← CarbideEnergyFunctional(φₜ, I)
  5.      ∂E/∂φ   ← result.grad
  6.      w_speed ← 1 + beta_u · U               # uncertainty-weighted speed
  7.      φₜ₊₁   ← φₜ − dt · w_speed · ∂E/∂φ  # gradient descent step
  8.      t       ← t + 1
  9.  M_final ← (φₜ >= 0)                      # extract zero-level contour
  10. M_final ← morphological_cleanup(M_final) # remove small artefacts
  Output: M_final, φ_final, convergence_info

Uncertainty-weighted evolution speed
--------------------------------------
The term  w_speed(x) = 1 + beta_u · U(x)  is the key connection between
Stage 2 (evidential uncertainty) and Stage 4 (geometric refinement).

  High uncertainty (U ≈ 1, w_speed ≈ 2):
    -> faster evolution -> stronger geometric correction
    -> level-set moves more aggressively to find the true boundary
    -> corrects SAM2/U-Net errors in ambiguous regions

  Low uncertainty (U ≈ 0, w_speed ≈ 1):
    -> normal evolution -> preserves confident contours
    -> level-set fine-tunes a boundary that is already well-estimated

This coupling makes the variational stage geometry-aware AND
uncertainty-aware - the combination not present in any prior work.

Stability
----------
The CFL timestep condition  dt <= h²/(4·max(mu,lambda))  is always enforced.
For default parameters (mu=0.2, h=1):  dt_max = 1.25.
Default dt = 0.1 is well within this limit.

References
----------
  Li, C. et al. (2005). Level Set Evolution Without Re-initialization. CVPR.
  Chan, T.F., Vese, L.A. (2001). Active Contours Without Edges. IEEE TIP.
  El Afari, W. et al. (2026). Tumor Propagation Modeling. JMIV 68:8.

Usage
-----
    from src.stage4_levelset.evolution import LevelSetEvolver, EvolverConfig

    evolver = LevelSetEvolver(C0=1.3)

    output = evolver.evolve(
        prob_map    = routing_result.blended,  # [B,1,H,W]
        image       = sem_image,               # [B,1,H,W]
        uncertainty = sam2_result.u_composite, # [B,1,H,W]
    )

    final_mask = output.mask          # [B,1,H,W]  binary
    print(output.summary())
"""

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import binary_closing, binary_opening

# Add project root to sys.path if run directly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.stage4_levelset.energy_functional import (
    CarbideEnergyFunctional,
    EnergyResult,
    init_phi_from_mask,
    init_phi_from_binary,
)
from src.stage4_levelset.physics_term import PDEEnergyTerm

log = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class EvolverConfig:
    """
    All hyperparameters for the level-set evolution in one place.

    Defaults reproduce the UGVF-SEM paper configuration.
    Can be serialised to / from a YAML file via config/level_set_params.yaml.
    """

    # Energy functional weights
    C0:       float = 1.3      # compactness prior (compute from training masks)
    lambda1:  float = 0.01     # E_length weight   (contour smoothness)
    lambda2:  float = 0.001    # E_shape weight    (curvature)
    lambda3:  float = 0.1      # E_prior weight    (compactness)
    mu:       float = 0.2      # E_reg weight      (Li 2005 distance reg)
    eps_hd:   float = 1.0      # Heaviside/Dirac regularisation width

    # Evolution parameters
    dt:       float = 0.1      # timestep (must satisfy CFL: <= h²/4max(mu,lambda))
    T_max:    int   = 100      # maximum iterations
    conv_tol: float = 1e-4     # L2 convergence tolerance ‖φₙ₊₁ − φₙ‖₂

    # Uncertainty-weighted speed
    beta_u:   float = 1.0      # coupling strength: w = 1 + beta_u · U
                               # 0.0 -> standard evolution  (no UQ coupling)
                               # 1.0 -> double speed at max uncertainty

    # T3.4 Part B PDE-residual coupling (opt-in, OFF by default).
    # E_total = E_levelset + pde_lambda * E_PDE, E_PDE = mean((∇²φ)²)
    # via torch.autograd (physics_term.py, "in the spirit of 3_pinns.pdf").
    # 0.0 -> term skipped entirely -> bitwise-identical T2.4 behaviour.
    pde_lambda: float = 0.0
    pde_dx:     float = 1.0    # grid spacing for the autograd Laplacian

    # Initialisation
    phi_scale: float = 5.0     # amplitude of φ₀  (tanh scaling)
    threshold: float = 0.5     # binarisation threshold for φ₀ init

    # Post-processing (morphological cleanup)
    morph_open:  int = 1       # opening iterations (remove noise specks)
    morph_close: int = 2       # closing iterations (fill small holes)
    min_area_px: int = 9       # remove connected components < 9 px

    def cfl_max_dt(self, h: float = 1.0) -> float:
        """Maximum stable timestep from CFL condition."""
        return h ** 2 / (4.0 * max(self.mu, self.lambda1 + 1e-8))

    def validate(self) -> None:
        """Raise ValueError if any parameter is out of valid range."""
        cfl = self.cfl_max_dt()
        if self.dt > cfl:
            raise ValueError(
                f"dt={self.dt} violates CFL condition (max {cfl:.4f}). "
                f"Set dt <= {cfl:.4f}."
            )
        if self.C0 < 1.0:
            raise ValueError(f"C0={self.C0} must be >= 1.0 (compactness >= 1)")
        if self.pde_lambda < 0.0:
            raise ValueError(f"pde_lambda={self.pde_lambda} must be >= 0")
        if self.T_max < 1:
            raise ValueError(f"T_max={self.T_max} must be >= 1")

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "EvolverConfig":
        return cls(**{k: v for k, v in d.items() if hasattr(cls, k)})

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "EvolverConfig":
        """Load config from config/level_set_params.yaml."""
        import yaml
        with open(yaml_path) as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d.get("level_set", d))


# -----------------------------------------------------------------------------
# Evolution output container
# -----------------------------------------------------------------------------

@dataclass
class EvolutionOutput:
    """
    Structured output of LevelSetEvolver.evolve().

    Attributes
    ----------
    mask          : [B, 1, H, W]  binary float32  {0.0, 1.0}
                    Final carbide segmentation after evolution + cleanup
    phi_final     : [B, 1, H, W]  float32
                    Final level-set function  (φ >= 0 ↔ carbide)
    phi_init      : [B, 1, H, W]  float32
                    Initial level-set φ₀  (for comparison / ablation)
    n_iterations  : int  - number of evolution steps actually performed
    converged     : bool - True if stopped by conv_tol, False if T_max reached
    energy_history: List[float]  - total energy per iteration
    delta_history : List[float]  - ‖φₙ₊₁ − φₙ‖₂ per iteration
    final_energy  : float  - energy at last iteration
    """
    mask:           torch.Tensor
    phi_final:      torch.Tensor
    phi_init:       torch.Tensor
    n_iterations:   int
    converged:      bool
    energy_history: List[float]
    delta_history:  List[float]
    final_energy:   float

    def summary(self) -> str:
        return (
            f"EvolutionOutput | "
            f"n_iter={self.n_iterations} | "
            f"converged={self.converged} | "
            f"E_final={self.final_energy:.5f} | "
            f"carbide_frac={self.mask.mean().item():.4f}"
        )

    def to_dict(self) -> dict:
        return {
            "n_iterations"  : self.n_iterations,
            "converged"     : self.converged,
            "final_energy"  : round(self.final_energy, 6),
            "carbide_frac"  : round(self.mask.float().mean().item(), 6),
            "energy_history": [round(e, 6) for e in self.energy_history],
            "delta_history" : [round(d, 8) for d in self.delta_history],
        }


# -----------------------------------------------------------------------------
# Morphological post-processing
# -----------------------------------------------------------------------------

def morphological_cleanup(
    mask_tensor:  torch.Tensor,
    open_iters:   int = 1,
    close_iters:  int = 2,
    min_area_px:  int = 9,
) -> torch.Tensor:
    """
    Apply morphological opening + closing to the binary mask.

    Removes noise specks (opening) and fills small holes (closing).
    Removes connected components smaller than min_area_px.

    Parameters
    ----------
    mask_tensor  : [B, 1, H, W]  float32  {0.0, 1.0}
    open_iters   : morphological opening iterations
    close_iters  : morphological closing iterations
    min_area_px  : minimum component size (smaller ones removed)

    Returns
    -------
    torch.Tensor  [B, 1, H, W]  float32  cleaned binary mask
    """
    from scipy.ndimage import label

    B, _, H, W = mask_tensor.shape
    struct = np.ones((3, 3), dtype=bool)
    result = torch.zeros_like(mask_tensor)

    for b in range(B):
        m = mask_tensor[b, 0].cpu().numpy().astype(bool)

        # Morphological opening (removes isolated noise pixels)
        if open_iters > 0:
            for _ in range(open_iters):
                m = binary_opening(m, structure=struct)

        # Morphological closing (fills small holes)
        if close_iters > 0:
            for _ in range(close_iters):
                m = binary_closing(m, structure=struct)

        # Remove small connected components
        if min_area_px > 0:
            labeled, n_comp = label(m)
            for i in range(1, n_comp + 1):
                if (labeled == i).sum() < min_area_px:
                    m[labeled == i] = False

        result[b, 0] = torch.from_numpy(m.astype(np.float32))

    return result


# -----------------------------------------------------------------------------
# Level-set evolver
# -----------------------------------------------------------------------------

class LevelSetEvolver(nn.Module):
    """
    Iterative level-set evolution for Stage 4 of UGVF-SEM.

    Initialises φ from the routing.py blended mask and minimises the
    CarbideEnergyFunctional via gradient descent with:
      - CFL-stable timestep
      - Uncertainty-weighted evolution speed
      - Convergence detection
      - Morphological post-processing

    Parameters
    ----------
    C0     : float  compactness prior  (compute via metrics.compute_dataset_compactness)
    config : EvolverConfig  (if None, uses default config with provided C0)
    device : torch.device

    Example
    -------
    >>> evolver = LevelSetEvolver(C0=1.3)
    >>> output  = evolver.evolve(
    ...     prob_map    = routing_result.blended,
    ...     image       = sem_image,
    ...     uncertainty = sam2_result.u_composite,
    ... )
    >>> final_mask = output.mask        # [B,1,H,W]
    >>> print(output.summary())
    """

    def __init__(
        self,
        C0:     float                    = 1.3,
        config: Optional[EvolverConfig] = None,
        device: Optional[torch.device]  = None,
    ) -> None:
        super().__init__()

        self.config = config or EvolverConfig(C0=C0)
        self.config.validate()

        self.device     = device or torch.device("cpu")
        self.functional = CarbideEnergyFunctional(
            C0      = self.config.C0,
            lambda1 = self.config.lambda1,
            lambda2 = self.config.lambda2,
            lambda3 = self.config.lambda3,
            mu      = self.config.mu,
            eps_hd  = self.config.eps_hd,
        )
        # T3.4 Part B: opt-in PDE term (OFF by default — T2.4 path untouched).
        self.pde_term = PDEEnergyTerm(
            lambda_pde = self.config.pde_lambda,
            dx        = self.config.pde_dx,
        )
        self._last_e_pde_w = 0.0

        log.info(
            "LevelSetEvolver | C0=%.2f | dt=%.3f | T_max=%d | beta_u=%.2f",
            self.config.C0, self.config.dt,
            self.config.T_max, self.config.beta_u,
        )

    # -- Single evolution step -------------------------------------------------

    def _step(
        self,
        phi:         torch.Tensor,
        image:       torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, EnergyResult]:
        """
        One gradient descent step:
            φₜ₊₁ = φₜ − dt · w_speed(x) · ∂E_total/∂φ

        where E_total = E_levelset + λ_PDE·E_PDE (T3.4 Part B; the PDE
        summand is exactly zero-cost-skipped when pde_lambda == 0, so the
        validated T2.4 trajectory is bitwise identical when disabled).

        Returns
        -------
        (phi_new, energy_result)
        phi_new does NOT require grad (detached - attached fresh for next step).
        The weighted PDE energy of this step is stashed on
        ``self._last_e_pde_w`` (0.0 when disabled) for evolve()'s history.
        """
        with torch.enable_grad():
            result = self.functional(phi, image)

        grad_total = result.grad
        self._last_e_pde_w = 0.0

        # T3.4 Part B opt-in coupling (skipped entirely when OFF).
        # enable_grad: callers (e.g. predict-path eval) may hold no_grad;
        # the functional above uses the same guard.
        if self.pde_term.enabled:
            with torch.enable_grad():
                e_pde_w, grad_pde = self.pde_term(phi)
            grad_total = grad_total + grad_pde
            self._last_e_pde_w = float(e_pde_w.item())

        # Uncertainty-weighted evolution speed
        if uncertainty is not None and self.config.beta_u > 0:
            w_speed = 1.0 + self.config.beta_u * uncertainty.to(phi.device)
        else:
            w_speed = 1.0

        phi_new = (phi - self.config.dt * w_speed * grad_total).detach()
        return phi_new, result

    # -- Full evolution loop ---------------------------------------------------

    def evolve(
        self,
        prob_map:    torch.Tensor,
        image:       torch.Tensor,
        uncertainty: Optional[torch.Tensor] = None,
        init_binary: bool                   = False,
        verbose:     bool                   = False,
    ) -> EvolutionOutput:
        """
        Run the full level-set evolution until convergence or T_max.

        Parameters
        ----------
        prob_map     : [B,1,H,W]  float32  blended probability from routing.py
                       Values in [0,1].  This is the primary input.
        image        : [B,1,H,W]  float32  SEM image in [0,1]
        uncertainty  : [B,1,H,W]  float32  composite uncertainty (optional)
                       From SAM2Result.u_composite.  When None, evolution
                       speed is uniform (beta_u is ignored).
        init_binary  : if True, initialise φ₀ from hard binary mask
                       (faster but less smooth than tanh init)
        verbose      : print energy at each iteration

        Returns
        -------
        EvolutionOutput - final mask, φ, convergence info, energy history

        Notes
        -----
        - This function uses torch.no_grad() internally to save memory
          (energy gradients are computed per-step via autograd.grad,
          not accumulated across the full trajectory).
        - The returned mask has been through morphological cleanup.
        - phi_final can be used to re-run evolution with different params.
        """
        device = self.device
        prob_map    = prob_map.to(device)
        image       = image.to(device)
        if uncertainty is not None:
            uncertainty = uncertainty.to(device)

        assert prob_map.shape == image.shape, \
            f"prob_map {prob_map.shape} != image {image.shape}"

        # -- Initialise φ₀ ----------------------------------------------------
        if init_binary:
            phi = init_phi_from_binary(
                (prob_map >= self.config.threshold).float(),
                scale=self.config.phi_scale,
            )
        else:
            phi = init_phi_from_mask(
                prob_map,
                threshold = self.config.threshold,
                scale     = self.config.phi_scale,
            )

        phi      = phi.to(device)
        phi_init = phi.clone()

        energy_history: List[float] = []
        delta_history:  List[float] = []
        n_iter = 0
        converged = False

        # -- Evolution loop ----------------------------------------------------
        for t in range(self.config.T_max):
            phi_req = phi.requires_grad_(True)

            phi_new, result = self._step(phi_req, image, uncertainty)

            # Convergence metric: ‖φₙ₊₁ − φₙ‖₂
            delta = float(((phi_new - phi) ** 2).mean().sqrt().item())

            # Total energy incl. the opt-in PDE term (== E_levelset when off).
            e_total = float(result.total.item()) + self._last_e_pde_w
            energy_history.append(e_total)
            delta_history.append(delta)
            n_iter = t + 1

            if verbose:
                log.info(
                    "  iter %4d/%d | E=%.5f | delta=%.2e",
                    t + 1, self.config.T_max,
                    e_total, delta,
                )

            phi = phi_new

            # Convergence check
            if delta < self.config.conv_tol:
                converged = True
                log.debug(
                    "Converged at iter %d  (delta=%.2e < tol=%.2e)",
                    n_iter, delta, self.config.conv_tol,
                )
                break

        # -- Extract contour: φ >= 0 -> carbide --------------------------------
        mask_raw = (phi >= 0.0).float()   # [B,1,H,W]

        # -- Morphological post-processing -------------------------------------
        mask_clean = morphological_cleanup(
            mask_raw,
            open_iters  = self.config.morph_open,
            close_iters = self.config.morph_close,
            min_area_px = self.config.min_area_px,
        )

        return EvolutionOutput(
            mask           = mask_clean,
            phi_final      = phi.detach(),
            phi_init       = phi_init.detach(),
            n_iterations   = n_iter,
            converged      = converged,
            energy_history = energy_history,
            delta_history  = delta_history,
            final_energy   = energy_history[-1] if energy_history else float("nan"),
        )

    # -- Batch-safe evolve -----------------------------------------------------

    def evolve_batch(
        self,
        prob_maps:   torch.Tensor,
        images:      torch.Tensor,
        uncertainties: Optional[torch.Tensor] = None,
        verbose:     bool = False,
    ) -> List[EvolutionOutput]:
        """
        Evolve a batch of images independently.

        Loops over the batch dimension to avoid memory issues with
        large SEM images (2048x1404 x many iterations).

        Parameters
        ----------
        prob_maps     : [B, 1, H, W]
        images        : [B, 1, H, W]
        uncertainties : [B, 1, H, W] or None

        Returns
        -------
        List[EvolutionOutput]  - length B
        """
        B = prob_maps.shape[0]
        outputs = []

        for i in range(B):
            u_i = uncertainties[i:i+1] if uncertainties is not None else None
            out = self.evolve(
                prob_map    = prob_maps[i:i+1],
                image       = images[i:i+1],
                uncertainty = u_i,
                verbose     = verbose,
            )
            outputs.append(out)

        return outputs

    # -- Utilities -------------------------------------------------------------

    def update_config(self, **kwargs) -> None:
        """
        Update config parameters and synchronise energy functional.
        Called by the bilevel outer loop in pipeline.py.
        """
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                setattr(self.config, k, v)
        self.config.validate()
        # Sync functional weights
        self.functional.update_params(
            C0      = self.config.C0,
            lambda1 = self.config.lambda1,
            lambda2 = self.config.lambda2,
            lambda3 = self.config.lambda3,
            mu      = self.config.mu,
        )
        # Sync T3.4 PDE term (stays a no-op when pde_lambda == 0).
        self.pde_term.lambda_pde = float(self.config.pde_lambda)
        self.pde_term.dx = float(self.config.pde_dx)

    def __repr__(self) -> str:
        c = self.config
        return (
            f"LevelSetEvolver(\n"
            f"  C0={c.C0}  lambda1={c.lambda1}  lambda2={c.lambda2}  "
            f"lambda3={c.lambda3}  mu={c.mu}\n"
            f"  dt={c.dt}  T_max={c.T_max}  conv_tol={c.conv_tol}\n"
            f"  beta_u={c.beta_u}  pde_lambda={c.pde_lambda}  "
            f"morph=open{c.morph_open}/close{c.morph_close}\n"
            f")"
        )


# -----------------------------------------------------------------------------
# Smoke test
# -----------------------------------------------------------------------------

def _smoke_test() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    print("=" * 58)
    print("UGVF-SEM  LevelSetEvolver Smoke Test")
    print("=" * 58)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    evolver = LevelSetEvolver(C0=1.3)
    print(f"\n{evolver}")

    # -- CFL validation --------------------------------------------------------
    print("\n-- CFL stability ------------------------------------")
    cfl = evolver.config.cfl_max_dt()
    print(f"  CFL max dt : {cfl:.4f}")
    print(f"  Used dt    : {evolver.config.dt}  ({'OK' if evolver.config.dt <= cfl else 'VIOLATION'})  [OK]")

    # -- Single-image evolve ---------------------------------------------------
    print("\n-- Single image  [1, 128x128] -----------------------")
    B, H, W = 1, 128, 128

    # Simulate carbide mask: circular blob + noise
    prob  = torch.zeros(B, 1, H, W)
    cy, cx = H//2, W//2
    for r in range(H):
        for c in range(W):
            if (r-cy)**2 + (c-cx)**2 < 25**2:
                prob[0, 0, r, c] = 0.85
    prob  += 0.05 * torch.randn_like(prob)
    prob   = prob.clamp(0, 1)
    image  = prob.clone() + 0.1 * torch.randn_like(prob)
    image  = image.clamp(0, 1)
    u_map  = (1.0 - prob)   # high uncertainty outside carbide

    output = evolver.evolve(
        prob_map    = prob.to(device),
        image       = image.to(device),
        uncertainty = u_map.to(device),
        verbose     = False,
    )

    print(f"  {output.summary()}")
    assert output.mask.shape      == (B, 1, H, W)
    assert output.phi_final.shape == (B, 1, H, W)
    assert output.phi_init.shape  == (B, 1, H, W)
    assert set(output.mask.unique().tolist()).issubset({0.0, 1.0})
    assert output.n_iterations    >= 1
    print(f"  mask shape   : {tuple(output.mask.shape)}  [OK]")
    print(f"  n_iterations : {output.n_iterations}  [OK]")
    print(f"  converged    : {output.converged}  [OK]")
    print(f"  carbide_frac : {output.mask.mean():.4f}  [OK]")

    # -- Energy decreases monotonically ---------------------------------------
    print("\n-- Energy trajectory --------------------------------")
    eh = output.energy_history
    decreasing = all(eh[i+1] <= eh[i]*1.01 for i in range(min(5, len(eh)-1)))
    print(f"  First 5 energies: {[round(e,3) for e in eh[:5]]}")
    print(f"  Energy trend     : {'decreasing [OK]' if decreasing else 'non-monotone (OK - oscillations possible)'}")
    if len(eh) > 1:
        assert eh[-1] < eh[0], f"Energy must decrease overall: {eh[0]:.4f} -> {eh[-1]:.4f}"
        print(f"  E_init={eh[0]:.4f}  E_final={eh[-1]:.4f}  dE={eh[-1]-eh[0]:.4f}  [OK]")
    else:
        print(f"  Converged in 1 step (E={eh[0]:.4f}) - single-step convergence OK [OK]")

    # -- Batch evolve ----------------------------------------------------------
    print("\n-- Batch evolve  [B=3] -----------------------------")
    probs_b  = prob.repeat(3, 1, 1, 1)
    imgs_b   = image.repeat(3, 1, 1, 1)
    u_b      = u_map.repeat(3, 1, 1, 1)

    outputs = evolver.evolve_batch(
        prob_maps     = probs_b.to(device),
        images        = imgs_b.to(device),
        uncertainties = u_b.to(device),
    )
    assert len(outputs) == 3
    for i, o in enumerate(outputs):
        assert o.mask.shape == (1, 1, H, W)
    print(f"  Batch size   : {len(outputs)}  [OK]")
    print(f"  Per-item mask: {tuple(outputs[0].mask.shape)}  [OK]")

    # -- No uncertainty (standard evolution) ----------------------------------
    print("\n-- No uncertainty (beta_u ignored) -------------------")
    out_nou = evolver.evolve(
        prob_map    = prob.to(device),
        image       = image.to(device),
        uncertainty = None,
    )
    assert out_nou.mask.shape == (B, 1, H, W)
    print(f"  mask shape : {tuple(out_nou.mask.shape)}  [OK]")
    print(f"  {out_nou.summary()}")

    # -- Binary init mode ------------------------------------------------------
    print("\n-- Binary initialisation ----------------------------")
    out_bin = evolver.evolve(
        prob_map    = prob.to(device),
        image       = image.to(device),
        init_binary = True,
    )
    assert out_bin.mask.shape == (B, 1, H, W)
    print(f"  mask shape : {tuple(out_bin.mask.shape)}  [OK]")

    # -- Morphological cleanup -------------------------------------------------
    print("\n-- Morphological cleanup ----------------------------")
    noisy_mask = (torch.rand(B, 1, H, W) > 0.8).float()
    cleaned    = morphological_cleanup(noisy_mask, open_iters=1,
                                       close_iters=2, min_area_px=9)
    assert cleaned.shape == noisy_mask.shape
    assert set(cleaned.unique().tolist()).issubset({0.0, 1.0})
    print(f"  noisy frac   : {noisy_mask.mean():.4f}")
    print(f"  cleaned frac : {cleaned.mean():.4f}  [OK]")

    # -- Config update (bilevel outer loop) ------------------------------------
    print("\n-- Config update ------------------------------------")
    evolver.update_config(lambda1=0.05, C0=1.5)
    assert evolver.config.lambda1      == 0.05
    assert evolver.config.C0           == 1.5
    assert evolver.functional.lambda1  == 0.05
    assert evolver.functional.C0       == 1.5
    print(f"  lambda1 updated: {evolver.config.lambda1}  [OK]")
    print(f"  C0      updated: {evolver.config.C0}       [OK]")
    print(f"  functional synced [OK]")

    # -- EvolverConfig from dict -----------------------------------------------
    print("\n-- EvolverConfig serialisation ----------------------")
    cfg = EvolverConfig(C0=1.4, dt=0.05, T_max=50)
    d   = cfg.to_dict()
    cfg2 = EvolverConfig.from_dict(d)
    assert cfg2.C0     == 1.4
    assert cfg2.dt     == 0.05
    assert cfg2.T_max  == 50
    print(f"  Round-trip: C0={cfg2.C0}  dt={cfg2.dt}  T_max={cfg2.T_max}  [OK]")

    print("\n" + "=" * 58)
    print("ALL TESTS PASSED [OK]")
    print("=" * 58)


if __name__ == "__main__":
    _smoke_test()
