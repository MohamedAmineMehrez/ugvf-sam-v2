"""
tests/test_stage4_levelset.py
==============================
Unit tests for Stage 4 Level-Set module (Task T2.4).

Verifies:
  1. CFL condition calculation and enforcement (dt <= h^2 / (4 * max(mu, lambda1))).
  2. Non-negativity of all 5 energy functional terms (data, length, shape, prior, reg).
  3. Correct gradient computation and shape matching without NaNs/Infs.
  4. Monotonic energy functional descent (E_{t+1} <= E_t) across evolution steps.
  5. Zero-NaN and divergence-free evolution on extreme and corrupted initializations.
  6. Compactness prior behavior: penalizing elongated/irregular contours relative to C0.
  7. Uncertainty-guided speed coupling: w_speed = 1 + beta_u * U acceleration.
  8. Morphological post-processing cleanup (speck removal and hole filling).
  9. Multi-sample batch processing integrity.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import numpy as np

from src.stage4_levelset.energy_functional import (
    CarbideEnergyFunctional,
    EnergyResult,
    init_phi_from_mask,
    init_phi_from_binary,
    spatial_gradient,
    gradient_norm,
    curvature,
    heaviside,
    dirac,
)
from src.stage4_levelset.evolution import (
    LevelSetEvolver,
    EvolverConfig,
    EvolutionOutput,
    morphological_cleanup,
)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def synthetic_disk():
    """Create a synthetic image of a bright circular carbide on dark matrix."""
    H, W = 64, 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    cx, cy, r = 32.0, 32.0, 16.0
    dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    
    # Ground truth binary mask
    gt_mask = (dist <= r).float().unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    
    # Synthetic SEM image: inside=0.85, outside=0.20 + slight noise
    image = torch.where(gt_mask > 0.5, 0.85, 0.20)
    image = image + 0.02 * torch.randn_like(image)
    image = torch.clamp(image, 0.0, 1.0)
    
    return image, gt_mask


# -----------------------------------------------------------------------------
# 1. CFL Condition Tests
# -----------------------------------------------------------------------------

def test_cfl_max_timestep_calculation():
    """Verify CFL condition formula: dt_max = h^2 / (4 * max(mu, lambda1))."""
    # Default: mu=0.2, lambda1=0.01, h=1.0 -> max_dt = 1.0 / (4 * 0.2) = 1.25
    config = EvolverConfig(mu=0.2, lambda1=0.01)
    expected_cfl = 1.0 / (4.0 * 0.2)
    assert abs(config.cfl_max_dt(h=1.0) - expected_cfl) < 1e-5

    # Case where lambda1 > mu: lambda1=0.5, mu=0.1 -> max_dt = 1.0 / (4 * 0.5) = 0.5
    config2 = EvolverConfig(mu=0.1, lambda1=0.5)
    assert abs(config2.cfl_max_dt(h=1.0) - 0.5) < 1e-4

    # Validation passes when dt <= max_dt
    config_valid = EvolverConfig(dt=0.1, mu=0.2, lambda1=0.01)
    config_valid.validate()  # Should not raise

    # Validation raises ValueError when dt > max_dt
    config_invalid = EvolverConfig(dt=1.5, mu=0.2, lambda1=0.01)
    with pytest.raises(ValueError, match="violates CFL condition"):
        config_invalid.validate()


# -----------------------------------------------------------------------------
# 2. Energy Functional Non-negativity and Composition
# -----------------------------------------------------------------------------

def test_energy_terms_non_negativity(synthetic_disk):
    """Verify that all five energy terms are non-negative and finite."""
    image, gt_mask = synthetic_disk
    phi = init_phi_from_mask(gt_mask)
    
    functional = CarbideEnergyFunctional(
        C0=1.2,
        lambda1=0.02,
        lambda2=0.005,
        lambda3=0.15,
        mu=0.2,
    )
    result = functional(phi, image)
    
    assert isinstance(result, EnergyResult)
    assert result.e_data.item() >= -1e-6, "Data fidelity term must be non-negative"
    assert result.e_length.item() >= -1e-6, "Length term must be non-negative"
    assert result.e_shape.item() >= -1e-6, "Shape curvature term must be non-negative"
    assert result.e_prior.item() >= -1e-6, "Compactness prior term must be non-negative"
    assert result.e_reg.item() >= -1e-6, "Distance regularisation term must be non-negative"
    
    # Check linear combination matches
    expected_total = (
        result.e_data
        + functional.lambda1 * result.e_length
        + functional.lambda2 * result.e_shape
        + functional.lambda3 * result.e_prior
        + functional.mu * result.e_reg
    )
    assert torch.isclose(result.total, expected_total, atol=1e-5), "Total energy must match weighted sum"


def test_energy_gradient_validity(synthetic_disk):
    """Verify gradient dE/dphi has correct shape, is non-zero, and contains no NaNs/Infs."""
    image, gt_mask = synthetic_disk
    phi = init_phi_from_mask(gt_mask)
    
    functional = CarbideEnergyFunctional(C0=1.3)
    result = functional(phi, image)
    
    assert result.grad.shape == phi.shape, "Gradient shape must match phi shape"
    assert not torch.isnan(result.grad).any(), "Gradient must not contain NaNs"
    assert not torch.isinf(result.grad).any(), "Gradient must not contain Infs"
    assert result.grad.abs().sum() > 0.0, "Gradient must be non-zero"


# -----------------------------------------------------------------------------
# 3. Monotonic Energy Functional Descent
# -----------------------------------------------------------------------------

def test_monotonic_energy_decrease(synthetic_disk):
    """Verify monotonic energy decrease on a corrupted initial mask."""
    image, gt_mask = synthetic_disk
    
    # Corrupt mask by dilation
    H, W = 64, 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    dist = torch.sqrt((xx - 32.0) ** 2 + (yy - 32.0) ** 2)
    corrupted_mask = (dist <= 22.0).float().unsqueeze(0).unsqueeze(0)
    
    # Use dt=0.01 well within CFL limit for strict monotonic gradient descent
    config = EvolverConfig(
        C0=1.1,
        dt=0.01,
        T_max=10,
        conv_tol=1e-7,
        lambda1=0.01,
        lambda2=0.001,
        lambda3=0.05,
        mu=0.2,
    )
    evolver = LevelSetEvolver(config=config)
    output = evolver.evolve(prob_map=corrupted_mask, image=image)
    
    energy_hist = output.energy_history
    assert len(energy_hist) >= 5, "Evolution should run for several steps"
    
    # Total energy at end must be strictly less than initial
    assert energy_hist[-1] < energy_hist[0], (
        f"Final energy ({energy_hist[-1]:.5f}) must be less than initial ({energy_hist[0]:.5f})"
    )
    
    # Verify non-increasing behavior across steps: E_{t+1} <= E_t + tolerance
    for t in range(len(energy_hist) - 1):
        assert energy_hist[t+1] <= energy_hist[t] + 1e-6, (
            f"Energy increased at step {t}: {energy_hist[t]:.6f} -> {energy_hist[t+1]:.6f}"
        )


# -----------------------------------------------------------------------------
# 4. Zero NaN and Divergence-Free Stability
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("corrupt_type", ["dilated", "eroded", "noisy_box", "extreme_prob"])
def test_divergence_free_evolution(synthetic_disk, corrupt_type):
    """Verify evolution never diverges or produces NaNs across corrupted initializations."""
    image, gt_mask = synthetic_disk
    H, W = 64, 64
    
    if corrupt_type == "dilated":
        prob = torch.clamp(gt_mask + 0.3, 0.0, 1.0)
    elif corrupt_type == "eroded":
        prob = (gt_mask * 0.7)
    elif corrupt_type == "noisy_box":
        prob = torch.zeros((1, 1, H, W))
        prob[:, :, 20:44, 20:44] = 0.9
        prob = torch.clamp(prob + 0.1 * torch.randn(1, 1, H, W), 0.0, 1.0)
    elif corrupt_type == "extreme_prob":
        prob = torch.rand(1, 1, H, W)
        
    config = EvolverConfig(T_max=15, dt=0.08, conv_tol=1e-6)
    evolver = LevelSetEvolver(config=config)
    output = evolver.evolve(prob_map=prob, image=image)
    
    assert not torch.isnan(output.phi_final).any(), f"NaN in phi_final for {corrupt_type}"
    assert not torch.isinf(output.phi_final).any(), f"Inf in phi_final for {corrupt_type}"
    assert not torch.isnan(output.mask).any(), f"NaN in mask for {corrupt_type}"
    assert all(not np.isnan(e) and not np.isinf(e) for e in output.energy_history)


# -----------------------------------------------------------------------------
# 5. Compactness Prior Penalization
# -----------------------------------------------------------------------------

def test_compactness_prior_behavior():
    """Verify E_prior penalizes non-compact shapes more than compact circular shapes."""
    import scipy.ndimage as ndi
    H, W = 64, 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    
    # 1. Compact shape: circle of radius 14 (signed distance function)
    dist_c = torch.sqrt((xx - 32.0)**2 + (yy - 32.0)**2).numpy()
    sdf_circle = 14.0 - dist_c
    phi_circle = torch.from_numpy(sdf_circle).float().unsqueeze(0).unsqueeze(0)
    
    # 2. Elongated shape: thin strip with high perimeter/area ratio (signed distance function)
    mask_s = np.zeros((H, W), dtype=bool)
    mask_s[30:34, 10:54] = True
    dist_in = ndi.distance_transform_edt(mask_s)
    dist_out = ndi.distance_transform_edt(~mask_s)
    sdf_strip = dist_in - dist_out
    phi_elongated = torch.from_numpy(sdf_strip).float().unsqueeze(0).unsqueeze(0)
    
    image = torch.full((1, 1, H, W), 0.5)
    functional = CarbideEnergyFunctional(C0=1.0)  # C0 = 1.0 corresponds to ideal circle
    
    res_circle = functional(phi_circle, image)
    res_elongated = functional(phi_elongated, image)
    
    # Prior penalty for elongated shape must be significantly higher than for circle
    assert res_elongated.e_prior.item() > res_circle.e_prior.item(), (
        f"Elongated prior ({res_elongated.e_prior.item():.4f}) must be greater than "
        f"circle prior ({res_circle.e_prior.item():.4f})"
    )


# -----------------------------------------------------------------------------
# 6. Uncertainty-Guided Speed Coupling
# -----------------------------------------------------------------------------

def test_uncertainty_speed_coupling(synthetic_disk):
    """Verify that regions with high uncertainty experience proportionally faster evolution."""
    image, gt_mask = synthetic_disk
    phi = init_phi_from_mask(gt_mask)
    
    # Setup evolver with beta_u = 1.0
    config = EvolverConfig(beta_u=1.0, dt=0.05)
    evolver = LevelSetEvolver(config=config)
    
    # Step with zero uncertainty (w_speed = 1.0 everywhere)
    u_zero = torch.zeros_like(image)
    phi_step_zero, _ = evolver._step(phi.clone().requires_grad_(True), image, u_zero)
    delta_zero = (phi - phi_step_zero).abs()
    
    # Step with maximum uncertainty (w_speed = 1 + 1.0 * 1.0 = 2.0 everywhere)
    u_max = torch.ones_like(image)
    phi_step_max, _ = evolver._step(phi.clone().requires_grad_(True), image, u_max)
    delta_max = (phi - phi_step_max).abs()
    
    # Change under u_max should be exactly double change under u_zero
    ratio = delta_max / (delta_zero + 1e-8)
    # Check pixels where gradient is non-trivial
    active_mask = delta_zero > 1e-4
    if active_mask.any():
        mean_ratio = ratio[active_mask].mean().item()
        assert abs(mean_ratio - 2.0) < 1e-2, (
            f"Expected uncertainty speed multiplier of 2.0, got {mean_ratio:.3f}"
        )


# -----------------------------------------------------------------------------
# 7. Morphological Cleanup
# -----------------------------------------------------------------------------

def test_morphological_cleanup():
    """Verify that isolated noise specks are removed and holes are filled."""
    mask = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    # Add a main component (20x20 block)
    mask[:, :, 20:40, 20:40] = 1.0
    # Add a 2x2 hole inside
    mask[:, :, 28:30, 28:30] = 0.0
    # Add isolated 1-pixel and 2-pixel noise specks
    mask[:, :, 5, 5] = 1.0
    mask[:, :, 50, 10:12] = 1.0
    
    cleaned = morphological_cleanup(mask, open_iters=1, close_iters=2, min_area_px=9)
    
    # Specks should be removed
    assert cleaned[:, :, 5, 5].item() == 0.0
    assert (cleaned[:, :, 50, 10:12] == 0.0).all()
    
    # Hole inside main component should be filled
    assert (cleaned[:, :, 28:30, 28:30] == 1.0).all()
    
    # Main component should remain intact
    assert cleaned[:, :, 22:38, 22:38].mean().item() == 1.0


# -----------------------------------------------------------------------------
# 8. Batch Safe Evolution
# -----------------------------------------------------------------------------

def test_batch_safe_evolution(synthetic_disk):
    """Verify multi-sample batch processing integrity."""
    image, gt_mask = synthetic_disk
    # Create batch of 2
    batch_image = torch.cat([image, image], dim=0)
    batch_prob = torch.cat([gt_mask, gt_mask], dim=0)
    
    evolver = LevelSetEvolver(config=EvolverConfig(T_max=10, dt=0.08))
    
    # 1. Test evolve_batch (returns list of EvolutionOutput per item)
    batch_outs = evolver.evolve_batch(batch_prob, batch_image)
    assert len(batch_outs) == 2
    assert batch_outs[0].mask.shape == (1, 1, 64, 64)
    assert batch_outs[1].mask.shape == (1, 1, 64, 64)
    assert not torch.isnan(batch_outs[0].mask).any()

    # 2. Test direct tensor batch evolution [2, 1, 64, 64]
    out = evolver.evolve(batch_prob, batch_image)
    assert out.mask.shape == (2, 1, 64, 64)
    assert out.phi_final.shape == (2, 1, 64, 64)
    assert not torch.isnan(out.mask).any()
