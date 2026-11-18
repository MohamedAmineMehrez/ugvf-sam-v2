"""
tests/test_physics_term.py
===========================
T3.4 Part B — PDE-residual coupling tests (all CPU, seeded).

Verifies:
  1. E_PDE >= 0 and finite.
  2. E_PDE == 0 (to tolerance) for a field exactly satisfying the PDE
     (harmonic analytic solution u = x^2 - y^2; linear tensor field).
  3. Energy-decrease property PRESERVED on the T2.4 synthetic-disk test
     when the term is enabled with small lambda_pde.
  4. CFL/stability checks still pass with the term enabled; no NaN/Inf.
  5. Disabled (lambda_pde = 0) => bitwise-identical behaviour to Stage 4
     without the term (masks, phi, energy history).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from src.stage4_levelset.energy_functional import init_phi_from_mask
from src.stage4_levelset.evolution import EvolverConfig, LevelSetEvolver
from src.stage4_levelset.physics_term import (
    PDEEnergyTerm,
    pde_energy,
    pde_laplacian_residual,
    pde_residual_analytic,
)


def _disk(image_size: int = 64, r: float = 16.0, seed: int = 0):
    torch.manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(image_size), torch.arange(image_size),
                            indexing="ij")
    c = image_size / 2.0
    dist = torch.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    gt = (dist <= r).float().unsqueeze(0).unsqueeze(0)
    image = torch.where(gt > 0.5, 0.85, 0.20)
    image = (image + 0.02 * torch.randn_like(image)).clamp(0, 1)
    return image, gt


# ── 1. Non-negativity ───────────────────────────────────────────────────────

def test_e_pde_nonnegative_and_finite():
    torch.manual_seed(0)
    phi = torch.randn(2, 1, 32, 32)
    e = pde_energy(phi)
    assert torch.isfinite(e).all()
    assert float(e.item()) >= 0.0
    R = pde_laplacian_residual(phi)
    assert R.shape == (2, 1, 30, 30)
    assert torch.isfinite(R).all()


# ── 2. Zero for an exact PDE solution ───────────────────────────────────────

def test_e_pde_zero_for_harmonic_analytic_solution():
    # u(x, y) = x^2 - y^2 is harmonic: ∇²u = 2 - 2 = 0 everywhere.
    xs = torch.linspace(-1.0, 1.0, 24)
    ys = torch.linspace(-1.0, 1.0, 24)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    R = pde_residual_analytic(lambda x, y: x ** 2 - y ** 2,
                              gx.reshape(-1), gy.reshape(-1))
    assert torch.isfinite(R).all()
    assert float(R.abs().max().item()) < 1e-4, \
        f"harmonic field residual must vanish, got {R.abs().max().item():.2e}"


def test_e_pde_zero_for_linear_tensor_field():
    # A linear field has exactly zero Laplacian, including on the
    # bilinear-interpolant path (interpolant reproduces linear fields).
    H = W = 24
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                            torch.arange(W, dtype=torch.float32),
                            indexing="ij")
    phi = (0.7 * xx - 0.4 * yy + 1.3).unsqueeze(0).unsqueeze(0)
    e = pde_energy(phi)
    assert float(e.item()) < 1e-6, \
        f"linear field E_PDE must vanish, got {e.item():.2e}"


def test_e_pde_positive_for_curved_field():
    H = W = 24
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                            torch.arange(W, dtype=torch.float32),
                            indexing="ij")
    phi = (((xx - 12) ** 2 + (yy - 12) ** 2) / 50.0).unsqueeze(0).unsqueeze(0)
    assert float(pde_energy(phi).item()) > 1e-8


# ── 3. Energy decrease preserved (T2.4 synthetic test, small lambda) ────────

def test_energy_decrease_preserved_with_small_lambda():
    image, gt = _disk()
    H = W = 64
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    dist = torch.sqrt((xx - 32.0) ** 2 + (yy - 32.0) ** 2)
    corrupted = (dist <= 22.0).float().unsqueeze(0).unsqueeze(0)
    config = EvolverConfig(
        C0=1.1, dt=0.01, T_max=10, conv_tol=1e-7,
        lambda1=0.01, lambda2=0.001, lambda3=0.05, mu=0.2,
        pde_lambda=1e-4,   # small: stability + descent preserved
    )
    config.validate()  # CFL still enforced
    evolver = LevelSetEvolver(config=config)
    output = evolver.evolve(prob_map=corrupted, image=image)
    eh = output.energy_history
    assert len(eh) >= 5
    assert eh[-1] < eh[0], f"total energy must decrease: {eh[0]:.5f} -> {eh[-1]:.5f}"
    for t in range(len(eh) - 1):
        assert eh[t + 1] <= eh[t] + 1e-6, \
            f"total energy increased at step {t}: {eh[t]:.6f} -> {eh[t+1]:.6f}"
    assert not torch.isnan(output.phi_final).any()
    assert not torch.isinf(output.phi_final).any()


# ── 4. CFL + stability with term enabled ────────────────────────────────────

def test_cfl_and_stability_with_term_enabled():
    config = EvolverConfig(dt=0.08, T_max=15, pde_lambda=1e-4)
    config.validate()  # must not raise: CFL condition unchanged
    image, gt = _disk()
    evolver = LevelSetEvolver(config=config)
    output = evolver.evolve(prob_map=torch.clamp(gt + 0.3, 0, 1), image=image)
    assert all(__import__("math").isfinite(e) for e in output.energy_history)
    assert not torch.isnan(output.mask).any()
    # Invalid configs still rejected.
    with pytest.raises(ValueError, match="violates CFL"):
        EvolverConfig(dt=1.5, mu=0.2, lambda1=0.01).validate()
    with pytest.raises(ValueError, match="pde_lambda"):
        EvolverConfig(pde_lambda=-1.0).validate()


# ── 5. Disabled ⇒ bitwise-identical ─────────────────────────────────────────

def test_disabled_term_is_bitwise_identical():
    torch.manual_seed(11)
    image, gt = _disk()
    prob = torch.clamp(gt + 0.05 * torch.randn_like(gt), 0, 1)
    cfg_off = EvolverConfig(T_max=8, dt=0.05, pde_lambda=0.0)
    cfg_def = EvolverConfig(T_max=8, dt=0.05)  # default is also off
    out_off = LevelSetEvolver(config=cfg_off).evolve(prob_map=prob, image=image)
    out_def = LevelSetEvolver(config=cfg_def).evolve(prob_map=prob, image=image)
    assert torch.equal(out_off.mask, out_def.mask)
    assert torch.equal(out_off.phi_final, out_def.phi_final)
    assert out_off.energy_history == out_def.energy_history
    # Term module itself is a strict no-op when disabled.
    term = PDEEnergyTerm(lambda_pde=0.0)
    assert not term.enabled
    phi = torch.randn(1, 1, 16, 16, requires_grad=True)
    e_w, g = term(phi)
    assert g is None and float(e_w.item()) == 0.0
    # ... and active when enabled.
    term_on = PDEEnergyTerm(lambda_pde=1e-4)
    assert term_on.enabled
    e_w_on, g_on = term_on(phi)
    assert g_on is not None and float(e_w_on.item()) >= 0.0
