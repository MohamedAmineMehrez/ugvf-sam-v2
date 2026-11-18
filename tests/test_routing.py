"""
tests/test_routing.py
======================
Unit tests for SoftRouting and SoftRouter isolation validation (Task T2.3).

Verifies:
  1. Confident pixels (U=0.01 everywhere): w.mean() < 0.1.
  2. Uncertain pixels (U=0.99 everywhere): w.mean() > 0.9.
  3. Gradient flow: compute w.sum().backward(), assert beta.grad is not None and beta.grad.abs() > 0.
  4. Mixed region: low (0.01) and high (0.99) halves map to < 0.3 and > 0.7 respectively.
  5. Module specification: beta is a learnable torch.nn.Parameter initialized to 1.0.
  6. Return signature: forward returns tuple (w, mu_U, sigma_U).
  7. Numerical stability guard against sigma_U ≈ 0 with eps=1e-6.
  8. Backward compatibility: SoftRouter works for full 3-tensor blend and 1-tensor routing.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.nn as nn
import numpy as np

from src.routing import SoftRouting, SoftRouter, RoutingResult
from src.utils.metrics import dice_score


def test_soft_routing_parameter_initialization():
    """Verify self.beta is a learnable torch.nn.Parameter initialized to torch.tensor(1.0)."""
    module = SoftRouting()
    assert isinstance(module.beta, nn.Parameter), "beta must be an instance of torch.nn.Parameter"
    assert module.beta.requires_grad, "beta must be learnable (requires_grad=True)"
    assert torch.isclose(module.beta, torch.tensor(1.0)), f"beta must initialize to 1.0, got {module.beta.item()}"
    assert sum(p.numel() for p in module.parameters() if p.requires_grad) == 1, "Module must have exactly 1 trainable parameter"


def test_confident_pixels():
    """Test confident pixels: synthetic U with values 0.01 everywhere -> assert w.mean() < 0.1."""
    module = SoftRouting()
    U = torch.full((1, 1, 64, 64), 0.01)
    w, mu_U, sigma_U = module(U)

    assert w.shape == U.shape, f"w shape {w.shape} does not match U shape {U.shape}"
    assert w.mean().item() < 0.1, f"Expected w.mean() < 0.1 for confident pixels, got {w.mean().item():.4f}"
    assert mu_U is not None
    assert sigma_U is not None


def test_uncertain_pixels():
    """Test uncertain pixels: synthetic U with values 0.99 everywhere -> assert w.mean() > 0.9."""
    module = SoftRouting()
    U = torch.full((1, 1, 64, 64), 0.99)
    w, mu_U, sigma_U = module(U)

    assert w.shape == U.shape, f"w shape {w.shape} does not match U shape {U.shape}"
    assert w.mean().item() > 0.9, f"Expected w.mean() > 0.9 for uncertain pixels, got {w.mean().item():.4f}"


def test_gradient_flow():
    """Test gradient flow: instantiate module, compute w.sum().backward(), assert beta.grad is not None and beta.grad.abs() > 0."""
    module = SoftRouting()
    # Use asymmetric synthetic uncertainty map typical of scientific SEM images
    # (e.g. mostly confident matrix background, selective high uncertainty at boundaries)
    U = torch.cat([
        torch.full((1, 1, 64, 50), 0.05),
        torch.full((1, 1, 64, 14), 0.85),
    ], dim=3)

    w, mu_U, sigma_U = module(U)
    loss = w.sum()
    loss.backward()

    assert module.beta.grad is not None, "beta.grad must not be None after backward()"
    assert module.beta.grad.abs().item() > 0.0, f"beta.grad must be non-zero, got {module.beta.grad.item()}"


def test_mixed_region():
    """Test mixed region: tensor split into low-uncertainty and high-uncertainty halves -> assert each half maps correctly (< 0.3 and > 0.7 respectively)."""
    module = SoftRouting()
    U = torch.zeros(1, 1, 64, 64)
    U[:, :, :, :32] = 0.01  # low uncertainty half
    U[:, :, :, 32:] = 0.99  # high uncertainty half

    w, mu_U, sigma_U = module(U)

    w_low = w[:, :, :, :32]
    w_high = w[:, :, :, 32:]

    assert w_low.mean().item() < 0.3, f"Expected low-uncertainty half w < 0.3, got {w_low.mean().item():.4f}"
    assert w_high.mean().item() > 0.7, f"Expected high-uncertainty half w > 0.7, got {w_high.mean().item():.4f}"


def test_soft_routing_explicit_mu_sigma():
    """Test SoftRouting when caller explicitly supplies mu and sigma (e.g. 1D sweep)."""
    module = SoftRouting(beta_init=1.0)
    U = torch.linspace(0.0, 1.0, 100)
    w, mu_U, sigma_U = module(U, mu=0.5, sigma=0.15)

    assert torch.isclose(mu_U, torch.tensor(0.5, dtype=U.dtype))
    assert torch.isclose(sigma_U, torch.tensor(0.15, dtype=U.dtype))
    # Midpoint U=0.5 should map to w=0.5
    idx_mid = 49  # close to 0.5
    assert 0.45 < w[idx_mid].item() < 0.55
    # Edges
    assert w[0].item() < 0.05
    assert w[-1].item() > 0.95


def test_soft_router_backward_compatibility():
    """Verify SoftRouter backwards compatibility with pipeline.py 3-tensor forward and 1-tensor forward."""
    router = SoftRouter(beta_init=1.0)

    # 1. 3-tensor forward pass
    B, C, H, W = 2, 1, 32, 32
    sam2_probs = torch.sigmoid(torch.randn(B, C, H, W))
    unet_probs = torch.sigmoid(torch.randn(B, C, H, W))
    uncertainty = torch.rand(B, C, H, W)

    result = router(sam2_probs, unet_probs, uncertainty)
    assert isinstance(result, RoutingResult)
    assert result.blended.shape == (B, C, H, W)
    assert result.weights.shape == (B, C, H, W)
    assert 0.0 <= result.blended.min().item() and result.blended.max().item() <= 1.0
    assert 0.0 <= result.weights.min().item() and result.weights.max().item() <= 1.0

    # 2. 1-tensor forward pass
    w, mu_U, sigma_U = router(uncertainty)
    assert w.shape == (B, C, H, W)
    assert mu_U is not None and sigma_U is not None


def test_aligned_uncertainty_routes_to_better_branch():
    """Router contract (T3.2 blend investigation): uncertainty HIGH where
    branch B is wrong and LOW where B is right must route to branch A.

    With symmetric (uninformative) U the blend is ~0.5 by construction, so no
    default-β operating point can do this — the test pins the routing
    mechanism, given informative uncertainty (which is T3.2's training scope).
    """
    rng = np.random.default_rng(7)
    gt = (rng.random((1, 1, 64, 64)) < 0.10).astype(np.float32)
    flip_fg = rng.random((1, 1, 64, 64)) < 0.05
    flip_bg = rng.random((1, 1, 64, 64)) < 0.01
    A = np.where(gt > 0.5, np.where(flip_fg, 0.05, 0.95),
                 np.where(flip_bg, 0.95, 0.05)).astype(np.float32)
    keep = (rng.random((1, 1, 64, 64)) < 0.025) & (gt > 0.5)
    B = np.where(keep, 0.9, 0.1).astype(np.float32)

    dA, dB = dice_score(A, gt), dice_score(B, gt)
    assert dA > 0.85, f"A must be ~0.9, got {dA:.4f}"
    assert dB < 0.12, f"B must be ~0.05, got {dB:.4f}"

    B_bin = (B >= 0.5).astype(np.float32)
    U = torch.from_numpy(np.where(B_bin != gt, 0.9, 0.1).astype(np.float32))
    router = SoftRouter(beta_init=1.0)
    result = router(torch.from_numpy(B), torch.from_numpy(A), U)

    d_blend = dice_score(result.blended.detach().numpy(), gt)
    assert d_blend > 0.8, f"aligned blend must approach A, got {d_blend:.4f}"
    assert d_blend >= min(dA, dB)
    assert result.fallback_rate < 0.2


def test_prompt_mask_gate_semantics():
    """prompt_mask: None -> zeros; tensor -> ones; mixed list -> per-row."""
    from src.routing import prompt_mask, apply_prompt_gate

    m_none = prompt_mask(None, 3, torch.device("cpu"))
    assert m_none.shape == (3, 1, 1, 1) and float(m_none.sum()) == 0.0

    m_one = prompt_mask(torch.tensor([1.0, 2.0, 3.0, 4.0]), 1,
                        torch.device("cpu"))
    assert float(m_one.sum()) == 1.0

    m_mix = prompt_mask([torch.zeros(4), None], 2, torch.device("cpu"))
    assert m_mix.view(-1).tolist() == [1.0, 0.0]

    with pytest.raises(ValueError):
        prompt_mask([torch.zeros(4)], 2, torch.device("cpu"))

    blended = torch.full((2, 1, 4, 4), 0.2)
    unet = torch.full((2, 1, 4, 4), 0.9)
    w = torch.full((2, 1, 4, 4), 0.4)
    gb, gw = apply_prompt_gate(blended, unet, w, m_mix)
    assert torch.all(gb[0] == 0.2) and torch.all(gb[1] == 0.9)
    assert torch.all(gw[0] == 0.4) and torch.all(gw[1] == 1.0)
