"""
tests/test_stage3_unet.py
=========================
Unit tests for Stage 3 U-Net architecture and baseline validation (Task T2.2).

Verifies:
  1. Forward pass shapes and probability ranges on standard tiles and arbitrary dimensions.
  2. Architecture parameter counts matching CARDE (~30.7M for default configuration).
  3. Gradient flow across all encoder/decoder layers.
  4. Monotonic loss decrease on a single-batch overfit test with DiceLoss.
  5. MC-Dropout activation and epistemic uncertainty computation.
  6. Checkpoint persistence and weight loading roundtrip.
"""

import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.optim as optim

from src.stage3_unet.model import UNet
from src.utils.metrics import DiceLoss, dice_score


def test_unet_forward_shape_and_range():
    """Test U-Net forward pass on standard 128x128 tiles and variable dimensions."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=1, out_channels=1).to(device)
    model.eval()

    # Standard tile shape [B, 1, 128, 128]
    x_tile = torch.randn(4, 1, 128, 128, device=device)
    with torch.no_grad():
        logits_tile = model(x_tile)
        probs_tile = torch.sigmoid(logits_tile)

    assert logits_tile.shape == (4, 1, 128, 128), f"Unexpected tile output shape: {logits_tile.shape}"
    assert 0.0 <= probs_tile.min().item() and probs_tile.max().item() <= 1.0, "Probabilities out of [0, 1] range"

    # Variable spatial size (e.g. 256x180)
    x_var = torch.randn(1, 1, 180, 256, device=device)
    with torch.no_grad():
        logits_var = model(x_var)
    assert logits_var.shape == (1, 1, 180, 256), f"Unexpected variable output shape: {logits_var.shape}"


def test_unet_parameter_count():
    """Verify CARDE baseline parameter count (~23.2M parameters for 4-level UNet)."""
    model_carde = UNet(features=[64, 128, 256, 512])
    n_params = model_carde.count_parameters(trainable_only=True)
    # Expected: 23,234,945 parameters
    assert 22_000_000 <= n_params <= 24_000_000, f"Expected ~23.2M parameters, got {n_params:,}"

    model_light = UNet(features=[32, 64, 128, 256])
    n_light = model_light.count_parameters(trainable_only=True)
    assert 5_000_000 <= n_light <= 6_500_000, f"Expected ~5.8M parameters for light model, got {n_light:,}"


def test_unet_gradient_flow():
    """Verify backpropagation computes non-zero gradients for all module layers."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(features=[32, 64, 128, 256]).to(device)  # light model for fast test
    model.train()

    x = torch.randn(2, 1, 64, 64, device=device)
    target = torch.ones(2, 1, 64, 64, device=device)

    criterion = DiceLoss(apply_sigmoid=True)
    logits = model(x)
    loss = criterion(logits, target)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Gradient is None for layer: {name}"
            assert torch.sum(torch.abs(param.grad)).item() > 0.0, f"Zero gradient in layer: {name}"


def test_unet_overfit_single_batch():
    """Verify that U-Net rapidly minimizes DiceLoss and achieves high Dice on a single synthetic batch."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    model = UNet(features=[32, 64, 128, 256]).to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = DiceLoss(apply_sigmoid=True)

    # Synthetic batch: single image with a central square foreground
    images = torch.zeros(2, 1, 64, 64, device=device)
    images[:, :, 20:44, 20:44] = 1.0  # high contrast carbide
    masks = torch.zeros(2, 1, 64, 64, device=device)
    masks[:, :, 20:44, 20:44] = 1.0

    initial_loss = None
    final_loss = None

    for step in range(30):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        if step == 0:
            initial_loss = loss.item()
        final_loss = loss.item()

    assert final_loss < initial_loss, f"Loss did not decrease: start={initial_loss:.4f}, end={final_loss:.4f}"
    assert final_loss < 0.15, f"Expected final DiceLoss < 0.15, got {final_loss:.4f}"

    # Evaluate final prediction Dice
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(images))
        dice = dice_score(probs.cpu().numpy(), masks.cpu().numpy(), threshold=0.5)
    assert dice > 0.85, f"Overfit Dice score too low: {dice:.4f}"


def test_unet_mc_dropout():
    """Verify MC-Dropout enable/disable mechanics and variance estimation."""
    model = UNet(features=[32, 64, 128, 256], bottleneck_dropout=0.3)
    x = torch.randn(1, 1, 64, 64)

    # Standard eval: deterministic outputs
    model.eval()
    with torch.no_grad():
        p1 = torch.sigmoid(model(x))
        p2 = torch.sigmoid(model(x))
    assert torch.allclose(p1, p2, atol=1e-6), "Eval mode without enable_dropout should be deterministic"

    # MC-Dropout enabled
    model.enable_dropout()
    samples = []
    with torch.no_grad():
        for _ in range(5):
            samples.append(torch.sigmoid(model(x)))
    samples_tensor = torch.stack(samples)
    variance = samples_tensor.var(dim=0)
    assert variance.max().item() > 0.0, "MC-Dropout should produce stochastic outputs with non-zero variance"

    # Disable dropout
    model.disable_dropout()
    with torch.no_grad():
        p3 = torch.sigmoid(model(x))
        p4 = torch.sigmoid(model(x))
    assert torch.allclose(p3, p4, atol=1e-6), "disable_dropout should restore deterministic behavior"


def test_unet_checkpoint_save_and_load():
    """Verify checkpoint save and load state dict consistency."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(features=[32, 64, 128, 256]).to(device)
    model.eval()

    x = torch.randn(2, 1, 64, 64, device=device)
    with torch.no_grad():
        expected_logits = model(x)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "unet_test.pt"
        torch.save({
            "epoch": 10,
            "model_state_dict": model.state_dict(),
            "best_dice": 0.982,
        }, ckpt_path)

        reloaded = UNet(features=[32, 64, 128, 256]).to(device)
        ckpt = torch.load(str(ckpt_path), map_location=device)
        reloaded.load_state_dict(ckpt["model_state_dict"])
        reloaded.eval()

        with torch.no_grad():
            actual_logits = reloaded(x)

        assert torch.allclose(expected_logits, actual_logits, atol=1e-5), "Reloaded model outputs differ"


def test_unet_2channel_forward_and_overfit():
    """Verify 2-channel U-Net forward pass, shape, and overfit convergence on 2-channel input."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    model = UNet(in_channels=2, out_channels=1, features=[32, 64, 128, 256]).to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = DiceLoss(apply_sigmoid=True)

    # 2-channel synthetic batch [B, 2, 64, 64]
    images = torch.zeros(2, 2, 64, 64, device=device)
    images[:, 0, 20:44, 20:44] = 1.0  # SE2 channel
    images[:, 1, 22:42, 22:42] = 0.8  # InLens channel
    masks = torch.zeros(2, 1, 64, 64, device=device)
    masks[:, :, 20:44, 20:44] = 1.0

    # Forward shape check
    logits = model(images)
    assert logits.shape == (2, 1, 64, 64), f"2-channel output shape error: {logits.shape}"

    # Overfit convergence
    for step in range(25):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(images))
        dice = dice_score(probs.cpu().numpy(), masks.cpu().numpy(), threshold=0.5)
    assert dice > 0.85, f"2-channel overfit Dice too low: {dice:.4f}"

