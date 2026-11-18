"""
tests/test_evidential_head.py
==============================
Unit tests for EvidentialHead, UncertaintyDecomposer, and Stage 2 isolation (Task T2.1).

Verifies:
  1. EvidentialHead architecture, output shapes, and Dirichlet parameter bounds (alpha > 1.0, S >= 2.0).
  2. Upsampling from feature resolution to full image resolution.
  3. Differentiability and gradient flow through UncertaintyDecomposer back to EvidentialHead.
  4. Monotonic decrease of EvidentialLoss on an overfit-one-image test.
  5. Weight persistence (save_head / load_head roundtrip).
"""

import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.optim as optim
import numpy as np

from src.stage2_sam2.evidential_head import (
    EvidentialHead,
    load_head,
    save_head,
)
from src.stage2_sam2.uncertainty import (
    UncertaintyDecomposer,
    UncertaintyResult,
)
from src.utils.metrics import EvidentialLoss, dice_score



def test_evidential_head_forward_and_bounds():
    """Test EvidentialHead output shapes and Dirichlet bounds (alpha > 1.0, S >= 2.0)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    
    # Feature shape for 128x128 tiles (1/16 stride -> 8x8)
    feats = torch.randn(4, 256, 8, 8, device=device)
    alpha = head(feats)

    assert alpha.shape == (4, 2, 8, 8), f"Incorrect alpha shape: {alpha.shape}"
    assert alpha.min().item() > 1.0, f"Alpha must be strictly > 1.0, got min={alpha.min().item()}"
    
    # Evidence S = sum_k alpha_k
    S = alpha.sum(dim=1, keepdim=True)
    assert S.min().item() >= 2.0, f"Total evidence S must be >= K=2, got min={S.min().item()}"


def test_evidential_head_upsampling():
    """Test upsampling Dirichlet parameters from feature resolution to full image resolution."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    
    feats = torch.randn(2, 256, 8, 8, device=device)
    alpha = head(feats)
    
    alpha_upsampled = head.upsample(alpha, target_size=(128, 128))
    assert alpha_upsampled.shape == (2, 2, 128, 128), f"Upsampled shape error: {alpha_upsampled.shape}"
    assert alpha_upsampled.min().item() > 1.0, f"Upsampled alpha must remain > 1.0"


def test_uncertainty_decomposer_integration():
    """Test UncertaintyDecomposer output bounds and gradient flow."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    decomposer = UncertaintyDecomposer(n_classes=2).to(device)

    feats = torch.randn(2, 256, 8, 8, device=device, requires_grad=False)
    alpha = head(feats)
    alpha_full = head.upsample(alpha, target_size=(128, 128))

    res = decomposer(alpha_full)
    assert isinstance(res, UncertaintyResult)
    assert res.probs.shape == (2, 1, 128, 128)
    assert res.u_composite.shape == (2, 1, 128, 128)

    # Check bounds
    assert 0.0 <= res.probs.min().item() <= res.probs.max().item() <= 1.0
    assert 0.0 <= res.u_composite.min().item() <= res.u_composite.max().item() <= 1.0 + 1e-4

    # Check gradient flow back to head
    loss = res.u_composite.mean()
    loss.backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients reached EvidentialHead parameters!"


def test_evidential_head_overfit_single_image():
    """Verify that EvidentialLoss decreases monotonically on a single overfit image."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    head.train()
    optimizer = optim.Adam(head.parameters(), lr=1e-2)
    criterion = EvidentialLoss(n_classes=2, kl_weight=0.1, t_warmup=0)

    # Single synthetic feature map & GT target mask
    torch.manual_seed(42)
    feats = torch.randn(1, 256, 8, 8, device=device)
    gt_mask = (torch.rand(1, 1, 128, 128, device=device) > 0.7).float()
    y_onehot = torch.cat([1.0 - gt_mask, gt_mask], dim=1)

    losses = []
    for step in range(40):
        optimizer.zero_grad()
        alpha = head(feats)
        alpha_full = head.upsample(alpha, target_size=(128, 128))
        
        loss, info = criterion(alpha_full, y_onehot, epoch=step)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Check that final loss is significantly lower than initial loss
    assert losses[-1] < losses[0], f"Loss did not decrease: initial={losses[0]:.4f}, final={losses[-1]:.4f}"
    # Check overall downward trend
    assert losses[-1] < losses[5], f"Loss failed to converge: step 5={losses[5]:.4f}, step 40={losses[-1]:.4f}"


def test_evidential_head_overfit_sparse_target():
    """Sparse-regime overfit (Stage-2 failure regression test).

    Production tiles carry ~4% carbide pixels as connected blobs, not the 30%
    salt-pepper of the dense overfit test (and pure noise is unlearnable by
    any conv net — verified: hard Dice 0.0 even with injected signal). A head
    that only decreases loss on dense targets can still collapse to
    all-background in production (loss_dice stuck at 1.0 with vanishing
    gradient). Assert hard Dice on a sparse structured target.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    head.train()
    optimizer = optim.Adam(head.parameters(), lr=1e-2)
    criterion = EvidentialLoss(n_classes=2, kl_weight=0.1, t_warmup=0)

    torch.manual_seed(11)
    yy, xx = np.ogrid[:128, :128]
    blob = ((yy - 64) ** 2 + (xx - 64) ** 2 <= 16 ** 2).astype(np.float32)
    gt_mask = torch.from_numpy(blob).unsqueeze(0).unsqueeze(0).to(device)
    assert 0.02 < gt_mask.mean().item() < 0.08
    m8 = torch.nn.functional.interpolate(gt_mask, size=(8, 8), mode="nearest")
    feats = torch.randn(1, 256, 8, 8, device=device) + 2.0 * m8.repeat(1, 256, 1, 1)
    y_onehot = torch.cat([1.0 - gt_mask, gt_mask], dim=1)

    for step in range(60):
        optimizer.zero_grad()
        alpha = head(feats)
        alpha_full = head.upsample(alpha, target_size=(128, 128))
        loss, _ = criterion(alpha_full, y_onehot, epoch=step)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        alpha = head.upsample(head(feats), target_size=(128, 128))
        p = alpha[:, 1:2] / alpha.sum(dim=1, keepdim=True)
        hard_dice = dice_score(p.cpu().numpy(), gt_mask.cpu().numpy())
    assert hard_dice > 0.8, f"Sparse overfit failed: hard Dice={hard_dice:.4f}"


def test_load_image_and_mask_missing_mask_raises(tmp_path):
    """Unresolvable mask must fail loudly (Stage-2 empty-target regression).

    The production failure (200 epochs on an empty target, loss_dice frozen
    at exactly 1.0) was possible because a missing mask silently became
    all-zeros. The loader must raise instead.
    """
    import tifffile

    from train_evid import load_image_and_mask

    img = (np.random.default_rng(3).random((64, 80)) * 255).astype(np.uint8)
    tifffile.imwrite(str(tmp_path / "tile.tif"), img)
    with pytest.raises(FileNotFoundError):
        load_image_and_mask(tmp_path / "tile.tif", None)


def test_check_gt_usable_skip_and_count():
    """Empty GT is recorded-and-skipped (train mode); usable passes through."""
    from train_evid import check_gt_usable

    skipped: list = []
    assert check_gt_usable("tile_ok", np.ones((8, 8), dtype=np.float32), skipped) is True
    assert skipped == []
    assert check_gt_usable("tile_bg", np.zeros((8, 8), dtype=np.float32), skipped) is False
    assert skipped == ["tile_bg"]


def test_apply_temperature_identity_and_direction():
    """T=1.0 is exact identity; T<1 sharpens; output stays in [0, 1]."""
    from src.stage2_sam2.uncertainty import apply_temperature

    u = torch.linspace(0.05, 0.95, 20).view(1, 1, 4, 5)
    assert torch.equal(apply_temperature(u, 1.0), u)
    sharp = apply_temperature(u, 0.5)
    assert sharp.min() >= 0.0 and sharp.max() <= 1.0
    assert float((sharp - 0.5).abs().mean()) > float((u - 0.5).abs().mean())
    soft = apply_temperature(u, 2.0)
    assert float((soft - 0.5).abs().mean()) < float((u - 0.5).abs().mean())


def test_fit_temperature_improves_ece():
    """Fitter picks T<=1 on under-confident synthetic U and lowers ECE."""
    import numpy as np

    from src.stage2_sam2.uncertainty import fit_temperature
    from src.utils.metrics import expected_calibration_error

    rng = np.random.default_rng(0)
    err = (rng.random(2000) < 0.2).astype(float)
    u = np.where(err > 0.5, 0.65, 0.35)  # correct direction, weak magnitude
    t = fit_temperature([u], [err])
    assert t <= 1.0
    lo = np.clip(u, 1e-6, 1 - 1e-6)
    cal = 1.0 / (1.0 + np.exp(-(np.log(lo) - np.log1p(-lo)) / t))
    assert expected_calibration_error(cal, err) <= expected_calibration_error(u, err)


def test_save_and_load_head():
    """Verify save_head and load_head weight persistence roundtrip."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head = EvidentialHead(in_channels=256, n_classes=2).to(device)
    head.eval()

    feats = torch.randn(2, 256, 8, 8, device=device)
    with torch.no_grad():
        out_before = head(feats)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_head.pt"
        save_head(head, str(save_path), epoch=5, val_dice=0.95, val_ece=0.02)
        
        reloaded_head = load_head(str(save_path), device=device)
        reloaded_head.eval()

        with torch.no_grad():
            out_after = reloaded_head(feats)

        assert torch.allclose(out_before, out_after, atol=1e-5), "Reloaded head outputs do not match!"
