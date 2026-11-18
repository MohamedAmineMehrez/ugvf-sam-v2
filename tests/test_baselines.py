"""
tests/test_baselines.py
=======================
Unit tests for UGVF-SEM baseline models (Task T4).

Verifies:
  1. Each new architecture instantiates and overfits a single synthetic tile.
  2. SegSEM quality-check correctly accepts clean masks and rejects:
     (a) fragmented, (b) low-confidence, (c) wrong-geometry masks.
  3. Evaluation harness metrics match hand-computed values on a tiny fixture.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
import torch.optim as optim

from src.utils.metrics import DiceLoss, dice_score, iou_score


# ─────────────────────────────────────────────────────────────────────────────
# 1. Architecture instantiation and overfit tests
# ─────────────────────────────────────────────────────────────────────────────

class TestAttentionUNet:
    """Attention U-Net baseline tests."""

    def test_forward_shape(self):
        from src.baselines.attention_unet import AttentionUNet
        model = AttentionUNet(in_channels=2, out_channels=1)
        model.eval()
        x = torch.randn(2, 2, 128, 128)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1, 128, 128)

    def test_parameter_count(self):
        from src.baselines.attention_unet import AttentionUNet
        model = AttentionUNet(in_channels=2, out_channels=1)
        n = model.count_parameters()
        assert 20_000_000 <= n <= 28_000_000, f"Expected ~24M params, got {n:,}"

    def test_overfit_single_tile(self):
        from src.baselines.attention_unet import AttentionUNet
        torch.manual_seed(42)
        model = AttentionUNet(in_channels=2, out_channels=1)
        opt = optim.Adam(model.parameters(), lr=1e-3)
        criterion = DiceLoss(apply_sigmoid=True)

        images = torch.zeros(2, 2, 64, 64)
        images[:, :, 20:44, 20:44] = 1.0
        masks = torch.zeros(2, 1, 64, 64)
        masks[:, :, 20:44, 20:44] = 1.0

        for _ in range(50):
            opt.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(images))
            d = dice_score(probs.numpy(), masks.numpy(), threshold=0.5)
        assert d > 0.85, f"AttentionUNet overfit Dice too low: {d:.4f}"


class TestDeepLabV3Plus:
    """DeepLabV3+ baseline tests."""

    def test_forward_shape(self):
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
        model.eval()
        x = torch.randn(2, 2, 128, 128)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 1, 128, 128)

    def test_parameter_count(self):
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
        n = model.count_parameters()
        assert 10_000_000 <= n <= 20_000_000, f"Expected ~16M params, got {n:,}"

    def test_overfit_single_tile(self):
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        torch.manual_seed(42)
        model = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
        opt = optim.Adam(model.parameters(), lr=1e-3)
        criterion = DiceLoss(apply_sigmoid=True)

        images = torch.zeros(2, 2, 64, 64)
        images[:, :, 20:44, 20:44] = 1.0
        masks = torch.zeros(2, 1, 64, 64)
        masks[:, :, 20:44, 20:44] = 1.0

        for _ in range(50):
            opt.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(images))
            d = dice_score(probs.numpy(), masks.numpy(), threshold=0.5)
        assert d > 0.85, f"DeepLabV3+ overfit Dice too low: {d:.4f}"


class TestSauvolaThreshold:
    """Sauvola thresholding baseline tests."""

    def test_forward_shape(self):
        from src.baselines.sauvola import SauvolaThreshold
        model = SauvolaThreshold(window_size=25, k=0.2)
        x = torch.randn(2, 2, 128, 128)
        out = model(x)
        assert out.shape == (2, 1, 128, 128)

    def test_output_binary(self):
        from src.baselines.sauvola import SauvolaThreshold
        model = SauvolaThreshold(window_size=25, k=0.2)
        x = torch.randn(4, 2, 128, 128)
        out = model(x)
        unique_vals = set(out.unique().tolist())
        assert unique_vals <= {0.0, 1.0}, f"Output not binary: {unique_vals}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. SegSEM quality-check tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSegSEMQualityChecks:
    """SegSEM quality-check acceptance/rejection tests."""

    def _make_segsem(self):
        from src.baselines.segsem import SegSEMReproduction
        return SegSEMReproduction(tau_conf=0.90)

    def test_clean_mask_accepted(self):
        """A clean single-component mask with high confidence should pass."""
        segsem = self._make_segsem()
        mask = np.zeros((128, 128), dtype=np.float32)
        mask[40:80, 40:80] = 1.0
        passed, reason = segsem.quality_check(mask, confidence=0.95)
        assert passed, f"Clean mask rejected: {reason}"

    def test_low_confidence_rejected(self):
        """Low confidence should cause rejection."""
        segsem = self._make_segsem()
        mask = np.zeros((128, 128), dtype=np.float32)
        mask[40:80, 40:80] = 1.0
        passed, reason = segsem.quality_check(mask, confidence=0.50)
        assert not passed, f"Low-confidence mask not rejected"

    def test_fragmented_mask_rejected(self):
        """A mask with many scattered components should be rejected."""
        segsem = self._make_segsem()
        mask = np.zeros((128, 128), dtype=np.float32)
        for i in range(0, 128, 10):
            for j in range(0, 128, 10):
                mask[i:i+3, j:j+3] = 1.0
        passed, reason = segsem.quality_check(mask, confidence=0.95)
        assert not passed, f"Fragmented mask not rejected: {reason}"

    def test_wrong_geometry_rejected(self):
        """A mask covering >15% of the tile area should be rejected."""
        segsem = self._make_segsem()
        mask = np.ones((128, 128), dtype=np.float32) * 0.5
        passed, reason = segsem.quality_check(mask, confidence=0.95)
        assert not passed, f"Wrong-geometry mask not rejected: {reason}"

    def test_fallback_routing(self):
        """Failed quality check should route to Sauvola fallback."""
        import torch
        segsem = self._make_segsem()
        segsem.reset_stats()

        mask = np.zeros((128, 128), dtype=np.float32)
        for i in range(0, 128, 10):
            for j in range(0, 128, 10):
                mask[i:i+3, j:j+3] = 1.0

        inp = torch.randn(1, 2, 128, 128)
        _, was_fallback = segsem.process_tile(mask, confidence=0.95, input_tensor=inp)
        assert was_fallback, "Fragmented mask should trigger fallback"
        assert segsem.get_fallback_rate() == 1.0


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evaluation harness metric correctness
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluationHarness:
    """Verify evaluation metrics match hand-computed values."""

    def test_perfect_match(self):
        """Perfect prediction should give Dice=1.0, IoU=1.0, HD=0."""
        from scripts.baselines.evaluate_all import compute_tile_metrics
        gt = np.zeros((128, 128), dtype=np.float32)
        gt[30:50, 30:50] = 1.0
        metrics = compute_tile_metrics(gt, gt)
        assert metrics["dice"] > 0.99
        assert metrics["iou"] > 0.99
        assert metrics["hausdorff_95"] == 0.0
        assert metrics["precision"] > 0.99
        assert metrics["recall"] > 0.99

    def test_no_overlap(self):
        """Completely non-overlapping prediction should give Dice~0."""
        from scripts.baselines.evaluate_all import compute_tile_metrics
        gt = np.zeros((128, 128), dtype=np.float32)
        gt[10:20, 10:20] = 1.0
        pred = np.zeros((128, 128), dtype=np.float32)
        pred[80:100, 80:100] = 1.0
        metrics = compute_tile_metrics(pred, gt)
        assert metrics["dice"] < 0.01
        assert metrics["iou"] < 0.01

    def test_partial_overlap_hand_computed(self):
        """Verify metrics on a hand-computed partial overlap case."""
        from scripts.baselines.evaluate_all import compute_tile_metrics
        gt = np.zeros((10, 10), dtype=np.float32)
        gt[2:6, 2:6] = 1.0  # 16 positive pixels

        pred = np.zeros((10, 10), dtype=np.float32)
        pred[2:6, 2:6] = 1.0   # 16 TP
        pred[6:8, 6:8] = 1.0   # 4 FP

        # Hand-computed:
        # TP=16, FP=4, FN=0
        # Precision = 16/20 = 0.8
        # Recall = 16/16 = 1.0
        # IoU = 16/20 = 0.8
        # Dice = 2*16/(16+20) = 32/36 = 0.8889
        metrics = compute_tile_metrics(pred, gt)
        assert abs(metrics["precision"] - 0.8) < 0.01, f"Precision: {metrics['precision']}"
        assert abs(metrics["recall"] - 1.0) < 0.01, f"Recall: {metrics['recall']}"
        assert abs(metrics["iou"] - 0.8) < 0.01, f"IoU: {metrics['iou']}"
        assert abs(metrics["dice"] - 8/9) < 0.02, f"Dice: {metrics['dice']}"


# ─────────────────────────────────────────────────────────────────────────────
# 4. SegSEM loss function tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSegSEMLoss:
    """SegSEM custom loss function tests."""

    def test_loss_decreases_with_perfect_prediction(self):
        """Loss should be lower for perfect predictions than random."""
        from src.baselines.sam2_finetune import SegSEMLoss
        loss_fn = SegSEMLoss()

        gt = torch.zeros(2, 1, 32, 32)
        gt[:, :, 10:22, 10:22] = 1.0

        # Perfect prediction
        perfect_loss, _ = loss_fn(gt, gt)

        # Random prediction
        random_pred = torch.rand(2, 1, 32, 32)
        random_loss, _ = loss_fn(random_pred, gt)

        assert perfect_loss < random_loss, \
            f"Perfect loss ({perfect_loss:.4f}) should be < random ({random_loss:.4f})"

    def test_loss_components(self):
        """Verify loss returns all expected component values."""
        from src.baselines.sam2_finetune import SegSEMLoss
        loss_fn = SegSEMLoss()

        pred = torch.sigmoid(torch.randn(2, 1, 32, 32))
        gt = (torch.rand(2, 1, 32, 32) > 0.9).float()

        loss, info = loss_fn(pred, gt)
        assert "l_segiou" in info
        assert "r_iou" in info
        assert "p_count" in info
        assert "total" in info
        assert torch.isfinite(loss)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Evaluation harness robustness (RUN #8 regression tests)
# ─────────────────────────────────────────────────────────────────────────────

class TestEvalRobustness:
    """Lock the RUN #8 fixes: arch detection + shape normalization."""

    def test_detect_arch_from_real_checkpoints(self):
        """Attention ckpt must not be misclassified as plain U-Net."""
        from scripts.baselines.evaluate_all import _detect_unet_arch
        attn = torch.load(
            "experiments/baselines/checkpoints/attention_unet/best_model.pt",
            map_location="cpu", weights_only=False,
        ).get("model_state_dict")
        deep = torch.load(
            "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt",
            map_location="cpu", weights_only=False,
        ).get("model_state_dict")
        assert _detect_unet_arch(attn) == "attention_unet"
        assert _detect_unet_arch(deep) == "deeplabv3plus"

    def test_normalize_to_4d_shapes(self):
        """[H,W], [1,H,W], [B,H,W], mismatched-HW all → [B,1,128,128]."""
        from scripts.baselines.evaluate_all import _normalize_to_4d
        assert _normalize_to_4d(np.zeros((128, 128))).shape == (1, 1, 128, 128)
        assert _normalize_to_4d(np.zeros((1, 128, 128))).shape == (1, 1, 128, 128)
        assert _normalize_to_4d(np.zeros((5, 128, 128))).shape == (5, 1, 128, 128)
        assert _normalize_to_4d(np.zeros((2, 1, 128, 128))).shape == (2, 1, 128, 128)
        # SAM2-style resolution mismatch is resampled, not crashed on
        assert _normalize_to_4d(np.zeros((1, 1, 256, 256))).shape == (1, 1, 128, 128)

    def test_evaluate_loader_mixed_dims(self):
        """Mixed-dim prediction chunks must concatenate, not ValueError."""
        from torch.utils.data import DataLoader, Dataset
        from scripts.baselines.evaluate_all import _evaluate_loader

        class _D(Dataset):
            def __len__(self):
                return 5

            def __getitem__(self, i):
                img = torch.randn(2, 128, 128)
                m = torch.zeros(1, 128, 128)
                m[:, 10:20, 10:20] = 1.0
                return img, m, {"idx": i}

        loader = DataLoader(_D(), batch_size=2)
        mixed = [
            np.zeros((1, 1, 128, 128), dtype=np.float32),
            np.zeros((128, 128), dtype=np.float32),
            np.zeros((3, 128, 128), dtype=np.float32),
        ]
        agg, tiles = _evaluate_loader(
            mixed, loader, "mixedtest",
            Path("experiments/baselines/results_smoke"),
        )
        assert agg["n_tiles"] == 5
        assert len(tiles) == 5

    def test_segsem_loader_shapes(self):
        """SegSEM repro loader returns consistent [1,1,128,128] chunks."""
        from torch.utils.data import DataLoader, Dataset
        from scripts.baselines.evaluate_all import _load_segsem_predictions

        class _D(Dataset):
            def __len__(self):
                return 2

            def __getitem__(self, i):
                img = torch.randn(2, 128, 128)
                m = torch.zeros(1, 128, 128)
                m[:, 40:80, 40:80] = 1.0
                return img, m, {"idx": i}

        loader = DataLoader(_D(), batch_size=2)
        preds = _load_segsem_predictions(loader, torch.device("cpu"))
        assert len(preds) == 2
        assert all(p.shape == (1, 1, 128, 128) for p in preds)
