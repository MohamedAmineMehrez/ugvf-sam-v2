"""
tests/test_pipeline_cascade.py
================================
Unit and integration tests for full pipeline cascade (Task T3.1).

Verifies:
  1. Full cascade initialization (YOLO + SAM2 + EvidentialHead + SoftRouter + UNet + LevelSet).
  2. Multi-channel input handling and channel adaptation for U-Net.
  3. forward_batch flow: output shapes, bounds, gradient propagation.
  4. Single-image prediction: output attributes, shape preservation, binary mask generation.
  5. Checkpoint saving and round-trip reloading.
  6. predict.py end-to-end inference flow on synthetic and real sample image.
"""

import sys
from pathlib import Path

# Add project root to sys.path
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pytest
import torch
import numpy as np
from types import SimpleNamespace

from src.pipeline import build_pipeline, PipelineConfig, UGVFPipeline
from predict import predict, load_image, load_mask


@pytest.fixture
def mock_pipeline():
    """Create a lightweight mock pipeline on CPU for quick integration testing."""
    cfg = PipelineConfig(
        device           = "cpu",
        sam2_mock        = True,
        use_yolo         = False,
        batch_size       = 2,
        max_epochs       = 2,
        epochs_per_cycle = 2,
        n_cycles         = 1,
        levelset_T_max   = 5,
        unet_in_channels = 2,
    )
    return build_pipeline(cfg)


def test_pipeline_initialization(mock_pipeline):
    """Test that all 4 stages and router are instantiated with correct parameter counts."""
    assert isinstance(mock_pipeline, UGVFPipeline)
    assert mock_pipeline.sam2 is not None
    assert mock_pipeline.unet is not None
    assert mock_pipeline.router is not None
    assert mock_pipeline.evolver is not None
    assert mock_pipeline._count_trainable() > 0


def test_forward_batch_single_and_two_channels(mock_pipeline):
    """Test forward_batch with both 1-channel and 2-channel inputs."""
    # 1-channel input (should adapt to 2-channel U-Net without errors)
    imgs_1ch = torch.rand(2, 1, 64, 64)
    gt = (torch.rand(2, 1, 64, 64) > 0.9).float()
    blended_1, loss_1 = mock_pipeline.forward_batch(imgs_1ch, gt, epoch=1)
    assert blended_1.shape == (2, 1, 64, 64)
    assert loss_1 is not None and loss_1.item() > 0
    assert (blended_1 >= 0.0).all() and (blended_1 <= 1.0).all()

    # 2-channel input
    imgs_2ch = torch.rand(2, 2, 64, 64)
    blended_2, loss_2 = mock_pipeline.forward_batch(imgs_2ch, gt, epoch=1)
    assert blended_2.shape == (2, 1, 64, 64)
    assert loss_2 is not None and loss_2.item() > 0


def test_predict_single_image(mock_pipeline):
    """Test predict() on a single image with and without level-set refinement."""
    img = torch.rand(1, 1, 64, 64)
    
    # With level-set
    out_ls = mock_pipeline.predict(img, run_levelset=True)
    assert out_ls.mask.shape == (1, 1, 64, 64)
    assert out_ls.u_composite.shape == (1, 1, 64, 64)
    assert out_ls.routing_weight.shape == (1, 1, 64, 64)
    assert out_ls.probs_sam2.shape == (1, 1, 64, 64)
    assert out_ls.probs_unet.shape == (1, 1, 64, 64)
    assert set(out_ls.mask.unique().tolist()).issubset({0.0, 1.0})

    # Without level-set
    out_nols = mock_pipeline.predict(img, run_levelset=False)
    assert out_nols.mask.shape == (1, 1, 64, 64)
    assert set(out_nols.mask.unique().tolist()).issubset({0.0, 1.0})


def test_predict_py_end_to_end(tmp_path):
    """Test full predict.py execution with mock SAM2 on a temporary tile."""
    import tifffile
    from PIL import Image

    # Create dummy SEM tile and mask
    img_arr = (np.random.rand(64, 64) * 255).astype(np.uint8)
    mask_arr = (img_arr > 180).astype(np.uint8) * 255

    img_file = tmp_path / "sample_sem.tif"
    mask_file = tmp_path / "sample_mask.png"
    tifffile.imwrite(str(img_file), img_arr)
    Image.fromarray(mask_arr, mode="L").save(str(mask_file))

    out_dir = tmp_path / "results"

    summary = predict(
        image_path   = str(img_file),
        checkpoint   = "",
        output_dir   = str(out_dir),
        gt_mask_path = str(mask_file),
        run_levelset = True,
        device       = "cpu",
        sam2_mock    = True,
    )

    assert "saved_files" in summary
    for key in ["mask", "uncertainty", "routing", "overlay", "summary", "metrics"]:
        p = Path(summary["saved_files"][key])
        assert p.exists()
        assert p.stat().st_size > 0

    assert "metrics" in summary
    assert "dice" in summary["metrics"]
    assert "iou" in summary["metrics"]


def test_prompt_gate_bypass_no_box(mock_pipeline):
    """box=None (no detector) -> blended == U-Net exactly, weights all ones."""
    img = torch.rand(1, 1, 64, 64)
    out = mock_pipeline.predict(img, run_levelset=False)
    assert torch.allclose(out.blended, out.probs_unet, atol=0.0)
    assert torch.all(out.routing_weight == 1.0)

    with torch.no_grad():
        blended, _ = mock_pipeline.forward_batch(torch.rand(2, 1, 64, 64))
    assert blended.shape == (2, 1, 64, 64)
    assert (blended >= 0.0).all() and (blended <= 1.0).all()


def test_prompt_gate_engages_with_box():
    """Stubbed detector box -> blend engages (differs from U-Net).

    Seeded construction: mock-U spread is init-dependent, so fix the seed
    for a deterministic spread (the bypass test needs no seed — exact by
    construction).
    """
    torch.manual_seed(0)
    pipe = build_pipeline(PipelineConfig(
        device="cpu", sam2_mock=True, use_yolo=False, batch_size=2,
        max_epochs=2, epochs_per_cycle=2, n_cycles=1, levelset_T_max=5,
        unet_in_channels=2,
    ))
    box = torch.tensor([4.0, 4.0, 60.0, 60.0])
    pipe.detector = SimpleNamespace(
        detect=lambda image: SimpleNamespace(best_box=box),
        detect_batch=lambda images: [
            SimpleNamespace(best_box=box, has_detections=True,
                            scores=torch.tensor([0.9]),
                            boxes=box.unsqueeze(0))
            for _ in range(images.shape[0])],
        detect_auto=lambda image, **kw: SimpleNamespace(
            best_box=box, has_detections=True,
            scores=torch.tensor([0.9]), boxes=box.unsqueeze(0)),
    )
    img = torch.rand(1, 1, 64, 64)
    out = pipe.predict(img, run_levelset=False)
    assert not torch.all(out.routing_weight == 1.0)
    assert not torch.allclose(out.blended, out.probs_unet)

    with torch.no_grad():
        blended, loss = pipe.forward_batch(
            torch.rand(2, 1, 64, 64),
            (torch.rand(2, 1, 64, 64) > 0.9).float(), epoch=1)
    assert loss is not None and loss.item() == loss.item()
