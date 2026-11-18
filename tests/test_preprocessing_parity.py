"""
tests/test_preprocessing_parity.py
==================================
Train/inference transform parity (T3.2 Stage-3 zero-Dice fix).

Bug class: the 2ch U-Net checkpoint trains on z-scored inputs, but inference
fed `[0, 1]` duplicates — confident all-background collapse. These tests pin
the inference helper to the exact `_load_tif(in_channels=2)` training branch
so the drift fails loudly if reintroduced.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage3_unet.model import UNet  # noqa: E402
from src.utils.data_loader import _load_tif, inference_2ch_from_merged  # noqa: E402


def _synthetic_tif(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 65535, size=(64, 80)).astype(np.uint16)
    p = tmp_path / "probe.tif"
    import tifffile
    tifffile.imwrite(str(p), arr)
    return p


def test_helper_matches_loader_branch(tmp_path):
    """Helper output == training `_load_tif(in_channels=2)` branch stats."""
    p = _synthetic_tif(tmp_path)
    train_branch = _load_tif(p, in_channels=2)          # [2, H, W], z-scored stack
    infer_1ch = _load_tif(p)                            # [H, W] in [0, 1]
    helper = inference_2ch_from_merged(
        torch.from_numpy(infer_1ch).unsqueeze(0)).squeeze(0).numpy()
    assert train_branch.shape == (2, 64, 80)
    assert helper.shape == (2, 64, 80)
    # Z-score is scale-invariant: [0,1] vs raw uint16 agree up to fp32 noise.
    assert np.allclose(train_branch.mean(axis=(1, 2)), helper.mean(axis=(1, 2)),
                       atol=1e-5)
    assert np.allclose(train_branch.std(axis=(1, 2)), helper.std(axis=(1, 2)),
                       atol=1e-5)


def test_channels_match_model():
    """Helper channels agree with the 2ch checkpoint architecture."""
    model = UNet(in_channels=2, out_channels=1)
    x = torch.rand(1, 1, 64, 80)
    out = inference_2ch_from_merged(x)
    assert out.shape[1] == model.in_channels == 2
    model.eval()
    with torch.no_grad():
        assert model(out).shape == (1, 1, 64, 80)


def test_zscore_contract_guards_drift():
    """Contract fails loudly if `[0, 1]` duplication ever returns."""
    out = inference_2ch_from_merged(torch.rand(2, 1, 64, 80))
    m = out.mean(dim=(-2, -1))
    s = out.std(dim=(-2, -1), unbiased=False)
    assert torch.allclose(m, torch.zeros_like(m), atol=1e-5)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5)
    assert out.min() < 0.0   # negatives present (impossible for [0,1] input)
    assert out.max() > 1.0   # tail present (impossible for [0,1] input)


def test_per_item_independence():
    """Stats are per-image, never pooled across the batch."""
    a = torch.rand(1, 1, 32, 32)
    b = torch.rand(1, 1, 32, 32) * 0.01 + 0.9
    joint = inference_2ch_from_merged(torch.cat([a, b], dim=0))
    solo_a = inference_2ch_from_merged(a)
    solo_b = inference_2ch_from_merged(b)
    assert torch.allclose(joint[0:1], solo_a, atol=1e-6)
    assert torch.allclose(joint[1:2], solo_b, atol=1e-6)
