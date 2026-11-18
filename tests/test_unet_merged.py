"""tests/test_unet_merged.py
==========================
Merged-input U-Net path (deployment parity): the canonical
inference_2ch_from_merged transform inside training, plus the
empty-tile filter. Fast: synthetic/small-real batches only.
"""

import sys
from pathlib import Path

import pytest
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage3_unet.model import UNet
from src.stage3_unet.train import _filter_empty_tiles, _MergedInputLoader
from src.utils.data_loader import CarbideTileDataset
from src.utils.metrics import DiceLoss


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_merged_loader_adapter_shapes():
    """Wrapped loader yields [B,2,128,128] z-scored inputs, masks untouched."""
    from torch.utils.data import DataLoader
    ds = CarbideTileDataset("data", split="test", augment=False, seed=42,
                            in_channels=1)
    base = DataLoader(list(range(4)), batch_size=2,
                      collate_fn=lambda idx: (
                          torch.stack([ds[i][0] for i in idx]),
                          torch.stack([ds[i][1] for i in idx]),
                          [ds[i][2] for i in idx]))
    wrapped = _MergedInputLoader(base)
    assert wrapped.dataset is base.dataset
    assert len(wrapped) == 2
    for images, masks, _ in wrapped:
        assert images.shape == (2, 2, 128, 128)
        m = images.mean(dim=(-2, -1))
        s = images.std(dim=(-2, -1), unbiased=False)
        assert torch.allclose(m, torch.zeros_like(m), atol=1e-5)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-5)
        assert set(masks.unique().tolist()).issubset({0.0, 1.0})
        break


def test_merged_unet_forward_and_overfit():
    """Tiny UNet learns on merged inputs (5 steps, loss must decrease)."""
    device = _device()
    model = UNet(in_channels=2, out_channels=1,
                 features=[16, 32, 64]).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    crit = DiceLoss(apply_sigmoid=True)
    ds = CarbideTileDataset("data", split="test", augment=False, seed=42,
                            in_channels=1)
    imgs = torch.stack([ds[i][0] for i in range(4)])
    masks = torch.stack([ds[i][1] for i in range(4)])
    assert masks.sum() > 0, "probe tiles must contain carbides"
    from src.utils.data_loader import inference_2ch_from_merged
    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = crit(model(inference_2ch_from_merged(imgs).to(device)),
                    masks.to(device))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_filter_empty_tiles_keeps_all_nonempty():
    """Filter drops exactly the empty tiles (full train split)."""
    import numpy as np

    ds = CarbideTileDataset("data", split="train", augment=False, seed=42)
    kept, n_dropped = _filter_empty_tiles(ds)
    assert len(kept) + n_dropped == len(ds)
    assert n_dropped > 0, "expected some background tiles in train split"
    assert n_dropped / len(ds) < 0.5, "dropping a majority = misconfiguration"
    rng = np.random.default_rng(0)
    for i in rng.integers(0, len(kept), size=min(10, len(kept))):
        _, mask, _ = kept[int(i)]
        assert float(mask.sum()) > 0
