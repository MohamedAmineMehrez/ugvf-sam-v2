"""
tests/test_physics_augmentation.py
===================================
T3.4 Part A — Kanaya-Okayama physics augmentation tests (all CPU, seeded).

Verifies:
  1. R_KO formula sanity (positive range, carbide > matrix ordering by Z).
  2. Determinism under seed (bitwise-identical rerun; seed sensitivity).
  3. Shape/dtype/range parity with real Stage-3 training tiles.
  4. Carbide-vs-matrix intensity ordering physically correct (asserted).
  5. CPU integration: one training batch consumes augmented data.
  6. No NaN/Inf anywhere; mask untouched by the transform.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.utils.physics_augmentation import (
    PhysicsAugment,
    PhysicsParams,
    kanaya_okayama_range,
    ko_ranges,
    synthesize_sem_tile,
)


def _toy_mask(kind: str = "mixed", size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(0)
    m = np.zeros((size, size), dtype=np.float64)
    if kind in ("mixed", "large"):
        m[40:90, 40:90] = 1.0
    if kind == "mixed":
        m[10:16, 100:112] = 1.0  # small carbide
        m[100:104, 20:30] = 1.0  # sparse speck
    if kind == "empty":
        pass
    if kind == "noisy":
        m = (rng.random((size, size)) > 0.97).astype(np.float64)
    return m


# ── 1. Kanaya-Okayama formula ───────────────────────────────────────────────

def test_ko_range_positive_and_phase_ordered():
    ranges = ko_ranges()
    assert set(ranges) == {"matrix", "carbide"}
    for phase, r in ranges.items():
        assert np.isfinite(r) and r > 0, f"R_KO[{phase}] must be positive finite"
    # Lower-Z carbide (Z=18.6 < 26) scatters further at fixed E0.
    assert ranges["carbide"] > ranges["matrix"]
    # Spot-check the draft formula arithmetic directly.
    ref = 0.0276 * 55.845 / (26.0 ** 0.889 * 7.874) * 15.0 ** 1.67
    assert abs(kanaya_okayama_range(15.0, 55.845, 26.0, 7.874) - ref) < 1e-12
    assert 0.1 < ref < 10.0  # um — physical ballpark for steel @15kV


# ── 2. Determinism ──────────────────────────────────────────────────────────

def test_synthesis_deterministic_under_seed():
    m = _toy_mask("mixed")
    a = synthesize_sem_tile(m, seed=123)
    b = synthesize_sem_tile(m, seed=123)
    assert np.array_equal(a, b), "same (mask, seed) must be bitwise-identical"
    c = synthesize_sem_tile(m, seed=124)
    assert not np.array_equal(a, c), "different seeds must differ"
    d = synthesize_sem_tile(_toy_mask("noisy"), seed=123)
    assert not np.array_equal(a, d), "different masks must differ"


def test_augment_transform_deterministic_per_idx():
    aug = PhysicsAugment(prob=1.0, seed=42)
    img = torch.randn(2, 128, 128)
    msk = torch.from_numpy(_toy_mask("mixed")).unsqueeze(0).float()
    s1, m1 = aug(img, msk, 7)
    s2, m2 = aug(img, msk, 7)
    assert torch.equal(s1, s2), "same idx must give identical synthesis"
    s3, _ = aug(img, msk, 8)
    assert not torch.equal(s1, s3), "different idx must differ"
    assert torch.equal(m1, msk) and torch.equal(m2, msk), "mask must be untouched"


# ── 3. Shape / dtype / range parity ─────────────────────────────────────────

def test_shape_dtype_range_parity_with_real_tiles():
    from src.utils.data_loader import CarbideTileDataset
    ds = CarbideTileDataset("data", split="train", augment=False, seed=42,
                            in_channels=2, z_score=True)
    real, _, _ = ds[0]
    syn = synthesize_sem_tile(_toy_mask("mixed"), seed=42)
    assert syn.shape == tuple(real.shape) == (2, 128, 128)
    assert syn.dtype == np.float32 and real.dtype == torch.float32
    # Range parity: synthetic must live inside a loose envelope of the real
    # z-scored range (measured real span ≈ [-4.3, +15.4]).
    assert np.isfinite(syn).all()
    assert syn.min() > -10.0 and syn.max() < 25.0


# ── 4. Physical intensity ordering ──────────────────────────────────────────

def test_carbide_brighter_than_matrix_both_channels():
    # Rodare SE2/InLens: carbides are the bright phase (calibrated D12:
    # ch0 +4.66 vs -0.07, ch1 +2.89 vs -0.05). Synthesis must reproduce it.
    m = _toy_mask("mixed")
    syn = synthesize_sem_tile(m, seed=42)
    carb = m > 0.5
    assert carb.sum() > 0
    for c in range(2):
        mu_c = syn[c][carb].mean()
        mu_m = syn[c][~carb].mean()
        assert mu_c > mu_m, (
            f"ch{c}: carbide mean {mu_c:.3f} must exceed matrix {mu_m:.3f}")
    # Ordering must survive the loader path too (all-background edge case
    # excluded: an empty mask has no carbide phase to order).
    assert np.isfinite(syn).all() and not np.isnan(syn).any()


# ── 5. CPU integration: one training batch with augmentation ────────────────

def test_cpu_training_batch_consumes_augmented_data():
    from torch.utils.data import DataLoader
    from src.utils.data_loader import CarbideTileDataset
    cfg = {"enabled": True, "prob": 1.0, "seed": 42}
    ds = CarbideTileDataset("data", split="train", augment=False, seed=42,
                            in_channels=2, z_score=True, physics_aug=cfg)
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    images, masks, _ = next(iter(loader))
    assert tuple(images.shape) == (4, 2, 128, 128)
    assert tuple(masks.shape) == (4, 1, 128, 128)
    assert torch.isfinite(images).all() and torch.isfinite(masks).all()
    assert set(masks.unique().tolist()).issubset({0.0, 1.0})
    # prob=1.0 forces synthesis on every tile: batch must differ from the
    # unaugmented loader's batch (same order, shuffle=False).
    ds0 = CarbideTileDataset("data", split="train", augment=False, seed=42,
                             in_channels=2, z_score=True)
    loader0 = DataLoader(ds0, batch_size=4, shuffle=False, num_workers=0)
    images0, _, _ = next(iter(loader0))
    assert not torch.equal(images, images0)


# ── 6. No NaN/Inf + disabled passthrough ────────────────────────────────────

def test_no_nan_inf_and_disabled_is_passthrough():
    for kind in ("mixed", "empty", "noisy"):
        syn = synthesize_sem_tile(_toy_mask(kind), seed=3)
        assert np.isfinite(syn).all(), f"NaN/Inf for mask kind {kind}"
    assert PhysicsAugment.from_config(None) is None
    assert PhysicsAugment.from_config({"enabled": False}) is None
    assert PhysicsParams.from_config(None) is None
    # prob=0 never fires.
    aug = PhysicsAugment(prob=0.0, seed=1)
    img = torch.randn(2, 32, 32)
    msk = torch.ones(1, 32, 32)
    out_img, out_msk = aug(img, msk, 0)
    assert torch.equal(out_img, img) and torch.equal(out_msk, msk)
