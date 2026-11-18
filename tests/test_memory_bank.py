"""
tests/test_memory_bank.py (T3.3)
================================
Unit tests for src/utils/memory_bank.py — fixed-capacity reservoir sampling
with uncertainty-guided retention (draft Section 3.4 + DEVIATIONS D4/D5/D7).

Covers the roadmap acceptance items:
  1. capacity respected;
  2. after N >> capacity insertions each item has ~= equal inclusion
     probability in ``uniform`` mode (seeded statistical check);
  3. ``uncertainty`` mode biases retention toward high-uncertainty samples;
  4. no duplicates / growth leaks;
  5. dry-run integration: one tiny synthetic training step consuming the
     curriculum scheduler AND the memory bank end-to-end (CPU, seconds —
     follows the tests/test_bilevel.py dry-run pattern).
  6. static-U bank feed (D7): ``_run_epoch_with_hooks`` consumes cached
     per-tile evidential U via ``meta["idx"]`` for incoming rows only.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage3_unet.curriculum import (  # noqa: E402
    CurriculumScheduler,
    rank_easy_to_hard,
)
from src.stage3_unet.train import _run_epoch_with_hooks  # noqa: E402
from src.utils.memory_bank import (  # noqa: E402
    UncertaintyReservoirBank,
    mix_batch_with_replay,
)
from src.utils.metrics import DiceLoss  # noqa: E402


# ── basic API + capacity ────────────────────────────────────────────────────

def test_add_sample_size_api_and_capacity():
    bank = UncertaintyReservoirBank(capacity=16, mode="uncertainty", seed=0)
    assert bank.size() == 0 and len(bank) == 0
    for i in range(100):  # 100 >> 16
        bank.add(f"tile-{i}", uncertainty=float(i % 7) / 7.0)
    assert bank.size() == 16  # capacity respected
    assert bank.n_seen == 100  # reservoir clock kept
    replay = bank.sample(k=8)
    assert len(replay) == 8
    assert bank.size() == 16  # sampling does not grow/shrink the bank


def test_no_duplicates_or_growth_leaks():
    """Stored ids unique; repeated sample() calls never leak growth."""
    bank = UncertaintyReservoirBank(capacity=32, mode="uniform", seed=5)
    for i in range(1000):
        bank.add(i, uncertainty=0.5)
    assert len(set(bank.items)) == len(bank.items) == 32  # unique, capped
    for _ in range(20):
        bank.sample(k=32)
        bank.sample(k=1, strategy="uncertainty_weighted")
    assert bank.size() == 32 and bank.n_seen == 1000


def test_rejects_bad_config_and_uncertainty():
    with pytest.raises(ValueError):
        UncertaintyReservoirBank(capacity=0)
    with pytest.raises(ValueError):
        UncertaintyReservoirBank(capacity=8, mode="nope")
    bank = UncertaintyReservoirBank(capacity=8)
    with pytest.raises(ValueError):
        bank.add("x", uncertainty=float("nan"))
    with pytest.raises(ValueError):
        bank.add("x", uncertainty=-0.1)
    with pytest.raises(ValueError):
        bank.sample(k=2, strategy="nope")
    assert UncertaintyReservoirBank.from_config(None) is None
    assert UncertaintyReservoirBank.from_config({"enabled": False}) is None


# ── statistical uniformity (uniform mode) ───────────────────────────────────

def test_uniform_mode_equal_inclusion_probability():
    """Seeded statistical check: P(item 0 retained) ~= capacity / N.

    Textbook reservoir property — every item among N seen has inclusion
    probability capacity/N.  Estimated over R=200 independent seeded trials
    (binomial std ~= 0.028; tolerance +-0.09 is >3 sigma).
    """
    capacity, n, trials = 100, 500, 200
    expected = capacity / n
    hits = 0
    for t in range(trials):
        bank = UncertaintyReservoirBank(capacity=capacity, mode="uniform",
                                        seed=1000 + t)
        for i in range(n):
            bank.add(i, uncertainty=0.5)
        assert bank.size() == capacity
        if 0 in bank.items:
            hits += 1
    freq = hits / trials
    assert freq == pytest.approx(expected, abs=0.09)


# ── uncertainty bias (uncertainty mode) ─────────────────────────────────────

def test_uncertainty_mode_biases_retention_to_high_uncertainty():
    """Distribution shift: bank mean-U far above the uniform expectation."""
    rng = np.random.default_rng(0)
    bank = UncertaintyReservoirBank(capacity=64, mode="uncertainty", seed=0)
    n = 2000
    us = np.where(rng.random(n) < 0.5, 0.05, 0.90)  # half easy, half hard
    for i in range(n):
        bank.add(i, uncertainty=float(us[i]))
    stored = np.array(bank.uncertainties)
    assert bank.size() == 64
    # Uniform retention would give mean-U ~= 0.475; uncertainty guidance must
    # shift the bank strongly toward the hard (0.90) population.
    assert float(stored.mean()) > 0.70
    assert float((stored > 0.5).mean()) > 0.80


def test_uncertainty_weighted_replay_oversamples_hard_items():
    bank = UncertaintyReservoirBank(capacity=20, mode="uniform", seed=1)
    for i in range(20):
        bank.add(i, uncertainty=0.05 if i < 10 else 0.95)
    rng_counts = np.zeros(20, dtype=int)
    for _ in range(400):
        for s in bank.sample(k=4, strategy="uncertainty_weighted"):
            rng_counts[s] += 1
    # Hard half (ids 10-19) must be replayed clearly more often than easy half.
    assert rng_counts[10:].sum() > 2 * rng_counts[:10].sum()


# ── batch mixing helper ─────────────────────────────────────────────────────

def test_mix_batch_with_replay_torch():
    torch = pytest.importorskip("torch")
    bank = UncertaintyReservoirBank(capacity=16, mode="uniform", seed=2)
    g = torch.Generator().manual_seed(0)
    for _ in range(16):
        bank.add({"image": torch.rand(1, 8, 8, generator=g),
                  "mask": (torch.rand(1, 8, 8, generator=g) > 0.5).float()},
                 uncertainty=0.5)
    images = torch.rand(4, 1, 8, 8, generator=g)
    masks = (torch.rand(4, 1, 8, 8, generator=g) > 0.5).float()
    m_images, m_masks, n_mixed = mix_batch_with_replay(
        images, masks, bank, n_replay=4)
    assert n_mixed == 4
    assert m_images.shape == (8, 1, 8, 8) and m_masks.shape == (8, 1, 8, 8)
    # disabled / empty bank -> passthrough
    same_i, same_m, n0 = mix_batch_with_replay(images, masks, None, n_replay=4)
    assert n0 == 0 and same_i is images and same_m is masks


# ── dry-run integration (both modules, tiny synthetic training step) ───────

def test_t33_dryrun_integration_curriculum_plus_bank():
    """One tiny synthetic training step consuming both T3.3 modules (CPU).

    Mirrors the tests/test_bilevel.py dry-run pattern: small, seeded,
    CPU-only, completes in seconds.  Exercises: difficulty scoring ->
    easy-to-hard ranking -> pacing subset -> reservoir bank add/sample ->
    replay-mixed SGD step on a miniature U-Net-like conv model.
    """
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    t0 = time.time()
    seed = 7
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Synthetic tiles: 24 samples of 1x16x16 with evidential-style U maps.
    n, epochs = 24, 3
    images = torch.rand(n, 1, 16, 16)
    masks = (torch.rand(n, 1, 16, 16) > 0.9).float()
    u_maps = [rng.random((16, 16)) for _ in range(n)]

    # Curriculum: rank easy -> hard, pace with f0=0.25, ramp=2.
    from src.stage3_unet.curriculum import compute_difficulties
    diffs = compute_difficulties(u_maps)
    order = rank_easy_to_hard(diffs, seed=seed)
    sched = CurriculumScheduler(f0=0.25, t_ramp=2, seed=seed)

    # Memory bank: uncertainty mode, small capacity.
    bank = UncertaintyReservoirBank(capacity=8, mode="uncertainty", seed=seed)

    # Miniature segmentation model + one SGD step per epoch on the paced
    # subset mixed with bank replay.
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(4, 1, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    bce = nn.BCEWithLogitsLoss()
    dices = []
    for e in range(epochs):
        subset = sched.epoch_indices(order, e)
        assert len(subset) > 0  # pacing never yields an empty epoch
        bi, bm = images[subset], masks[subset]
        bi, bm, _ = mix_batch_with_replay(
            bi, bm,
            bank if len(bank) else None, n_replay=4)
        logits = model(bi)
        loss = bce(logits, bm)
        opt.zero_grad()
        loss.backward()
        opt.step()
        # Feed incoming (non-replay) samples with mean-U difficulties.
        for idx in subset:
            bank.add({"image": images[int(idx)], "mask": masks[int(idx)]},
                     float(diffs[int(idx)]))
        with torch.no_grad():
            dice = (2 * ((torch.sigmoid(logits) > 0.5).float() * bm).sum()
                    / ((torch.sigmoid(logits) > 0.5).float().sum()
                       + bm.sum() + 1e-6)).item()
        dices.append(dice)

    assert len(dices) == epochs
    assert all(np.isfinite(dices))
    assert bank.size() <= 8 and bank.n_seen == int(sum(
        len(sched.epoch_indices(order, e)) for e in range(epochs)))
    assert time.time() - t0 < 120


# ── static-U bank feed (D7) ─────────────────────────────────────────────────

class _IdxDataset(torch.utils.data.Dataset):
    """Tiny tiles whose meta['idx'] is the underlying-dataset position."""

    def __init__(self, n: int = 8):
        g = torch.Generator().manual_seed(0)
        self.images = torch.rand(n, 1, 8, 8, generator=g)
        self.masks = (torch.rand(n, 1, 8, 8, generator=g) > 0.5).float()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], self.masks[i], {"idx": i, "stem": f"tile-{i}"}


def _tiny_model_and_opt(seed: int):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.Conv2d(4, 1, 1))
    return model, torch.optim.SGD(model.parameters(), lr=0.01)


def test_static_u_bank_feed_uses_cached_evidential_u():
    """D7: bank-feed uncertainties come from the cached static U, not loss."""
    model, opt = _tiny_model_and_opt(0)
    loader = DataLoader(_IdxDataset(8), batch_size=4, shuffle=False)
    bank = UncertaintyReservoirBank(capacity=32, mode="uniform", seed=0)
    static_u = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08])
    _run_epoch_with_hooks(model, loader, DiceLoss(), opt,
                          torch.device("cpu"), bank=bank, n_replay=0,
                          sample_uncertainties=static_u)
    assert bank.size() == 8 and bank.n_seen == 8
    assert np.allclose(sorted(bank.uncertainties), static_u, atol=1e-9)


def test_static_u_feed_covers_incoming_rows_only():
    """D7: replay rows appended to a batch are NOT re-fed with static U."""
    model, opt = _tiny_model_and_opt(1)
    loader = DataLoader(_IdxDataset(4), batch_size=4, shuffle=False)
    bank = UncertaintyReservoirBank(capacity=32, mode="uniform", seed=0)
    for _ in range(2):  # sentinel pre-fill with distinctive U
        bank.add({"image": torch.zeros(1, 8, 8),
                  "mask": torch.zeros(1, 8, 8)}, 0.99)
    _run_epoch_with_hooks(model, loader, DiceLoss(), opt,
                          torch.device("cpu"), bank=bank, n_replay=2,
                          sample_uncertainties=np.full(4, 0.10))
    assert bank.size() == 6, bank.size()  # 2 sentinels + 4 incoming, no more
    assert sum(1 for u in bank.uncertainties if abs(u - 0.10) < 1e-9) == 4
    assert sum(1 for u in bank.uncertainties if abs(u - 0.99) < 1e-9) == 2


def test_loss_proxy_fallback_unchanged_when_no_static_u():
    """D5 preserved: sample_uncertainties=None keeps the loss-proxy feed."""
    model, opt = _tiny_model_and_opt(2)
    loader = DataLoader(_IdxDataset(4), batch_size=4, shuffle=False)
    bank = UncertaintyReservoirBank(capacity=32, mode="uniform", seed=0)
    _run_epoch_with_hooks(model, loader, DiceLoss(), opt,
                          torch.device("cpu"), bank=bank, n_replay=0,
                          sample_uncertainties=None)
    assert bank.size() == 4 and bank.n_seen == 4
    assert all(u > 0 and np.isfinite(u) for u in bank.uncertainties)
