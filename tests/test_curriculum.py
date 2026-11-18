"""
tests/test_curriculum.py (T3.3)
===============================
Unit tests for src/stage3_unet/curriculum.py — uncertainty-ranked curriculum
ordering with linear Bengio-style pacing (draft Section 3.4 + DEVIATION D3).

Covers the roadmap acceptance items:
  1. ordering is monotonic in the difficulty score;
  2. pacing output matches the spec (fraction-of-dataset vs. epoch);
  3. deterministic under a fixed seed;
  4. a full dry-run epoch schedule completes.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage3_unet.curriculum import (  # noqa: E402
    CurriculumScheduler,
    compute_difficulties,
    compute_difficulty,
    rank_easy_to_hard,
)


# ── difficulty score ────────────────────────────────────────────────────────

def test_difficulty_is_mean_uncertainty():
    """bar{U}_i == mean of U_total map (draft Section 3.4, verbatim formula)."""
    rng = np.random.default_rng(0)
    u = rng.random((16, 16))
    assert compute_difficulty(u) == pytest.approx(float(u.mean()))
    # constant map -> that constant; total-uncertainty bounds respected
    assert compute_difficulty(np.full((8, 8), 0.7)) == pytest.approx(0.7)
    assert compute_difficulty(np.zeros((4, 4))) == pytest.approx(0.0)


def test_difficulty_accepts_torch_maps():
    torch = pytest.importorskip("torch")
    u = torch.full((1, 8, 8), 0.25)
    assert compute_difficulty(u) == pytest.approx(0.25)


def test_ordering_monotonic_in_difficulty():
    """Ranked order sorts difficulties non-decreasing (easy -> hard)."""
    rng = np.random.default_rng(7)
    maps = [rng.random((8, 8)) for _ in range(50)]
    diffs = compute_difficulties(maps)
    order = rank_easy_to_hard(diffs)
    assert set(order.tolist()) == set(range(50))  # permutation, no loss/dup
    ranked = diffs[order]
    assert bool(np.all(ranked[1:] >= ranked[:-1]))  # monotonic easy -> hard


# ── pacing function ─────────────────────────────────────────────────────────

def test_pacing_matches_linear_spec():
    """f(e) = min(1, f0 + (1-f0)*e/T_ramp) — fraction vs. epoch."""
    sched = CurriculumScheduler(f0=0.2, t_ramp=5, seed=0)
    assert sched.fraction_at(0) == pytest.approx(0.2)
    assert sched.fraction_at(5) == pytest.approx(1.0)
    assert sched.fraction_at(100) == pytest.approx(1.0)  # saturates
    # interior point: linear interpolation
    assert sched.fraction_at(2) == pytest.approx(0.2 + 0.8 * 2 / 5)
    # num_samples is ceil(f*N), at least 1
    assert sched.num_samples_at(0, 50) == int(np.ceil(0.2 * 50)) == 10
    assert sched.num_samples_at(5, 50) == 50


def test_pacing_rejects_bad_params():
    with pytest.raises(ValueError):
        CurriculumScheduler(f0=0.0)
    with pytest.raises(ValueError):
        CurriculumScheduler(f0=1.5)
    with pytest.raises(ValueError):
        CurriculumScheduler(t_ramp=0)
    sched = CurriculumScheduler()
    with pytest.raises(ValueError):
        sched.fraction_at(-1)


# ── determinism ─────────────────────────────────────────────────────────────

def test_deterministic_under_fixed_seed():
    """Same seed -> identical ranking and identical epoch subsets."""
    rng = np.random.default_rng(3)
    diffs = rng.random(40)
    assert (rank_easy_to_hard(diffs, seed=11)
            == rank_easy_to_hard(diffs, seed=11)).all()
    sched_a = CurriculumScheduler(f0=0.25, t_ramp=4, seed=42)
    sched_b = CurriculumScheduler(f0=0.25, t_ramp=4, seed=42)
    order = rank_easy_to_hard(diffs, seed=42)
    for e in range(6):
        assert (sched_a.epoch_indices(order, e)
                == sched_b.epoch_indices(order, e)).all()


# ── dry-run schedule ────────────────────────────────────────────────────────

def test_full_dryrun_epoch_schedule_completes():
    """End-to-end schedule: sizes grow, membership easy-first, full coverage."""
    rng = np.random.default_rng(9)
    n, epochs = 64, 8
    diffs = rng.random(n)
    order = rank_easy_to_hard(diffs, seed=0)
    sched = CurriculumScheduler(f0=0.2, t_ramp=5, seed=0,
                                shuffle_subset=False)
    sched_shuffled = CurriculumScheduler(f0=0.2, t_ramp=5, seed=0,
                                         shuffle_subset=True)
    plan = sched.epoch_schedule(order, num_epochs=epochs)
    assert len(plan) == epochs
    sizes = [len(s) for s in plan]
    assert all(b >= a for a, b in zip(sizes, sizes[1:]))  # non-decreasing
    assert sizes[-1] == n  # full dataset visible after ramp
    # easy-first membership: epoch-0 subset == globally easiest tiles
    assert set(plan[0].tolist()) == set(order[:sizes[0]].tolist())
    # shuffled variant covers the same members (order differs, set equal)
    plan_s = sched_shuffled.epoch_schedule(order, num_epochs=epochs)
    for a, b in zip(plan, plan_s):
        assert set(a.tolist()) == set(b.tolist())
    # from_config interop: disabled -> None, enabled -> scheduler
    assert CurriculumScheduler.from_config(None) is None
    assert CurriculumScheduler.from_config({"enabled": False}) is None
    cfg_sched = CurriculumScheduler.from_config(
        {"enabled": True, "f0": 0.2, "t_ramp": 5, "seed": 1})
    assert isinstance(cfg_sched, CurriculumScheduler)
