"""
src/stage3_unet/curriculum.py
============================
T3.3 — Uncertainty-ranked curriculum ordering for Stage 3 U-Net.

Implements Section 3.4 of the draft (``Uncertainty-Guided Curriculum Learning
with Memory Bank``, main_v010.tex l.175-177) faithfully:

    difficulty of sample i:
        bar{U}_i = (1/|Omega|) * int_Omega U_total(x) dx     (mean uncertainty)

    samples are presented to the U-Net in increasing order (easy -> hard).

The draft specifies the difficulty score and the easy-to-hard ordering but —
see DEVIATION D3 in PROGRESS.md — gives NO pacing function (no formula for
which fraction of the ranked dataset is visible at epoch e).  The simplest
faithful choice is the canonical linear pacing schedule from the grounding
reference [12] (Bengio et al. 2009, Curriculum Learning):

    f(e) = min(1, f0 + (1 - f0) * e / T_ramp),   e = 0-based epoch

where f0 is the initial fraction of easiest samples and T_ramp the epoch at
which the full dataset becomes visible.  This is the standard "starting
small" linear pacing used throughout the curriculum-learning literature.

Only numpy/torch are used (no new dependencies).  The scheduler is a pure
index-selection policy: it never touches the model or the loss, so the
Stage 3 trainer consumes it as an opt-in hook (off by default).

Usage
-----
    from src.stage3_unet.curriculum import (
        compute_difficulty, rank_easy_to_hard, CurriculumScheduler,
    )

    # Per-sample difficulty from an evidential uncertainty map U_total in [0,1]
    d = compute_difficulty(u_map)          # float: mean over all pixels

    sched = CurriculumScheduler(f0=0.2, t_ramp=5, seed=42)
    order = rank_easy_to_hard(difficulties)            # easy -> hard indices
    subset = sched.epoch_indices(order, epoch=0)       # easiest f(0)*N samples
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

try:  # torch is optional at import time (numpy-only paths still work)
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Difficulty score — draft Section 3.4, verbatim formula
# ─────────────────────────────────────────────────────────────────────────────

def compute_difficulty(uncertainty_map) -> float:
    """Mean total-uncertainty of one sample (draft's ``bar{U}_i``).

    Parameters
    ----------
    uncertainty_map : array-like (H, W) or (1, H, W) / torch.Tensor
        Per-pixel total uncertainty ``U_total(x)`` from the evidential head
        (K-class Dirichlet, ``U = K / S``, already validated in T2.1).
        Expected range is [0, 1] but any finite map is accepted.

    Returns
    -------
    float
        ``bar{U}_i`` = arithmetic mean over all pixels, i.e. the
        discrete form of ``(1/|Omega|) int_Omega U_total(x) dx``.
    """
    if _TORCH_AVAILABLE and isinstance(uncertainty_map, torch.Tensor):
        return float(uncertainty_map.detach().float().mean().item())
    arr = np.asarray(uncertainty_map, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("compute_difficulty: empty uncertainty map")
    if not np.all(np.isfinite(arr)):
        raise ValueError("compute_difficulty: uncertainty map must be finite")
    return float(arr.mean())


def compute_difficulties(uncertainty_maps: Sequence) -> np.ndarray:
    """Vectorised difficulty for a list of per-sample uncertainty maps."""
    return np.array([compute_difficulty(u) for u in uncertainty_maps],
                    dtype=np.float64)


def rank_easy_to_hard(difficulties: Sequence[float],
                      seed: Optional[int] = None) -> np.ndarray:
    """Indices that order samples from easiest (lowest ``bar{U}``) to hardest.

    Ties are broken deterministically: by index order when ``seed`` is None,
    or by a seeded random permutation of the tied positions otherwise, so
    the ranking is reproducible under a fixed seed.
    """
    d = np.asarray(list(difficulties), dtype=np.float64)
    if d.size == 0:
        return np.array([], dtype=np.int64)
    if seed is None:
        return np.argsort(d, kind="stable")
    rng = np.random.default_rng(seed)
    # Seeded tie-break: shuffle within each group of equal difficulty.
    order = np.argsort(d, kind="stable")
    out = order.copy()
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and d[order[j + 1]] == d[order[i]]:
            j += 1
        if j > i:
            perm = rng.permutation(j - i + 1)
            out[i:j + 1] = order[i:j + 1][perm]
        i = j + 1
    return out.astype(np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Pacing function — linear Bengio-style schedule (DEVIATION D3)
# ─────────────────────────────────────────────────────────────────────────────

class CurriculumScheduler:
    """Linear pacing scheduler: which fraction of the ranked data is visible.

    ``fraction_at(epoch) = min(1, f0 + (1 - f0) * epoch / t_ramp)``

    Parameters
    ----------
    f0 : float in (0, 1]
        Initial fraction of easiest samples shown at epoch 0.
    t_ramp : int >= 1
        Epoch index at which the full dataset first becomes visible.
        (epochs are 0-based; for ``epoch >= t_ramp`` the fraction is 1.0.)
    seed : int
        Seed for the deterministic intra-epoch shuffle of the visible subset.
    shuffle_subset : bool
        If True (default), the visible easiest-subset is shuffled with a
        per-epoch seeded RNG so batches are not always in sorted order
        (standard practice; ordering guarantee is on *membership*, and the
        sorted order is recoverable via ``ranked_order``).
        If False, the subset keeps sorted easy->hard order.
    """

    def __init__(self, f0: float = 0.2, t_ramp: int = 5,
                 seed: int = 42, shuffle_subset: bool = True) -> None:
        if not (0.0 < f0 <= 1.0):
            raise ValueError(f"f0 must be in (0, 1], got {f0}")
        if int(t_ramp) < 1:
            raise ValueError(f"t_ramp must be >= 1, got {t_ramp}")
        self.f0 = float(f0)
        self.t_ramp = int(t_ramp)
        self.seed = int(seed)
        self.shuffle_subset = bool(shuffle_subset)

    # -- pacing function (the spec item under test) -------------------------
    def fraction_at(self, epoch: int) -> float:
        """Fraction of the dataset visible at 0-based ``epoch``."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        if epoch >= self.t_ramp:
            return 1.0
        return min(1.0, self.f0 + (1.0 - self.f0) * (epoch / self.t_ramp))

    def num_samples_at(self, epoch: int, dataset_size: int) -> int:
        """Number of visible samples: ``ceil(f(epoch) * N)``, at least 1."""
        if dataset_size < 1:
            raise ValueError("dataset_size must be >= 1")
        return max(1, int(np.ceil(self.fraction_at(epoch) * dataset_size)))

    # -- index selection -----------------------------------------------------
    def epoch_indices(self, ranked_order: Sequence[int], epoch: int) -> np.ndarray:
        """Visible sample indices for ``epoch`` given easy->hard ``ranked_order``.

        Takes the easiest ``num_samples_at(epoch, N)`` entries; shuffles them
        with a per-epoch seeded RNG unless ``shuffle_subset`` is False.
        Deterministic under a fixed (scheduler seed, epoch).
        """
        order = np.asarray(list(ranked_order), dtype=np.int64)
        n = len(order)
        if n == 0:
            return np.array([], dtype=np.int64)
        k = self.num_samples_at(epoch, n)
        subset = order[:k].copy()
        if self.shuffle_subset and k > 1:
            rng = np.random.default_rng([self.seed, int(epoch)])
            rng.shuffle(subset)
        return subset

    def epoch_schedule(self, ranked_order: Sequence[int],
                       num_epochs: int) -> List[np.ndarray]:
        """Full dry-run schedule: visible indices for epochs 0..num_epochs-1."""
        if num_epochs < 1:
            raise ValueError("num_epochs must be >= 1")
        return [self.epoch_indices(ranked_order, e) for e in range(num_epochs)]

    # -- config interop ------------------------------------------------------
    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> Optional["CurriculumScheduler"]:
        """Build from a ``curriculum:`` config section; None/disabled -> None."""
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(
            f0=float(cfg.get("f0", 0.2)),
            t_ramp=int(cfg.get("t_ramp", 5)),
            seed=int(cfg.get("seed", 42)),
            shuffle_subset=bool(cfg.get("shuffle_subset", True)),
        )

    def as_dict(self) -> dict:
        return {"f0": self.f0, "t_ramp": self.t_ramp, "seed": self.seed,
                "shuffle_subset": self.shuffle_subset}
