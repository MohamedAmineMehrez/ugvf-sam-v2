"""
src/utils/memory_bank.py
========================
T3.3 — Reservoir-sampling memory bank with uncertainty-guided retention.

Implements Section 3.4 of the draft (``A memory bank M = {(R_j, U_j)} stores
difficult regions. The bank is updated using uncertainty-weighted reservoir
sampling: store a new sample with probability min(1, U_new / U_current)``,
main_v010.tex l.177) grounded in [13] (Peng et al. 2024, uncertainty-guided
reservoir sampling for replay).

Two deviations from the draft were unavoidable — see DEVIATION D4/D5 in
PROGRESS.md — and both take the simplest faithful interpretation:

* D4 — the draft never defines ``U_current`` (mean of the bank? a single
  slot? the running average?).  We define it as the uncertainty of the
  randomly selected victim slot: when the bank is full a victim index ``j``
  is drawn uniformly (exactly the victim selection of standard reservoir
  sampling) and the newcomer replaces it with probability
  ``p = min(1, U_new / (U_j + eps))``.  This merges the draft's uncertainty
  ratio with standard reservoir victim selection, so with uniform
  uncertainties the update reduces to a valid reservoir-like scheme.

* D5 — the draft gives no capacity rule, no replay (sampling) rule and no
  seeding.  We add the standard fixed-capacity reservoir mechanics
  (Vitter's Algorithm R: item n > capacity replaces a uniform slot with
  probability capacity / n), a ``mode`` switch (``"uniform"`` = textbook
  reservoir with exactly equal inclusion probabilities; ``"uncertainty"``
  = draft's uncertainty-weighted acceptance), and balanced replay via
  ``sample()`` with ``"uniform"`` or ``"uncertainty_weighted"`` strategy.

Only numpy/torch are used (no new dependencies).

Usage
-----
    from src.utils.memory_bank import UncertaintyReservoirBank

    bank = UncertaintyReservoirBank(capacity=256, mode="uncertainty", seed=42)
    for tile, u in zip(tiles, uncertainties):
        bank.add({"image": tile, "mask": mask}, float(u))
    replay = bank.sample(k=8, strategy="uniform")   # balanced replay batch
    print(len(bank))                                # == size()
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

try:  # torch is optional at import time
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False


_VALID_MODES = ("uniform", "uncertainty")
_VALID_STRATEGIES = ("uniform", "uncertainty_weighted")


class UncertaintyReservoirBank:
    """Fixed-capacity reservoir memory bank with uncertainty-guided retention.

    Parameters
    ----------
    capacity : int >= 1
        Maximum number of stored samples.  ``len(bank)`` never exceeds it.
    mode : {"uniform", "uncertainty"}
        ``"uniform"`` — textbook Vitter Algorithm R: once full, item ``n``
        (1-based count of all items ever seen) replaces a uniformly drawn
        slot with probability ``capacity / n``.  Every item seen so far then
        has exactly equal inclusion probability ``capacity / n``.
        ``"uncertainty"`` — draft Section 3.4: once full, a victim slot is
        drawn uniformly and the newcomer replaces it with probability
        ``min(1, U_new / (U_victim + eps))``, biasing retention toward
        high-uncertainty (difficult) regions per [13].
    seed : int
        Seed for the internal RNG (fully deterministic under a fixed seed).
    eps : float
        Numerical guard for the uncertainty ratio.
    """

    def __init__(self, capacity: int = 256, mode: str = "uncertainty",
                 seed: int = 42, eps: float = 1e-8) -> None:
        if int(capacity) < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        self.capacity = int(capacity)
        self.mode = mode
        self.seed = int(seed)
        self.eps = float(eps)
        self._rng = np.random.default_rng(self.seed)
        self._items: List[Any] = []
        self._uncertainties: List[float] = []
        self._n_seen = 0  # total items ever offered (reservoir clock)

    # -- core API ----------------------------------------------------------
    def add(self, item: Any, uncertainty: float) -> bool:
        """Offer one sample to the bank.

        Returns True if the sample is stored (or replaces a victim),
        False if it is rejected.  Never grows beyond ``capacity``.
        """
        u = float(uncertainty)
        if not np.isfinite(u) or u < 0:
            raise ValueError(f"uncertainty must be finite and >= 0, got {u}")
        self._n_seen += 1
        if len(self._items) < self.capacity:
            self._items.append(item)
            self._uncertainties.append(u)
            return True
        if self.mode == "uniform":
            # Vitter Algorithm R: keep with prob capacity / n_seen.
            j = int(self._rng.integers(0, self._n_seen))
            if j < self.capacity:
                self._items[j] = item
                self._uncertainties[j] = u
                return True
            return False
        # uncertainty mode (draft Section 3.4, D4 interpretation):
        # uniform victim, uncertainty-ratio acceptance.
        victim = int(self._rng.integers(0, self.capacity))
        p = min(1.0, u / (self._uncertainties[victim] + self.eps))
        if float(self._rng.random()) < p:
            self._items[victim] = item
            self._uncertainties[victim] = u
            return True
        return False

    def sample(self, k: int,
               strategy: str = "uniform") -> List[Any]:
        """Draw up to ``k`` stored items for balanced replay (no replacement).

        ``"uniform"`` — each stored item equally likely (standard replay).
        ``"uncertainty_weighted"`` — inclusion probability proportional to
        stored uncertainty (uncertain/difficult samples replayed more often,
        the "balanced replay" of [13]; falls back to uniform when all
        uncertainties are zero).
        Deterministic under the bank seed + call order (uses internal RNG).
        """
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {_VALID_STRATEGIES}, got {strategy!r}")
        if k <= 0 or len(self._items) == 0:
            return []
        k = min(int(k), len(self._items))
        if strategy == "uniform" or all(u <= 0 for u in self._uncertainties):
            idx = self._rng.choice(len(self._items), size=k, replace=False)
        else:
            w = np.array(self._uncertainties, dtype=np.float64)
            w = w / w.sum()
            idx = self._rng.choice(len(self._items), size=k, replace=False,
                                   p=w)
        return [self._items[int(i)] for i in idx]

    # -- introspection ------------------------------------------------------
    def __len__(self) -> int:
        return len(self._items)

    def size(self) -> int:
        """Alias for ``len(bank)`` (roadmap-specified API name)."""
        return len(self)

    @property
    def n_seen(self) -> int:
        """Total items ever offered (reservoir clock)."""
        return self._n_seen

    @property
    def items(self) -> List[Any]:
        return list(self._items)

    @property
    def uncertainties(self) -> List[float]:
        return list(self._uncertainties)

    def mean_uncertainty(self) -> float:
        """Mean stored uncertainty (nan when empty)."""
        if not self._uncertainties:
            return float("nan")
        return float(np.mean(self._uncertainties))

    def state_dict(self) -> Dict[str, Any]:
        return {"capacity": self.capacity, "mode": self.mode,
                "seed": self.seed, "eps": self.eps,
                "items": list(self._items),
                "uncertainties": list(self._uncertainties),
                "n_seen": self._n_seen}

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> Optional["UncertaintyReservoirBank"]:
        """Build from a ``memory_bank:`` config section; None/disabled -> None."""
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(
            capacity=int(cfg.get("capacity", 256)),
            mode=str(cfg.get("mode", "uncertainty")),
            seed=int(cfg.get("seed", 42)),
        )

    def __repr__(self) -> str:  # pragma: no cover
        return (f"UncertaintyReservoirBank(capacity={self.capacity}, "
                f"mode={self.mode!r}, size={len(self)}, "
                f"n_seen={self._n_seen})")


# ─────────────────────────────────────────────────────────────────────────────
# Training-loop replay helper (opt-in batch mixing)
# ─────────────────────────────────────────────────────────────────────────────

def mix_batch_with_replay(images, masks, bank: Optional[UncertaintyReservoirBank],
                          n_replay: int = 0,
                          strategy: str = "uniform") -> tuple:
    """Concatenate up to ``n_replay`` bank samples onto a (images, masks) batch.

    The bank stores ``(image, mask)`` pairs — either as ``(img, msk)`` tuples
    or as ``{"image": img, "mask": msk}`` dicts — with each element shaped
    like one batch element (``[C, H, W]`` for torch or ``(H, W[, C])`` for
    numpy).  When the bank is None, disabled, empty, or ``n_replay <= 0`` the
    inputs are returned unchanged.  Only the first ``n_replay`` replay items
    that shape-match the batch are concatenated (mismatched items skipped).

    Returns ``(images, masks, n_mixed)``.
    """
    if bank is None or n_replay <= 0 or len(bank) == 0:
        return images, masks, 0
    replay = bank.sample(k=n_replay, strategy=strategy)
    if not replay:
        return images, masks, 0

    if _TORCH_AVAILABLE and isinstance(images, torch.Tensor):
        imgs, msks = [images], [masks]
        for r in replay:
            ri, rm = _as_pair(r)
            if (isinstance(ri, torch.Tensor) and isinstance(rm, torch.Tensor)
                    and ri.shape == images.shape[1:]
                    and rm.shape == masks.shape[1:]):
                imgs.append(ri.unsqueeze(0).to(images.device, images.dtype))
                msks.append(rm.unsqueeze(0).to(masks.device, masks.dtype))
        if len(imgs) == 1:
            return images, masks, 0
        return (torch.cat(imgs, dim=0), torch.cat(msks, dim=0), len(imgs) - 1)

    # numpy fallback
    ia, ma = np.asarray(images), np.asarray(masks)
    extra_i, extra_m = [], []
    for r in replay:
        ri, rm = _as_pair(r)
        ri_a, rm_a = np.asarray(ri), np.asarray(rm)
        if ri_a.shape == ia.shape[1:] and rm_a.shape == ma.shape[1:]:
            extra_i.append(ri_a)
            extra_m.append(rm_a)
    if not extra_i:
        return images, masks, 0
    return (np.concatenate([ia] + [e[None] for e in extra_i], axis=0),
            np.concatenate([ma] + [e[None] for e in extra_m], axis=0),
            len(extra_i))


def _as_pair(r):
    if isinstance(r, dict):
        return r["image"], r["mask"]
    return r[0], r[1]
