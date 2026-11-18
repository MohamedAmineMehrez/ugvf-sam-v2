"""
src/utils/physics_augmentation.py
==================================
T3.4 — Kanaya-Okayama physics-based SEM augmentation (core deliverable).

Synthesises realistic SEM tiles from carbide masks using the electron-
scattering model EXACTLY as described in the draft LaTeX
(draft_latex_paper/main_v010.tex, Section "Physics-Based SEM Augmentation"):

    R_KO = 0.0276 * A / (Z^0.889 * rho) * E0^1.67            (draft l.183)
    delta = kappa * cos^-1(theta)                             (draft l.185)
    I_syn = T_aug(M_binary * G_sigma + eps_shot + eps_detector)  (draft l.187)

API
---
Standalone script::

    python src/utils/physics_augmentation.py --examples-dir \\
        experiments/ablations/t3_4_physics_aug/examples --seed 42

Dataset-level transform for the Stage 3 loader::

    from src.utils.physics_augmentation import PhysicsAugment
    aug = PhysicsAugment(prob=0.5, seed=42)
    image, mask = aug(image, mask, idx)   # image: torch [C,H,W], mask: torch [1,H,W]

Config-gated, OFF by default (see ``physics_augmentation:`` in
config/training_config.yaml and ``physics_aug_cfg`` in
src/stage3_unet/train.py).

Where the draft is under-specified, the simplest physically-plausible
option is taken and logged as deviation D8+ (see PROGRESS.md)::

    D8  material parameters (A, Z, rho per phase) + beam energy E0.
    D9  blur scale: probe/defocus-limited fixed sigma (R_KO >> pixel case).
    D10 edge-effect proxy: |grad M| rim instead of true incidence angle.
    D11 shot noise: Gaussian sqrt-intensity approx (no electron counts).
    D12 intensity levels: calibrated from 56 train tiles (seed 7).

numpy/torch only — no new heavyweight dependencies.
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Draft-verbatim physics + calibrated defaults
# ─────────────────────────────────────────────────────────────────────────────

# D8: effective material parameters. Matrix = bcc Fe; carbide = M7C3-type
# (Cr-rich carbide, mean atomic quantities). Textbook-plausible values;
# the draft names no elements, energies, or densities.
MATERIALS: Dict[str, Dict[str, float]] = {
    "matrix":  {"A": 55.845, "Z": 26.0, "rho": 7.874},   # bcc Fe
    "carbide": {"A": 40.0,   "Z": 18.6, "rho": 6.90},    # M7C3 approx mean
}

# D8: beam energy. Typical steel-SEM operating point; Rodare acquisition
# metadata does not record E0.
DEFAULT_E0_KEV = 15.0

# D9: probe/defocus-limited blur. At 15 kV, R_KO(Fe) ~ 1 um >> pixel
# (~0.05 um), so broadening is probe/defocus-limited, not interaction-
# volume-limited: fixed sub-pixel sigma preserves sub-3x3 specks.
DEFAULT_BLUR_SIGMA_PX = 0.8

# D10: secondary-yield edge gain (rim brightness per unit |grad M|).
DEFAULT_KAPPA_EDGE = 0.15

# D11: noise scales (normalised intensity units).
DEFAULT_SHOT_SCALE = 0.06
DEFAULT_DETECTOR_STD = 0.02

# D12: per-channel (matrix, carbide) intensity levels in whole-image
# z-scored 2ch units, measured on 56 positive train tiles (seed 7):
# ch0 (SE2): carbide +4.662 / matrix -0.065; ch1 (InLens): +2.885 / -0.054.
DEFAULT_LEVELS = {
    1: {"matrix": [-0.06], "carbide": [3.80]},
    2: {"matrix": [-0.065, -0.054], "carbide": [4.662, 2.885]},
}


# ─────────────────────────────────────────────────────────────────────────────
# Kanaya-Okayama model (draft l.183 verbatim)
# ─────────────────────────────────────────────────────────────────────────────

def kanaya_okayama_range(
    E0_keV: float,
    A: float,
    Z: float,
    rho: float,
) -> float:
    """Electron interaction range in micrometres (draft l.183)::

        R_KO = 0.0276 * A / (Z^0.889 * rho) * E0^1.67

    Parameters
    ----------
    E0_keV : primary beam energy in keV.
    A      : atomic weight (g/mol).
    Z      : atomic number.
    rho    : mass density (g/cm^3).
    """
    return 0.0276 * A / (Z ** 0.889 * rho) * E0_keV ** 1.67


def ko_ranges(E0_keV: float = DEFAULT_E0_KEV) -> Dict[str, float]:
    """R_KO per phase (um) for the default materials (D8)."""
    return {
        phase: kanaya_okayama_range(E0_keV, **mat)
        for phase, mat in MATERIALS.items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Synthesis building blocks
# ─────────────────────────────────────────────────────────────────────────────

def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur (draft G_sigma), replicate edge handling."""
    if sigma <= 0:
        return img
    from scipy.ndimage import gaussian_filter  # already a repo dependency
    return gaussian_filter(img, sigma=sigma, mode="nearest")


def _sobel_magnitude(mask: np.ndarray) -> np.ndarray:
    """|grad M| via Sobel filtering (D10 edge-effect proxy input)."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = kx.T
    padded = np.pad(mask, 1, mode="edge")
    gx = (padded[:-2, :-2] * -1 + padded[:-2, 1:-1] * 0 + padded[:-2, 2:] * 1
          + padded[1:-1, :-2] * -2 + padded[1:-1, 2:] * 2
          + padded[2:, :-2] * -1 + padded[2:, 2:] * 1)
    _ = kx, ky
    gy = (padded[:-2, :-2] * -1 + padded[:-2, 1:-1] * -2 + padded[:-2, 2:] * -1
          + padded[2:, :-2] * 1 + padded[2:, 1:-1] * 2 + padded[2:, 2:] * 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    m = mag.max()
    return mag / m if m > 0 else mag


@dataclass
class PhysicsParams:
    """All synthesis knobs (defaults = calibrated / physically plausible)."""
    E0_keV: float = DEFAULT_E0_KEV
    blur_sigma_px: float = DEFAULT_BLUR_SIGMA_PX     # D9
    kappa_edge: float = DEFAULT_KAPPA_EDGE           # D10
    shot_scale: float = DEFAULT_SHOT_SCALE           # D11
    detector_std: float = DEFAULT_DETECTOR_STD       # D11
    channels: int = 2
    matrix_levels: Optional[list] = None             # D12 (None -> defaults)
    carbide_levels: Optional[list] = None            # D12 (None -> defaults)
    geometric: bool = False  # T_aug geometric part (standalone/examples use)

    def levels(self) -> Tuple[np.ndarray, np.ndarray]:
        d = DEFAULT_LEVELS.get(self.channels, DEFAULT_LEVELS[2])
        m = np.asarray(self.matrix_levels if self.matrix_levels is not None
                       else d["matrix"], dtype=np.float64)
        c = np.asarray(self.carbide_levels if self.carbide_levels is not None
                       else d["carbide"], dtype=np.float64)
        return m, c

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> Optional["PhysicsParams"]:
        """None/disabled cfg -> None (loader stays bit-identical)."""
        if not cfg or not cfg.get("enabled", False):
            return None
        kw = {k: v for k, v in cfg.items() if k != "enabled"}
        # prob/seed belong to PhysicsAugment, not PhysicsParams.
        kw.pop("prob", None)
        kw.pop("seed", None)
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in kw.items() if k in known}
        return cls(**kw)


def synthesize_sem_tile(
    mask: np.ndarray,
    seed: int = 0,
    params: Optional[PhysicsParams] = None,
) -> np.ndarray:
    """Synthesise an SEM tile from a binary carbide mask (draft l.185-189).

    ``I_syn = T_aug(M_binary * G_sigma + eps_shot + eps_detector)``
    with secondary-yield edge term ``delta = kappa/|grad|`` rim (D10).

    Parameters
    ----------
    mask   : [H, W] binary {0, 1} (carbide = 1).
    seed   : RNG seed — same (mask, seed) gives bitwise-identical output.
    params : PhysicsParams (defaults used when None).

    Returns
    -------
    np.ndarray [C, H, W] float32 in whole-image z-scored 2ch units (D12),
    matching the real Stage-3 training tiles in shape/dtype/range.
    """
    params = params or PhysicsParams()
    rng = np.random.default_rng(seed)
    m = (np.asarray(mask) > 0.5).astype(np.float64)
    mat_levels, carb_levels = params.levels()
    C = params.channels
    H, W = m.shape

    # Base two-phase intensity field (per-channel calibrated levels, D12).
    base = np.zeros((C, H, W), dtype=np.float64)
    for c in range(C):
        base[c] = mat_levels[c] + (carb_levels[c] - mat_levels[c]) * m

    # D10: secondary-electron edge effect — grazing-incidence flanks emit
    # more SEs; true local angle theta is unavailable from a binary mask,
    # so the normalised |grad M| rim is the proxy, scaled by kappa.
    if params.kappa_edge > 0:
        rim = _sobel_magnitude(m)
        for c in range(C):
            base[c] += params.kappa_edge * (carb_levels[c] - mat_levels[c]) * rim

    # G_sigma defocus/probe blur (D9), applied per channel.
    for c in range(C):
        base[c] = _gaussian_blur(base[c], params.blur_sigma_px)

    # D11: shot noise (Gaussian sqrt-intensity approx) + detector noise.
    out = np.empty_like(base)
    for c in range(C):
        shot = rng.standard_normal((H, W)) * params.shot_scale \
            * np.sqrt(np.maximum(base[c] - base[c].min() + 1.0, 0.0))
        det = rng.standard_normal((H, W)) * params.detector_std
        out[c] = base[c] + shot + det

    # T_aug geometric part (draft): seeded rot90/flip only (photometric
    # T_aug duplicates the loader's own augmentation, so it stays there).
    if params.geometric:
        k = int(rng.integers(0, 4))
        out = np.rot90(out, k, axes=(1, 2)).copy()
        if bool(rng.integers(0, 2)):
            out = out[:, :, ::-1].copy()

    return out.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset-level transform for the Stage 3 loader
# ─────────────────────────────────────────────────────────────────────────────

class PhysicsAugment:
    """Dataset-level transform: with prob ``p``, replace a real tile's image
    with its Kanaya-Okayama synthetic-from-own-mask version (mask untouched).

    Deterministic: tile ``idx`` draws seed ``seed + idx`` — identical
    (seed, idx) always yields the identical synthetic tile, independent of
    epoch or worker. No val/test leakage: synthesis consumes only the
    train tile's own mask.
    """

    def __init__(
        self,
        prob: float = 0.5,
        seed: int = 42,
        params: Optional[PhysicsParams] = None,
    ) -> None:
        self.prob = float(prob)
        self.seed = int(seed)
        self.params = params or PhysicsParams()

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> Optional["PhysicsAugment"]:
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(
            prob=float(cfg.get("prob", 0.5)),
            seed=int(cfg.get("seed", 42)),
            params=PhysicsParams.from_config({"enabled": True, **cfg}),
        )

    def applies_to(self, idx: int) -> bool:
        """Seeded coin flip — deterministic per tile index."""
        rng = np.random.default_rng(self.seed + int(idx))
        return bool(rng.random() < self.prob)

    def __call__(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply (or skip) synthesis. Shapes/dtypes preserved."""
        if not self.applies_to(idx):
            return image, mask
        m = mask.detach().cpu().numpy()
        if m.ndim == 3 and m.shape[0] == 1:
            m = m[0]
        syn = synthesize_sem_tile(
            m, seed=self.seed + int(idx) + 0x9E37, params=self.params)
        C = image.shape[0]
        if syn.shape[0] != C:
            syn = syn[:C] if syn.shape[0] > C else np.repeat(syn, C, axis=0)[:C]
        return torch.from_numpy(syn).to(image.dtype), mask


# ─────────────────────────────────────────────────────────────────────────────
# Standalone CLI: before/after examples
# ─────────────────────────────────────────────────────────────────────────────

def _pick_diverse_tiles(data_root: str, seed: int, n: int = 6) -> list:
    """Pick tiles spanning small/large/dense/sparse carbides (seeded)."""
    from src.utils.data_loader import CarbideTileDataset
    ds = CarbideTileDataset(data_root, split="train", augment=False, seed=42,
                            in_channels=2, z_score=True)
    rng = np.random.default_rng(seed)
    fracs, comps = [], []
    order = np.arange(len(ds))
    rng.shuffle(order)
    for i in order[:400]:
        _, m, _ = ds[int(i)]
        a = (m.numpy()[0] > 0.5)
        fracs.append(float(a.mean()))
        if a.sum() > 0:
            import scipy.ndimage as ndi
            _, ncomp = ndi.label(a)
            comps.append(ncomp)
        else:
            comps.append(0)
    fracs = np.asarray(fracs)
    # Stratify: empty-ish, sparse-small, sparse-large, dense, many-component, median.
    picks = []
    cands = [
        np.argmin(np.abs(fracs - 0.001)),
        np.argmin(np.abs(fracs - 0.01)),
        np.argmin(np.abs(fracs - 0.03)),
        np.argmin(np.abs(fracs - 0.06)),
        np.argmin(np.abs(fracs - 0.10)),
        int(np.argsort(fracs)[len(fracs) // 2]),
    ]
    seen = set()
    for c in cands:
        gi = int(order[:400][int(c)])
        if gi not in seen:
            seen.add(gi)
            picks.append(gi)
        if len(picks) == n:
            break
    return [(ds, gi) for gi in picks]


def write_examples(examples_dir: str, data_root: str = "data",
                   seed: int = 42) -> None:
    """Write side-by-side real|synthetic PNGs with publication labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(examples_dir)
    out.mkdir(parents=True, exist_ok=True)
    aug = PhysicsAugment(prob=1.0, seed=seed)
    picks = _pick_diverse_tiles(data_root, seed)
    for k, (ds, gi) in enumerate(picks):
        image, mask, meta = ds[gi]
        syn, _ = aug(image, mask, gi)
        a = image.numpy()
        s = syn.numpy()
        m = mask.numpy()[0]
        vmin = min(a.min(), s.min())
        vmax = max(a.max(), s.max())
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
        axes[0].imshow(a[0], cmap="gray", vmin=vmin, vmax=vmax)
        axes[0].set_title("Real tile (SE2 ch)", fontsize=10)
        axes[1].imshow(s[0], cmap="gray", vmin=vmin, vmax=vmax)
        axes[1].set_title("Synthetic from its mask", fontsize=10)
        axes[2].imshow(m, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(f"GT mask (frac={m.mean():.3f})", fontsize=10)
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"T3.4 Kanaya-Okayama synthesis — tile idx {gi} "
                     f"(seed {seed})", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"example_{k:02d}_tile{gi}.png", dpi=150)
        plt.close(fig)
        log.info("wrote %s", out / f"example_{k:02d}_tile{gi}.png")


def main() -> None:
    p = argparse.ArgumentParser(description="T3.4 Kanaya-Okayama SEM synthesis")
    p.add_argument("--examples-dir", default="experiments/ablations/t3_4_physics_aug/examples")
    p.add_argument("--data-root", default="data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ko-report", action="store_true",
                   help="print R_KO per phase and exit")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                        datefmt="%H:%M:%S")
    if args.ko_report:
        for phase, r in ko_ranges().items():
            print(f"R_KO[{phase}] @ {DEFAULT_E0_KEV:g} keV = {r:.3f} um")
        return
    write_examples(args.examples_dir, args.data_root, args.seed)


if __name__ == "__main__":
    main()
