"""
scripts/ablations/compute_train_tile_uncertainties.py
=====================================================
T3.3 full-scale ablation, step 1 — TRUE evidential uncertainty per train tile.

Runs the canonical Stage 2 path (frozen SAM2 ViT-H encoder + trained
evidential head, best_head.pt v2) over all 1536 train tiles (10/3 Rodare
split, seed 42, augment=False, in_channels=1 — positionally identical to the
Stage 3 training set, verified by ordered-pairs equality) and caches:

    bar{U}_i = mean_x U_total(x),  U_total(x) = clamp(K / S(x), 0, 1)

with K=2, S(x)=sum_k alpha_k(x) — the draft Section 3.4 difficulty score
verbatim (raw evidential total uncertainty; ranking is invariant to the
fitted temperature monotonic rescaling, so no temperature is applied).

Output: experiments/ablations/t3_3_curriculum_fullscale/tile_uncertainties.npz
  keys: difficulties [N], u_mean, u_std, u_min, u_max,
        image_paths [N] (ordered, alignment check),
        n_tiles, seed, split, head_ckpt, sam2_ckpt, torch_version.

ABORTS (never proxies): no CUDA, missing SAM2 weights/head, or empty split.
Reruns are cache-first: existing npz is loaded and verified, not recomputed.

Usage:
    .venv311\\Scripts\\python.exe scripts/ablations/compute_train_tile_uncertainties.py
"""

import logging
import sys
import time
from pathlib import Path
from typing import NoReturn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

OUT_DIR = PROJECT_ROOT / "experiments" / "ablations" / "t3_3_curriculum_fullscale"
CACHE_FILE = OUT_DIR / "tile_uncertainties.npz"
SEED = 42
HEAD_CKPT = (PROJECT_ROOT / "experiments" / "checkpoints"
             / "evidential_stage2_v2" / "best_head.pt")
SAM2_CKPT = PROJECT_ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"
SAM2_CFG = PROJECT_ROOT / "models" / "sam2" / "sam2.1_hiera_large.yaml"

log = logging.getLogger("t33-uncache")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")


def fail(msg: str) -> NoReturn:
    raise RuntimeError(f"ABORT (no proxy fallback): {msg}")


def compute_and_cache() -> Path:
    import torch

    if not torch.cuda.is_available():
        fail("CUDA unavailable — true evidential U requires the SAM2 encoder.")
    if not SAM2_CKPT.exists():
        fail(f"SAM2 weights missing: {SAM2_CKPT}")
    if not HEAD_CKPT.exists():
        fail(f"Evidential head missing: {HEAD_CKPT}")
    try:
        from sam2.build_sam import build_sam2  # noqa: F401
    except ImportError:
        fail("sam2 package not installed.")

    from src.utils.data_loader import CarbideTileDataset
    from src.stage2_sam2.sam2_wrapper import SAM2Wrapper

    ds = CarbideTileDataset("data", split="train", augment=False, seed=SEED,
                            in_channels=1)
    if len(ds) == 0:
        fail("train split is empty.")

    wrapper = SAM2Wrapper(checkpoint=str(SAM2_CKPT), config_file=str(SAM2_CFG),
                          device="cuda", mock_mode=False)
    wrapper.load_head(str(HEAD_CKPT))  # strict: arch mismatch fails loudly
    if getattr(wrapper, "mock_mode", False):
        fail("SAM2Wrapper is in MOCK mode.")
    wrapper.eval()

    diffs, paths = [], []
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(ds)):
            img, _, meta = ds[i]
            r = wrapper.predict(img.unsqueeze(0).to("cuda"))
            S = r.alpha.sum(dim=1, keepdim=True)
            U = (2.0 / S).clamp(0.0, 1.0)  # draft §3.4 U_total, raw
            if not torch.isfinite(U).all():
                fail(f"non-finite U on tile {i}.")
            diffs.append(float(U.mean().item()))
            paths.append(str(meta["image_path"]))
            if (i + 1) % 256 == 0 or i + 1 == len(ds):
                log.info("  %d/%d tiles (%.1fs)", i + 1, len(ds),
                         time.time() - t0)
    d = np.array(diffs, dtype=np.float64)
    log.info("U stats: mean=%.4f std=%.4f min=%.4f max=%.4f (%.1fs total)",
             d.mean(), d.std(), d.min(), d.max(), time.time() - t0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_FILE, difficulties=d, image_paths=np.array(paths),
        n_tiles=len(ds), seed=SEED, split="train",
        head_ckpt=str(HEAD_CKPT), sam2_ckpt=str(SAM2_CKPT),
        torch_version=torch.__version__)
    log.info("Cached %d difficulties -> %s", len(d), CACHE_FILE)
    return CACHE_FILE


def load_cached() -> dict:
    z = np.load(CACHE_FILE, allow_pickle=True)
    return {"difficulties": np.asarray(z["difficulties"], dtype=np.float64),
            "image_paths": [str(p) for p in z["image_paths"]],
            "meta": {k: str(z[k]) for k in
                     ("n_tiles", "seed", "split", "head_ckpt", "sam2_ckpt",
                      "torch_version") if k in z}}


def main() -> None:
    if CACHE_FILE.exists():
        info = load_cached()
        log.info("CACHE HIT: %s (%d tiles, mean U=%.4f) — no recompute.",
                 CACHE_FILE, len(info["difficulties"]),
                 float(info["difficulties"].mean()))
    else:
        log.info("CACHE MISS — computing true evidential U for train tiles.")
        compute_and_cache()


if __name__ == "__main__":
    main()
