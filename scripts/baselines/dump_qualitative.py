"""
scripts/baselines/dump_qualitative.py
=====================================
RUN #9 — Qualitative sample dumps for T4 (feeds T7.4 failure gallery).

For each of the first K test tiles, saves one PNG panel per baseline:
SEM (ch0) with GT contour (green) + predicted contour (red) overlaid,
plus a GT-vs-pred Dice title. CPU baselines run by default; SAM2/YOLO
need GPU and live behind --include-heavy.

Usage
-----
    # Fast CPU pass (sauvola + unet-family + segsem, ~1-2 min)
    python scripts/baselines/dump_qualitative.py --num-tiles 4

    # Full pass incl. SAM2 zero-shot/finetuned + YOLO (needs GPU)
    python scripts/baselines/dump_qualitative.py --num-tiles 4 --include-heavy

    # Smoke test (<30 s)
    python scripts/baselines/dump_qualitative.py --num-tiles 1 --baselines sauvola
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.data_loader import get_tile_loaders
from src.utils.metrics import dice_score

CPU_BASELINES = ["sauvola", "unet", "attention_unet", "deeplabv3plus", "segsem_repro"]
HEAVY_BASELINES = ["sam2_zero_shot", "sam2_finetuned", "yolo_seg"]
ALL = CPU_BASELINES + HEAVY_BASELINES


def _predict_cpu(baseline, tiles, device):
    """Run CPU baselines on a [K, C, H, W] tile batch. Returns {baseline: [K, H, W]}."""
    from scripts.baselines.evaluate_all import (
        _load_segsem_predictions,
        _load_unet_predictions,
        _normalize_to_4d,
    )
    from src.baselines.sauvola import SauvolaThreshold
    from torch.utils.data import DataLoader, TensorDataset

    class _D(TensorDataset):
        def __getitem__(self, i):
            img, m = self.tensors[0][i], self.tensors[1][i]
            return img, m, {"idx": i}

    imgs = torch.stack([t[1] for t in tiles])
    masks = torch.stack([t[2] for t in tiles]).unsqueeze(1)  # [K,H,W] -> [K,1,H,W]
    loader = DataLoader(_D(imgs, masks), batch_size=32)

    if baseline == "sauvola":
        model = SauvolaThreshold(window_size=51, k=0.1)
        with torch.no_grad():
            chunks = [_normalize_to_4d(model(b[0]).numpy()) for b in loader]
    elif baseline in ("unet", "attention_unet", "deeplabv3plus"):
        ckpt_map = {
            "unet": "experiments/checkpoints/unet/best_model.pt",
            "attention_unet": "experiments/baselines/checkpoints/attention_unet/best_model.pt",
            "deeplabv3plus": "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt",
        }
        chunks = _load_unet_predictions(ckpt_map[baseline], loader, device)
    elif baseline == "segsem_repro":
        chunks = _load_segsem_predictions(loader, device)
    else:
        raise ValueError(baseline)
    return np.concatenate(chunks, axis=0)[:, 0]


def _predict_heavy(baseline, tiles, device):
    """Run SAM2/YOLO on tiles one by one. Returns [K, H, W]."""
    from scripts.baselines.evaluate_all import (
        _load_sam2_predictions,
        _load_yolo_predictions,
    )
    from torch.utils.data import DataLoader, TensorDataset

    class _D(TensorDataset):
        def __getitem__(self, i):
            img, m = self.tensors[0][i], self.tensors[1][i]
            return img, m, {"idx": i}

    imgs = torch.stack([t[1] for t in tiles])
    masks = torch.stack([t[2] for t in tiles]).unsqueeze(1)  # [K,H,W] -> [K,1,H,W]
    loader = DataLoader(_D(imgs, masks), batch_size=32)
    if baseline in ("sam2_zero_shot", "sam2_finetuned"):
        chunks = _load_sam2_predictions(baseline, loader, device)
    else:
        chunks = _load_yolo_predictions(
            loader, device,
            "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt",
        )
    return np.concatenate(chunks, axis=0)[:, 0]


def main():
    ap = argparse.ArgumentParser(description="RUN #9 qualitative dumps")
    ap.add_argument("--num-tiles", type=int, default=4)
    ap.add_argument("--tile-ids", type=str, default=None,
                    help="comma-separated test row indices (e.g. 104,168,50,155,77); overrides --num-tiles")
    ap.add_argument("--baselines", type=str, default=None,
                    help="comma-separated subset (default: all applicable)")
    ap.add_argument("--include-heavy", action="store_true",
                    help="also run SAM2 + YOLO (needs GPU)")
    ap.add_argument("--out-dir", type=str,
                    default="experiments/baselines/qualitative")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "cpu" else args.device))

    wanted = args.baselines.split(",") if args.baselines else (
        ALL if args.include_heavy else CPU_BASELINES)
    wanted = [b.strip() for b in wanted if b.strip() in ALL]

    _, _, test_loader = get_tile_loaders(
        "data", batch_size=1, seed=42, in_channels=2, num_workers=0)

    tiles = []
    want_ids = None
    if args.tile_ids:
        want_ids = [int(x) for x in args.tile_ids.split(",") if x.strip() != ""]
    for j, (img, mask, meta) in enumerate(test_loader):
        if want_ids is not None and j not in want_ids:
            continue
        tiles.append((j, img[0], mask[0, 0], meta))
        if want_ids is None and len(tiles) >= args.num_tiles:
            break
        if want_ids is not None and len(tiles) >= len(want_ids):
            break
    print(f"Loaded {len(tiles)} test tiles")

    preds = {}
    for b in wanted:
        try:
            if b in CPU_BASELINES:
                preds[b] = _predict_cpu(b, tiles, device)
            else:
                preds[b] = _predict_heavy(b, tiles, device)
            print(f"  {b}: ok")
        except Exception as e:
            print(f"  {b}: SKIPPED ({type(e).__name__}: {e})")
            import traceback
            traceback.print_exc()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_saved = 0
    for i, (tid, img, gt, meta) in enumerate(tiles):
        sem = img[0].numpy() if img.ndim == 3 else img.numpy()
        gt_np = gt.numpy()
        for b, pmasks in preds.items():
            p = (pmasks[i] > 0.5).astype(np.float32)
            d = dice_score(p, gt_np, threshold=0.5)
            fig, axes = plt.subplots(1, 2, figsize=(9, 4))
            axes[0].imshow(sem, cmap="gray")
            axes[0].contour(gt_np, colors="lime", linewidths=0.8)
            axes[0].set_title(f"tile {tid:02d} SEM + GT")
            axes[0].axis("off")
            axes[1].imshow(sem, cmap="gray")
            axes[1].contour(gt_np, colors="lime", linewidths=0.8)
            axes[1].contour(p, colors="red", linewidths=0.8)
            axes[1].set_title(f"{b} pred (red) Dice={d:.3f}")
            axes[1].axis("off")
            plt.tight_layout()
            plt.savefig(out_dir / f"tile_{tid:02d}_{b}.png", dpi=100)
            plt.close()
            n_saved += 1
    print(f"Saved {n_saved} overlays to {out_dir} "
          f"({len(tiles)} tiles x {len(preds)} baselines)")


if __name__ == "__main__":
    main()
