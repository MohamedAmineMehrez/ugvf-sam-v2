"""scripts/debug_unet_ab.py (TEMP Step-2 probe, delete or keep under scripts/).

A/B/C/D isolation of the Stage-3 zero-Dice collapse. Same checkpoint everywhere:
  A: test tile via CarbideTileDataset exactly as T2.3 (2ch, z-scored .pt).
  B: full holdout WD6mm_31 exactly as trace_stage_metrics.py ([0,1] duplicated).
  C: full holdout WD6mm_31 but per-image z-scored (isolates normalization).
  D: 128x128 carbide-centered crop, trace-style dup (isolates geometry).
Readout: A ok + D fail => preprocessing guilty. D ok + B fail => geometry guilty.
"""

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.stage3_unet.model import UNet, load_carde_weights
from src.utils.data_loader import CarbideHoldOutDataset, CarbideTileDataset
from src.utils.metrics import dice_score


def stats(tag, p):
    p = np.asarray(p, dtype=np.float32)
    print(f"[AB] {tag}: shape={p.shape} min={p.min():.4f} "
          f"max={p.max():.4f} mean={p.mean():.6f}", flush=True)


def main():
    device = "cuda"
    unet = UNet(in_channels=2, out_channels=1).to(device)
    unet = load_carde_weights(
        unet, "experiments/checkpoints/unet/best_model.pt", device=device)
    unet.eval()

    # ── A: T2.3 tile path ────────────────────────────────────────────────
    ds = CarbideTileDataset("data", split="test", augment=False, seed=42,
                            in_channels=2, z_score=False)
    img, mask, meta = ds[6]
    with torch.no_grad():
        pr = torch.sigmoid(unet(img.unsqueeze(0).to(device))).cpu().numpy()
    print(f"[AB] A tile dice={dice_score(pr, mask.numpy()):.4f} "
          f"({Path(meta['image_path']).name})", flush=True)
    stats("A tile input", img.numpy())
    stats("A tile probs", pr)

    # ── Holdout WD6mm_31 ─────────────────────────────────────────────────
    hds = CarbideHoldOutDataset(data_root="data")
    him, hmask, hmeta = hds[0]
    print(f"[AB] holdout: {hmeta['stem']} shape={tuple(him.shape)}",
          flush=True)
    stats("holdout raw image", him.numpy())
    stats("holdout gt", hmask.numpy())

    with torch.no_grad():
        # B: trace path
        b_in = him.unsqueeze(0).repeat(1, 2, 1, 1).to(device)
        pb = torch.sigmoid(unet(b_in)).cpu().numpy()
        print(f"[AB] B full-trace-dup dice={dice_score(pb, hmask.numpy()):.4f}",
              flush=True)
        stats("B probs", pb)

        # C: z-scored full image
        z = him.numpy().astype(np.float32)
        z = (z - z.mean()) / (z.std() + 1e-8)
        z = np.concatenate([z, z], axis=0)  # [1,H,W] -> [2,H,W]
        c_in = torch.from_numpy(z).unsqueeze(0).to(device)
        pc = torch.sigmoid(unet(c_in)).cpu().numpy()
        print(f"[AB] C full-zscored dice={dice_score(pc, hmask.numpy()):.4f}",
              flush=True)
        stats("C probs", pc)

        # D: carbide-centered 128-crop, trace-style preprocessing
        ys, xs = np.where(hmask[0].numpy() > 0)
        cy, cx = int(ys.mean()), int(xs.mean())
        y0 = min(max(cy - 64, 0), him.shape[1] - 128)
        x0 = min(max(cx - 64, 0), him.shape[2] - 128)
        crop, cmask = him[:, y0:y0 + 128, x0:x0 + 128], hmask[:, y0:y0 + 128, x0:x0 + 128]
        d_in = crop.unsqueeze(0).repeat(1, 2, 1, 1).to(device)
        pd = torch.sigmoid(unet(d_in)).cpu().numpy()
        print(f"[AB] D crop128-tracedup dice={dice_score(pd, cmask.numpy()):.4f} "
              f"carb_frac={cmask.numpy().mean():.4f}", flush=True)
        stats("D probs", pd)


if __name__ == "__main__":
    main()
