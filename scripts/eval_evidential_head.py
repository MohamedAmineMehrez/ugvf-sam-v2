"""scripts/eval_evidential_head.py
===============================
Stage-2 gate check: evidential-head fitness on holdout images.

Prints per-image hard Dice / ECE / NLL / AUC_all / AUC_boundary in the exact
table format of the T3.2 diagnostics report, so runs compare directly.
Inference only — never trains.

Usage:
  python scripts/eval_evidential_head.py --checkpoint <head.pt> --device cuda
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.ndimage import binary_dilation, binary_erosion  # noqa: E402

from src.stage2_sam2.sam2_wrapper import SAM2Wrapper  # noqa: E402
from src.utils.data_loader import CarbideHoldOutDataset  # noqa: E402
from src.utils.metrics import (dice_score, expected_calibration_error,  # noqa: E402
                               auroc_uncertainty)


def evaluate(checkpoint: str, device: str = "cuda", limit: int = 3):
    w = SAM2Wrapper(checkpoint="models/sam2/sam2.1_hiera_large.pt",
                    config_file="models/sam2/sam2.1_hiera_large.yaml",
                    device=device, mock_mode=False)
    w.load_head(checkpoint)
    w.eval()
    ds = CarbideHoldOutDataset(data_root="data")
    rows = []
    for idx in range(min(limit, len(ds))):
        image, gt_m, meta = ds[idx]
        with torch.no_grad():
            r = w.predict(image.unsqueeze(0).to(device))
            a = r.alpha
            S = a.sum(dim=1, keepdim=True)
            p = (a[:, 1:2] / S).clamp(1e-7, 1 - 1e-7)
            gt = gt_m.unsqueeze(0).to(device).float()
            pc, gc = p.cpu().numpy(), gt.cpu().numpy()
            pred_bin = (pc >= 0.5).astype(np.float32)
            err = (pred_bin != gc).astype(np.float32)
            U = r.u_composite.cpu().numpy()
            g2 = gc[0, 0] > 0.5
            bnd = binary_dilation(g2) ^ binary_erosion(g2)
            if bnd.sum() > 10 and err[0, 0][bnd].sum() > 0 and (err[0, 0][bnd] == 0).sum() > 0:
                auc_b = auroc_uncertainty(U[0, 0][bnd], err[0, 0][bnd])
            else:
                auc_b = float("nan")
            rows.append({
                "image": meta["stem"],
                "dice": round(dice_score(pc, gc), 4),
                "ece": round(expected_calibration_error(pc, gc), 4),
                "nll": round(float(-(gc * np.log(pc + 1e-7)
                                     + (1 - gc) * np.log(1 - pc + 1e-7)).mean()), 4),
                "auc_all": round(auroc_uncertainty(U.ravel(), err.ravel()), 4),
                "auc_boundary": round(auc_b, 4) if auc_b == auc_b else "nan",
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Stage-2 head gate check.")
    ap.add_argument("--checkpoint", required=True, help="Head .pt to evaluate")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=3)
    args = ap.parse_args()
    rows = evaluate(args.checkpoint, args.device, args.limit)
    print("| image | Dice | ECE | NLL | AUC_all | AUC_boundary |")
    print("|-------|------|-----|-----|---------|--------------|")
    for r in rows:
        print(f"| {r['image']} | {r['dice']} | {r['ece']} | {r['nll']} | "
              f"{r['auc_all']} | {r['auc_boundary']} |")


if __name__ == "__main__":
    main()
