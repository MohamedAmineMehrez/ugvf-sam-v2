"""Compare legacy vs absolute U calibration (USER-RUN GPU, ~5 min, 3 holdout images).
Usage:
  python analysis/compare_calibration.py --device cuda --limit 3
Paste printed table back.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from scipy.ndimage import binary_dilation, binary_erosion
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.utils.data_loader import CarbideHoldOutDataset
from src.utils.metrics import dice_score, expected_calibration_error, auroc_uncertainty

def run_one(mode, rgb, device, limit):
    w = SAM2Wrapper(checkpoint="models/sam2/sam2.1_hiera_large.pt",
                    config_file="models/sam2/sam2.1_hiera_large.yaml",
                    device=device, mock_mode=False,
                    rgb_mode=rgb, calibration_mode=mode)
    w.load_head(str(ROOT/"experiments"/"checkpoints"/"evidential_stage2_v2"/"best_head.pt"))
    w.eval()
    ds = CarbideHoldOutDataset(data_root="data")
    print(f"## mode={mode} rgb={rgb}")
    print("| image | Dice | ECE | NLL | AUC_all | AUC_boundary | Umean |")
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
            nll = float(-(gc * np.log(pc + 1e-7) + (1 - gc) * np.log(1 - pc + 1e-7)).mean())
            ab = f"{auc_b:.4f}" if auc_b == auc_b else "nan"
            print(f"| {meta['stem']} | {dice_score(pc,gc):.4f} | {expected_calibration_error(pc,gc):.4f} | {nll:.4f} | {auroc_uncertainty(U.ravel(),err.ravel()):.4f} | {ab} | {U.mean():.4f} |")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=3)
    a = ap.parse_args()
    run_one("legacy", "minmax", a.device, a.limit)
    run_one("absolute", "minmax", a.device, a.limit)
    print("DONE — paste both tables back.")
