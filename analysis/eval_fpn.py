"""Eval FPN head: holdout gate (USER-RUN GPU ~5 min) + tile test (optional).
Usage:
  python analysis/eval_fpn.py --device cuda --limit 3
  python analysis/eval_fpn.py --device cuda --limit 3 --tiles 192
Paste tables back. Compares vs v2 (0.38/0.37/0.25, ECE~0.015, AUC 0.83/0.51).
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from scipy.ndimage import binary_dilation, binary_erosion
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage2_sam2.fpn_head import FPNEvidentialHead
from src.utils.data_loader import CarbideHoldOutDataset, CarbideTileDataset
from src.utils.metrics import dice_score, expected_calibration_error, auroc_uncertainty


def load_fpn(device):
    w = SAM2Wrapper(checkpoint="models/sam2/sam2.1_hiera_large.pt",
                    config_file="models/sam2/sam2.1_hiera_large.yaml",
                    device=device, mock_mode=False, rgb_mode="minmax")
    ckpt = torch.load(str(ROOT / "experiments/checkpoints/evidential_stage2_fpn/best_head.pt"),
                      map_location=device, weights_only=False)
    head = FPNEvidentialHead().to(device)
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    w.eval()
    return w, head


def holdout(device, limit):
    w, head = load_fpn(device)
    ds = CarbideHoldOutDataset(data_root="data")
    print("| image | Dice | ECE | NLL | AUC_all | AUC_boundary | Umean |")
    with torch.no_grad():
        for idx in range(min(limit, len(ds))):
            image, gt_m, meta = ds[idx]
            feats = w.encode_all(image.unsqueeze(0).to(device))
            a = head.upsample(head(feats), (image.shape[-2], image.shape[-1]))
            from src.stage2_sam2.uncertainty import UncertaintyDecomposer
            dec = UncertaintyDecomposer()
            r = dec(a)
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


def tiles(device, n=192):
    w, head = load_fpn(device)
    ds = CarbideTileDataset(str(ROOT / "data"), split="test", augment=False, seed=42)
    ds_vals = []
    with torch.no_grad():
        for idx in range(min(n, len(ds))):
            item = ds[idx]
            img, gt = item[0], item[1]
            if not torch.is_tensor(img):
                continue
            img1 = img[:1] if img.shape[0] >= 1 else img
            feats = w.encode_all(img1.unsqueeze(0).to(device) if img1.ndim == 3 else img1.to(device))
            H, W = img1.shape[-2:]
            a = head.upsample(head(feats), (H, W))
            p = (a[:, 1:2] / a.sum(dim=1, keepdim=True)).cpu().numpy()
            g = np.asarray(gt).squeeze()[None, None].astype(np.float32)
            if g.max() == 0:
                continue
            inter = (p * g).sum()
            ds_vals.append(float(2 * inter / (p.sum() + g.sum() + 1e-8)))
    import numpy as _np
    print(f"FPN tile Dice mean={_np.mean(ds_vals):.4f} std={_np.std(ds_vals):.4f} n={len(ds_vals)} (v2 tile-val was 0.8829)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--tiles", type=int, default=0)
    a = ap.parse_args()
    holdout(a.device, a.limit)
    if a.tiles:
        tiles(a.device, a.tiles)
    print("DONE — paste back.")
