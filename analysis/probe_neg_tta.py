"""Remaining no-training probes (USER-RUN GPU ~15-20 min, 20 tiles):
A) box+negatives (4 box corners inset 2px as background labels)
B) box+centre-point hybrid
C) TTA (h-flip mean of 2) on best arm
D) MC-dropout off (evidential head has dropout_p=0 -> deterministic; reports N/A)
Usage:
  python analysis/probe_neg_tta.py --device cuda --num-tiles 20
Paste table back. If none beats minmax-multibox baseline, close Stage 2.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import argparse
import numpy as np, torch
from src.utils.data_loader import CarbideTileDataset
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper, gt_mask_to_component_boxes
from src.utils.metrics import dice_score

def box_corners_neg(boxes, inset=2):
    pts = []
    for x0, y0, x1, y1 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        pts += [[x0 + inset, y0 + inset], [x1 - inset, y0 + inset],
                [x0 + inset, y1 - inset], [x1 - inset, y1 - inset]]
    return torch.tensor(pts, dtype=torch.float32) if pts else None

def run(device="cuda", num_tiles=20):
    ds = CarbideTileDataset(str(ROOT / "data"), split="test", augment=False, seed=42)
    w = SAM2Wrapper(device=device, mock_mode=False, rgb_mode="minmax")
    try:
        w.load_head(str(ROOT / "experiments/checkpoints/evidential_stage2_v2/best_head.pt"))
    except Exception as e:
        print("head warn:", e)
    w.eval()
    print("| tile | nbox | base | +neg | +hybrid | tta |")
    for idx in range(min(num_tiles, len(ds))):
        item = ds[idx]
        img, gt = item[0], item[1]
        if not torch.is_tensor(img):
            continue
        img1 = img[:1]
        g = np.asarray(gt).squeeze() > 0.5
        gc = g[None, None].astype(np.float32)
        boxes = gt_mask_to_component_boxes(g, min_area_px=9)
        if len(boxes) == 0:
            continue
        bt = torch.as_tensor(boxes)
        with torch.no_grad():
            base = w.predict_multi_box(img1.to(device), boxes=bt).probs.cpu().numpy()
            d0 = dice_score(base, gc)
            neg = box_corners_neg(bt)
            rn = w.predict_multi_box(img1.to(device), boxes=bt, neg_point=neg.to(device) if neg is not None else None).probs.cpu().numpy()
            dn = dice_score(rn, gc)
            cy, cx = np.where(g)
            pt = torch.tensor([[float(cx.mean()), float(cy.mean())]])
            rh = w.predict_multi_box(img1.to(device), boxes=bt, point=pt.to(device)).probs.cpu().numpy()
            dh = dice_score(rh, gc)
            f = torch.flip(img1, dims=[-1])
            rf = w.predict_multi_box(f.to(device), boxes=bt).probs.cpu().numpy()[..., ::-1]
            tta = 0.5 * (base + rf)
            dt = dice_score(tta, gc)
        print(f"| {idx} | {len(boxes)} | {d0:.4f} | {dn:.4f} | {dh:.4f} | {dt:.4f} |")
    print("DONE — paste back. Close Stage 2 if no column beats base by >0.02 mean.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-tiles", type=int, default=20)
    a = ap.parse_args()
    run(a.device, a.num_tiles)
