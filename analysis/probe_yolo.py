"""YOLO deployment probe (USER-RUN, ~5 min GPU, no training).
Counts boxes + GT overlap on 3 holdout images to decide retrain vs sliding-window.
Usage:
  python analysis/probe_yolo.py --device cuda
Paste printed table back.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.stage1_yolo.inference import YOLODetector
from src.utils.data_loader import CarbideHoldOutDataset

def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + bb - inter + 1e-8)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    det = YOLODetector(device=a.device, conf_thresh=a.conf)
    ds = CarbideHoldOutDataset(data_root="data")
    print("| image | n_boxes | max_box_gt_overlap |")
    for idx in range(min(3, len(ds))):
        image, gt_m, meta = ds[idx]
        res = det.detect_auto(image)
        boxes = getattr(res, "boxes", res) if not isinstance(res, list) else res
        try:
            import numpy as np
            from scipy.ndimage import label as _label
            m = gt_m.numpy().squeeze() > 0.5 if hasattr(gt_m, "numpy") else np.asarray(gt_m).squeeze() > 0.5
            lab, n = _label(m.astype(np.uint8))
            gt_boxes = []
            for i in range(1, n + 1):
                ys, xs = (lab == i).nonzero() if hasattr((lab == i), "nonzero") else (None, None)
                import numpy as _np
                ys, xs = _np.where(lab == i)
                if len(xs) == 0:
                    continue
                gt_boxes.append((float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
        except Exception as e:
            gt_boxes = []
            print("gt box warn", e)
        nb = len(boxes) if boxes is not None else 0
        best = 0.0
        if nb and gt_boxes:
            bl = boxes.tolist() if hasattr(boxes, "tolist") else list(boxes)
            for b in bl:
                bb = b[:4] if len(b) >= 4 else b
                for g in gt_boxes:
                    best = max(best, box_iou(bb, g))
        print(f"| {meta['stem']} | {nb} | {best:.4f} |")
    print("DONE — if max overlap <0.1 on all 3, YOLO prompts are background (retrain needed).")
