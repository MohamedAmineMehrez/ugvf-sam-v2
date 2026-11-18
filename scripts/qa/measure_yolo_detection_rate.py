"""scripts/qa/measure_yolo_detection_rate.py (T0 acceptance probe)
==============================================================
Prompt-gate operating point + box-vs-GT localisation quality.

  (a) all holdout full images: direct single-shot vs detect_auto (tiled)
  (b) test tiles at 128px (detector's native training scale)
  (c) conf tradeoff sweep on holdout IF tiled rate < 6/10 at conf 0.25
  (d) T0 ACCEPTANCE EXTENSION: box-vs-GT IoU distribution on holdout images
      under tiled inference — median, IQR, P(IoU > 0.3). GT boxes are derived
      from holdout mask connected components (area >= --gt-min-area-px).

PASS thresholds for re-enabling the blend wiring (user decision, not this
script's): tiled detection on >= 6/10 holdout images AND median box-GT IoU
> 0.3 on BOTH directions below. This script REPORTS the numbers; it never
changes wiring.

Why two-sided: a degenerate detector can over-fire hundreds of sloppy boxes
per image and still score a high precision-style (pred->GT) median by volume
alone. The recall-style (GT->pred) median — per-carbide best IoU — is the
localisation gate that actually fails on degenerate Stage-1 weights
(measured 2026-09-12 on yolov8n_carbide_best.pt: prec ~0.82 PASS but
recall ~0.00-0.06 FAIL).

Inference only. Usage:
    python scripts/qa/measure_yolo_detection_rate.py [--weights ...] [--device cuda]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_yolo.inference import YOLODetector
from src.utils.data_loader import CarbideHoldOutDataset, CarbideTileDataset

DEFAULT_WEIGHTS = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt"


def _has_box(det):
    try:
        return det.best_box is not None
    except Exception:
        return False


def _gt_boxes_from_mask(mask_2d: np.ndarray, min_area_px: int = 9) -> np.ndarray:
    """GT boxes [M, 4] xyxy in pixel coords from mask connected components."""
    from scipy.ndimage import label as nd_label

    binary = (np.asarray(mask_2d) > 0).astype(np.uint8)
    lab, n = nd_label(binary)
    boxes = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < min_area_px:
            continue
        boxes.append([float(xs.min()), float(ys.min()),
                      float(xs.max()) + 1.0, float(ys.max()) + 1.0])
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.array(boxes, dtype=np.float64)


def _box_ious(pred: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """IoU of one pred box vs each GT box."""
    if len(gts) == 0:
        return np.zeros((0,))
    ix0 = np.maximum(pred[0], gts[:, 0])
    iy0 = np.maximum(pred[1], gts[:, 1])
    ix1 = np.minimum(pred[2], gts[:, 2])
    iy1 = np.minimum(pred[3], gts[:, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_p = max(0.0, pred[2] - pred[0]) * max(0.0, pred[3] - pred[1])
    area_g = (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1])
    return inter / np.clip(area_p + area_g - inter, 1e-9, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tile-size", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--gt-min-area-px", type=int, default=9,
                    help="min component area for a GT box (matches min_area_px policy)")
    args = ap.parse_args()

    def _detector(conf):
        return YOLODetector(weights=args.weights, conf_thresh=conf, device=args.device)

    yolo = _detector(args.conf)
    hds = CarbideHoldOutDataset(data_root="data")
    n_full = len(hds)
    n_direct = n_auto = 0
    all_prec_ious: list[float] = []   # pred->GT (precision-style)
    all_rec_ious: list[float] = []    # GT->pred (recall-style)
    with torch.no_grad():
        for i in range(n_full):
            img, mask, meta = hds[i]
            d = yolo.detect(img.to(args.device))
            a = yolo.detect_auto(img.to(args.device),
                                 tile_size=args.tile_size,
                                 overlap=args.overlap)
            n_direct += _has_box(d)
            n_auto += _has_box(a)
            gt = _gt_boxes_from_mask(mask.squeeze(0).cpu().numpy(),
                                     min_area_px=args.gt_min_area_px)
            pred = (a.boxes.cpu().numpy()
                    if _has_box(a) else np.zeros((0, 4)))
            prec = ([float(_box_ious(b, gt).max(initial=0.0)) for b in pred]
                    if len(gt) and len(pred) else [])
            rec = ([float(_box_ious(g, pred).max(initial=0.0)) for g in gt]
                   if len(pred) and len(gt) else [0.0] * len(gt))
            all_prec_ious.extend(prec)
            all_rec_ious.extend(rec)
            print(f"[DET] {meta['stem']}: direct={'YES' if _has_box(d) else 'no'} "
                  f"tiled={'YES n=' + str(a.n_detected) if _has_box(a) else 'no'} "
                  f"gt={len(gt)} "
                  f"prec_med={float(np.median(prec)) if prec else 0.0:.3f} "
                  f"rec_med={float(np.median(rec)) if len(rec) else 0.0:.3f}",
                  flush=True)
    print(f"[DET] holdout BEFORE (direct): {n_direct}/{n_full}", flush=True)
    print(f"[DET] holdout AFTER (tiled {args.tile_size}px): {n_auto}/{n_full}",
          flush=True)

    def _report(tag, vals):
        if not vals:
            print(f"[IOU] {tag}: no samples (median=0.000)", flush=True)
            return 0.0
        q = np.percentile(vals, [25, 50, 75])
        p30 = float(np.mean(np.array(vals) > 0.3))
        print(f"[IOU] {tag} (n={len(vals)}): "
              f"median={q[1]:.3f} IQR=[{q[0]:.3f},{q[2]:.3f}] P(IoU>0.3)={p30:.3f}",
              flush=True)
        return float(q[1])

    med_prec = _report("tiled pred->GT (precision-style)", all_prec_ious)
    med_rec = _report("tiled GT->pred (recall-style)", all_rec_ious)

    tds = CarbideTileDataset("data", split="test", augment=False, seed=42,
                             in_channels=1)
    N = min(30, len(tds))
    hit_tile = 0
    with torch.no_grad():
        for i in range(N):
            img, _, _ = tds[i]
            hit_tile += _has_box(yolo.detect(img.to(args.device)))
    print(f"[DET] test tiles 128px: {hit_tile}/{N} with box", flush=True)

    if n_auto < 6:
        print("[DET] below 6/10 target — conf tradeoff curve:", flush=True)
        for conf in (0.05, 0.10, 0.15, 0.25, 0.40):
            yd = _detector(conf)
            hit = 0
            with torch.no_grad():
                for i in range(n_full):
                    img, _, _ = hds[i]
                    hit += _has_box(yd.detect_auto(
                        img.to(args.device), tile_size=args.tile_size,
                        overlap=args.overlap))
            print(f"[DET] conf={conf:.2f}: {hit}/{n_full}", flush=True)

    gate_det = n_auto >= 6
    gate_prec = med_prec > 0.3
    gate_rec = med_rec > 0.3
    print(f"[GATE] tiled>=6/10: {'PASS' if gate_det else 'FAIL'} ({n_auto}/{n_full}) | "
          f"prec med>0.3: {'PASS' if gate_prec else 'FAIL'} ({med_prec:.3f}) | "
          f"rec med>0.3: {'PASS' if gate_rec else 'FAIL'} ({med_rec:.3f}) | "
          f"overall: {'PASS - wiring may be re-enabled by user' if (gate_det and gate_prec and gate_rec) else 'FAIL - wiring stays off'}",
          flush=True)


if __name__ == "__main__":
    main()
