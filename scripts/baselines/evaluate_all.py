"""
scripts/baselines/evaluate_all.py
==================================
Unified evaluation entry point for all UGVF-SEM baselines.

Computes per-baseline, per-tile and per-image-aggregate metrics:
  IoU, Dice, Precision, Recall, Hausdorff (95th percentile),
  shape compactness error.

Outputs:
  - Per-tile CSV: experiments/baselines/results/<baseline>_per_tile.csv
  - Per-image aggregate CSV: experiments/baselines/results/<baseline>_per_image.csv
  - Summary JSON: experiments/baselines/results/<baseline>_summary.json

This harness is reused by T5 — built clean.

Usage
-----
    # Evaluate all baselines
    python scripts/baselines/evaluate_all.py --data-root data

    # Evaluate a single baseline
    python scripts/baselines/evaluate_all.py --baseline unet --data-root data

    # Dry run (synthetic data, for testing)
    python scripts/baselines/evaluate_all.py --dry-run
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, PROJECT_ROOT)

from src.utils.metrics import (
    dice_score,
    iou_score,
    precision_score,
    recall_score,
    hausdorff_distance,
    shape_compactness,
    compactness_error,
)

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ALL_BASELINES = [
    "sauvola",
    "unet",
    "attention_unet",
    "deeplabv3plus",
    "sam2_zero_shot",
    "sam2_finetuned",
    "yolo_seg",
    "segsem_repro",
]

METRIC_KEYS = [
    "dice", "iou", "precision", "recall",
    "hausdorff_95", "compactness_pred", "compactness_error",
]

# Versioned per-seed checkpoints (reproducibility policy, REPRODUCING.md §4).
# Only used when --seed is passed; without it the legacy fixed paths above are
# used unchanged, which is what produced the recorded Table 5 CSVs.
#
# Known gaps (REPRODUCING.md §7): attention_unet seed 42 weights were lost
# before versioning began (its Table 5 row is the only surviving artifact), and
# SAM2-ft seed 42 in the table is the original 92-step run, not a retrained one.
SEED_CKPTS = {
    "unet": {
        42: "experiments/checkpoints/unet_seed42/best_model.pt",
        0: "experiments/checkpoints/unet_seed0/best_model.pt",
        1: "experiments/checkpoints/unet_seed1/best_model.pt",
    },
    "attention_unet": {
        0: "experiments/baselines/checkpoints/attention_unet_seed0/best_model.pt",
        1: "experiments/baselines/checkpoints/attention_unet_seed1/best_model.pt",
    },
    "deeplabv3plus": {
        42: "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt",
        0: "experiments/baselines/checkpoints/deeplabv3plus_seed0/best_model.pt",
        1: "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt",
    },
    "sam2_finetuned": {
        # Seed 42 is the ORIGINAL 92-step human-run fine-tune, not the retrained
        # uniform-protocol run (REPRODUCING.md §7.3). Its per-tile mean (0.6734)
        # is the Table 5 row and the seed-42 cell of Table 6; using
        # sam2_finetuned_seed42/ here would not match the paper.
        42: "experiments/baselines/checkpoints/sam2_finetuned/best_model.pt",
        0: "experiments/baselines/checkpoints/sam2_finetuned_seed0/best_model.pt",
        1: "experiments/baselines/checkpoints/sam2_finetuned_seed1/best_model.pt",
    },
    "yolo_seg": {
        42: "experiments/checkpoints/yolo_v2_seed42/yolov8n_carbide_best.pt",
        0: "experiments/checkpoints/yolo_seed0_true/yolov8n_carbide_best.pt",
        1: "experiments/checkpoints/yolo_seed1_true/yolov8n_carbide_best.pt",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Metric computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_tile_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    target_c0: float = 1.5454,
) -> Dict[str, float]:
    """
    Compute all metrics for a single tile.

    Parameters
    ----------
    pred       : [H, W] predicted probabilities or binary mask
    gt         : [H, W] ground-truth binary mask
    target_c0  : expected compactness from training data

    Returns
    -------
    dict of metric values
    """
    results = {}

    # Segmentation accuracy
    results["dice"] = dice_score(pred, gt, threshold=0.5)
    results["iou"] = iou_score(pred, gt, threshold=0.5)
    results["precision"] = precision_score(pred, gt, threshold=0.5)
    results["recall"] = recall_score(pred, gt, threshold=0.5)

    # Geometric
    results["hausdorff_95"] = hausdorff_distance(pred, gt, threshold=0.5)
    results["compactness_pred"] = shape_compactness(pred)
    results["compactness_error"] = compactness_error(pred, target_c0, threshold=0.5)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Baseline predictors (return [N, 1, H, W] probabilities)
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_to_4d(arr: np.ndarray, tile_hw: tuple = (128, 128)) -> np.ndarray:
    """
    Normalize any prediction array to [B, 1, H, W] float32.

    Accepts [H, W], [1, H, W], [B, H, W], [B, 1, H, W].
    Spatial mismatches are fixed with nearest-neighbor resampling
    (SAM2 occasionally returns masks at a different resolution than
    the input tile, which previously crashed np.concatenate with
    "all input arrays must have same number of dimensions").
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:          # [H, W] -> [1, 1, H, W]
        a = a[None, None]
    elif a.ndim == 3:
        # [1, H, W] (single tile) and [B=1, H, W] (batch of 1) both
        # normalize to [1, 1, H, W]; [B, H, W] -> [B, 1, H, W].
        if a.shape[0] == 1:
            a = a[None]      # [1, H, W] -> [1, 1, H, W]
        else:
            a = a[:, None]   # [B, H, W] -> [B, 1, H, W]
    elif a.ndim != 4:
        raise ValueError(f"Cannot normalize prediction with shape {arr.shape} to 4D")
    # Fix spatial mismatch (nearest = preserves binary masks)
    if a.shape[-2:] != tile_hw:
        import torch.nn.functional as F
        t = torch.from_numpy(a)
        t = F.interpolate(t.float(), size=tile_hw, mode="nearest")
        a = t.numpy().astype(np.float32)
    return np.ascontiguousarray(a, dtype=np.float32)


def _detect_unet_arch(state_dict) -> str:
    """Detect U-Net-family architecture from checkpoint keys."""
    keys = list(state_dict.keys())
    if any("attn_gate" in k for k in keys):
        return "attention_unet"
    if any("aspp" in k for k in keys):
        return "deeplabv3plus"
    return "unet"


def _load_unet_predictions(
    checkpoint_path: str,
    loader,
    device: torch.device,
) -> List[np.ndarray]:
    """Run U-Net (or Attention U-Net / DeepLabV3+) inference on loader."""
    from src.stage3_unet.model import UNet

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)

    arch = _detect_unet_arch(state_dict)
    if arch == "attention_unet":
        from src.baselines.attention_unet import AttentionUNet
        model = AttentionUNet(in_channels=2, out_channels=1).to(device)
    elif arch == "deeplabv3plus":
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False).to(device)
    else:
        model = UNet(in_channels=2, out_channels=1).to(device)

    log.info(f"  Detected architecture: {arch} for {checkpoint_path}")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    all_preds = []
    with torch.no_grad():
        for images, masks, _ in loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(_normalize_to_4d(probs))

    return all_preds


def _load_sam2_predictions(baseline, loader, device, finetuned_ckpt: Optional[str] = None):
    """Run SAM2 (zero-shot or fine-tuned) inference on loader."""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from torchvision.transforms import transforms as T

    ckpt_path = str(Path("models/sam2/sam2.1_hiera_large.pt").resolve())
    for cfg in [
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "sam2.1_hiera_l.yaml",
        str(Path("models/sam2/sam2.1_hiera_large.yaml").resolve()),
    ]:
        try:
            sam2_model = build_sam2(config_file=cfg, ckpt_path=ckpt_path, device=str(device))
            break
        except Exception:
            continue
    else:
        raise RuntimeError("Failed to load SAM2")

    if baseline == "sam2_finetuned":
        ckpt_file = finetuned_ckpt or "experiments/baselines/checkpoints/sam2_finetuned/best_model.pt"
        if Path(ckpt_file).exists():
            state = torch.load(ckpt_file, map_location=device, weights_only=False)
            sam2_model.load_state_dict(state, strict=False)
            log.info("  Loaded SAM2 fine-tuned weights")

    predictor = SAM2ImagePredictor(sam2_model)

    all_preds = []
    for images, masks, meta in loader:
        for i in range(images.shape[0]):
            img = images[i, 0].numpy()
            gt = np.asarray(masks[i].numpy(), dtype=np.float32)
            if gt.ndim == 3:
                gt = gt[0]  # tolerate [1, H, W] or [C, H, W] callers
            H, W = gt.shape[-2:]
            rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
            rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)

            ys, xs = np.where(gt > 0.5)
            if len(ys) == 0:
                all_preds.append(np.zeros((1, 1, H, W), dtype=np.float32))
                continue
            box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)

            predictor.reset_predictor()
            predictor.set_image(rgb)
            # Tolerant unpack: installed SAM2 versions differ — some return
            # (masks, scores, logits), others (masks, scores).
            out = predictor.predict(box=box, multimask_output=True)
            masks_pred, scores = out[0], out[1]
            best = int(np.argmax(np.asarray(scores)))
            pred = np.asarray(masks_pred[best], dtype=np.float32)
            # Normalize: masks are [H', W'] at SAM2 output resolution,
            # which may differ from the input tile — helper resamples.
            all_preds.append(_normalize_to_4d(pred, tile_hw=(H, W)))

    return all_preds


def _load_segsem_predictions(loader, device):
    """
    Run SegSEM repro on loader.

    SegSEMReproduction exposes quality_check/process_tile (no .predict(),
    no checkpoint_path/device kwargs). Per DEVIATION D20 the Sauvola
    baseline doubles as the SAM2 candidate input: each tile's Sauvola
    mask (ws=51, k=0.1 — best val sweep) is routed through the 3-stage
    quality check, with Sauvola-fallback + morphological postprocessing
    for rejected tiles.
    """
    from src.baselines.segsem import SegSEMReproduction
    from src.baselines.sauvola import SauvolaThreshold

    segsem = SegSEMReproduction(tau_conf=0.90)
    sauvola = SauvolaThreshold(window_size=51, k=0.1)
    segsem.reset_stats()

    all_preds = []
    with torch.no_grad():
        for images, masks, meta in loader:
            for i in range(images.shape[0]):
                tile = images[i:i + 1]  # [1, C, H, W]
                H, W = tile.shape[-2:]
                cand = sauvola(tile)[0, 0].numpy().astype(np.float32)
                # Candidate confidence: Sauvola has no IoU head; use a
                # fixed high confidence so routing is decided by the
                # topological + geometric checks (documented in D20).
                final, _ = segsem.process_tile(
                    cand, confidence=0.95, input_tensor=tile,
                )
                all_preds.append(_normalize_to_4d(final, tile_hw=(H, W)))

    log.info(f"  SegSEM fallback rate: {segsem.get_fallback_rate():.3f}")
    return all_preds


def _load_yolo_predictions(loader, device, ckpt_path: str = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt", conf: float = 0.25):
    """
    Run YOLO-seg inference on loader and rasterize instance masks.

    Each 2ch tile is rendered as RGB (ch0 duplicated, min-max scaled
    to uint8), passed through the Ultralytics YOLOv8-seg checkpoint, and
    instance masks are unioned (any-instance foreground wins) into a
    single [1, 1, H, W] binary tile. Tiles with no detections yield zeros.
    conf: YOLO confidence threshold (T4 protocol: 0.25; lower to diagnose
    score-calibration variance across seeds — same weights, more boxes).
    """
    from ultralytics import YOLO

    model = YOLO(ckpt_path)
    all_preds = []
    for images, masks, meta in loader:
        for i in range(images.shape[0]):
            img = images[i, 0].numpy().astype(np.float32)
            H, W = img.shape
            rgb = np.stack([img, img, img], axis=-1)
            rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)
            res = model.predict(rgb, verbose=False, conf=conf)[0]
            if res.masks is not None and len(res.masks) > 0:
                m = res.masks.data.cpu().numpy()  # [N, h, w] in image coords
                union = (m.max(axis=0) > 0.5).astype(np.float32)
                # Resample to tile size if YOLO letterboxed the input
                if union.shape != (H, W):
                    import torch.nn.functional as F
                    union = F.interpolate(
                        torch.from_numpy(union)[None, None].float(),
                        size=(H, W), mode="nearest",
                    )[0, 0].numpy()
                all_preds.append(_normalize_to_4d(union, tile_hw=(H, W)))
            else:
                all_preds.append(np.zeros((1, 1, H, W), dtype=np.float32))
    return all_preds


def _evaluate_loader(
    pred_probs_list: List[np.ndarray],
    loader,
    baseline_name: str,
    output_dir: Path,
    target_c0: float = 1.5454,
) -> Dict[str, float]:
    """
    Evaluate predictions against GT from a loader.

    Returns aggregate metrics dict.
    """
    tile_metrics_all = []
    tile_idx = 0

    # Normalize every chunk to [B, 1, H, W] BEFORE concatenating so a
    # single odd-shaped prediction cannot crash the whole sweep with
    # "ValueError: all input arrays must have same number of dimensions".
    normed = []
    ref_hw = None
    for chunk in pred_probs_list:
        c = np.asarray(chunk, dtype=np.float32)
        if c.ndim == 4:
            hw = c.shape[-2:]
        elif c.ndim == 3:
            hw = c.shape[-2:]
        elif c.ndim == 2:
            hw = c.shape
        else:
            raise ValueError(f"Prediction chunk with shape {c.shape} is not concatenable")
        ref_hw = ref_hw or hw
        normed.append(_normalize_to_4d(c, tile_hw=ref_hw))
    try:
        all_preds = np.concatenate(normed, axis=0)
    except ValueError as e:
        shapes = [np.asarray(c).shape for c in pred_probs_list]
        raise ValueError(
            f"np.concatenate failed over {len(shapes)} chunks; "
            f"raw shapes={shapes[:8]}{'...' if len(shapes) > 8 else ''}. "
            f"After normalization: {[c.shape for c in normed[:8]]}. "
            f"Original error: {e}"
        ) from e

    for batch_images, batch_masks, batch_meta in loader:
        batch_np = batch_masks.numpy()
        B = batch_np.shape[0]
        for i in range(B):
            if all_preds.ndim == 4:
                pred = all_preds[tile_idx, 0]
            elif all_preds.ndim == 3:
                pred = all_preds[tile_idx]
            else:
                pred = all_preds[tile_idx]
            gt = batch_np[i, 0]

            metrics = compute_tile_metrics(pred, gt, target_c0)
            tile_metrics_all.append(metrics)
            tile_idx += 1

    # Aggregate
    agg = {}
    for key in METRIC_KEYS:
        values = [m[key] for m in tile_metrics_all if np.isfinite(m[key])]
        agg[key] = float(np.mean(values)) if values else float("nan")
        agg[f"{key}_std"] = float(np.std(values)) if values else float("nan")
        agg[f"{key}_median"] = float(np.median(values)) if values else float("nan")

    agg["n_tiles"] = len(tile_metrics_all)
    agg["baseline"] = baseline_name

    return agg, tile_metrics_all


def _save_results(
    baseline_name: str,
    agg: Dict[str, float],
    tile_metrics: List[Dict],
    output_dir: Path,
):
    """Save per-tile CSV and summary JSON."""
    # Tolerate a stale/broken junction or symlink at output_dir (Windows): a
    # broken reparse point makes mkdir() raise FileExistsError even though the
    # path is not a usable directory. Remove it and recreate as a real dir.
    if not output_dir.exists() or not output_dir.is_dir():
        try:
            if output_dir.is_symlink() or output_dir.exists() is False:
                output_dir.unlink(missing_ok=True)
        except OSError:
            pass
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-tile CSV
    csv_path = output_dir / f"{baseline_name}_per_tile.csv"
    if tile_metrics:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=tile_metrics[0].keys())
            writer.writeheader()
            writer.writerows(tile_metrics)
        log.info(f"  Saved per-tile CSV: {csv_path}")

    # Summary JSON
    json_path = output_dir / f"{baseline_name}_summary.json"
    with open(json_path, "w") as f:
        json.dump(agg, f, indent=2, default=str)
    log.info(f"  Saved summary: {json_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic dry-run (for testing the harness itself)
# ─────────────────────────────────────────────────────────────────────────────

def dry_run():
    """Test the evaluation harness with synthetic data."""
    log.info("=" * 60)
    log.info("DRY RUN: Testing evaluation harness with synthetic data")
    log.info("=" * 60)

    rng = np.random.default_rng(42)
    H, W = 128, 128

    # Synthetic GT: ~4% positive
    gt = (rng.random((H, W)) > 0.96).astype(np.float32)

    # Synthetic predictions
    perfect_pred = gt.copy()
    noisy_pred = np.clip(gt + rng.normal(0, 0.3, (H, W)), 0, 1).astype(np.float32)
    bg_pred = np.zeros((H, W), dtype=np.float32)

    output_dir = Path("experiments/baselines/results")

    for name, pred in [("perfect", perfect_pred), ("noisy", noisy_pred), ("background", bg_pred)]:
        metrics = compute_tile_metrics(pred, gt)
        log.info(f"\n  {name}:")
        for k, v in metrics.items():
            log.info(f"    {k}: {v:.4f}")

        agg = {k: v for k, v in metrics.items()}
        agg["baseline"] = f"dryrun_{name}"
        agg["n_tiles"] = 1
        _save_results(f"dryrun_{name}", agg, [metrics], output_dir)

    # Verify metric correctness
    perfect_metrics = compute_tile_metrics(gt, gt)
    assert perfect_metrics["dice"] > 0.99, f"Perfect Dice should be ~1.0, got {perfect_metrics['dice']}"
    assert perfect_metrics["iou"] > 0.99, f"Perfect IoU should be ~1.0, got {perfect_metrics['iou']}"
    assert perfect_metrics["hausdorff_95"] == 0.0, f"Perfect HD95 should be 0, got {perfect_metrics['hausdorff_95']}"

    bg_metrics = compute_tile_metrics(bg_pred, gt)
    assert bg_metrics["dice"] < 0.1, f"Background Dice should be ~0, got {bg_metrics['dice']}"

    log.info("\n" + "=" * 60)
    log.info("DRY RUN PASSED ✓")
    log.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate all UGVF-SEM baselines")
    parser.add_argument("--baseline", type=str, default=None,
                        choices=ALL_BASELINES + [None],
                        help="Evaluate a single baseline (default: all)")
    parser.add_argument("--baselines", type=str, default=None,
                        help="Comma-separated subset, e.g. unet,yolo_seg "
                             "(default: all). Useful with --seed to avoid "
                             "re-running seed-independent baselines.")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Default: experiments/baselines/results, or "
                             "experiments/baselines/results_seed<SEED> with --seed")
    parser.add_argument("--seed", type=int, default=None,
                        help="Evaluate the versioned per-seed checkpoints for this "
                             "seed (REPRODUCING.md section 4). Omit for the legacy "
                             "fixed deployment paths used by Table 5.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run with synthetic data (no real data needed)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--yolo-conf", type=float, default=0.25,
                        help="YOLO confidence threshold (T4 protocol: 0.25; "
                             "lower (e.g. 0.10/0.05) only to diagnose score-"
                             "calibration variance across seeds)")
    args = parser.parse_args()

    if args.dry_run:
        dry_run()
        return

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "cpu" else args.device))

    from src.utils.data_loader import get_tile_loaders
    _, _, test_loader = get_tile_loaders(
        args.data_root, batch_size=32, seed=42, in_channels=2, num_workers=0
    )

    output_dir = Path(args.output_dir or (
        f"experiments/baselines/results_seed{args.seed}" if args.seed is not None
        else "experiments/baselines/results"))
    selection = None
    if args.baselines:
        selection = [b.strip() for b in args.baselines.split(",") if b.strip()]
        unknown = [b for b in selection if b not in ALL_BASELINES]
        if unknown:
            parser.error(f"unknown baseline(s) in --baselines: {', '.join(unknown)}")
    elif args.baseline:
        selection = [args.baseline]
    baselines_to_eval = selection or ALL_BASELINES

    for baseline in baselines_to_eval:
        log.info(f"\n{'='*60}")
        log.info(f"Evaluating: {baseline}" + (f" (seed {args.seed})" if args.seed is not None else ""))
        log.info(f"{'='*60}")

        t0 = time.time()
        ckpt_used = None

        # Versioned per-seed checkpoint resolution (only with --seed).
        seeded_ckpt = None
        if args.seed is not None and baseline in SEED_CKPTS:
            seeded_ckpt = SEED_CKPTS[baseline].get(args.seed)
            if seeded_ckpt is None:
                log.warning(f"  No seed-{args.seed} checkpoint recorded for {baseline} — skipping")
                continue
            if not Path(seeded_ckpt).exists():
                log.warning(f"  Seed-{args.seed} checkpoint missing: {seeded_ckpt} — skipping")
                continue
            log.info(f"  Using versioned checkpoint: {seeded_ckpt}")

        if baseline == "sauvola":
            from src.baselines.sauvola import SauvolaThreshold
            model = SauvolaThreshold(window_size=51, k=0.1)
            all_preds = []
            with torch.no_grad():
                for images, masks, _ in test_loader:
                    pred = model(images)
                    all_preds.append(pred.numpy())

        elif baseline in ("unet", "attention_unet", "deeplabv3plus"):
            ckpt_map = {
                "unet": "experiments/checkpoints/unet/best_model.pt",
                "attention_unet": "experiments/baselines/checkpoints/attention_unet/best_model.pt",
                "deeplabv3plus": "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt",
            }
            ckpt = seeded_ckpt or ckpt_map.get(baseline)
            if ckpt and Path(ckpt).exists():
                ckpt_used = ckpt
                all_preds = _load_unet_predictions(ckpt, test_loader, device)
            else:
                log.warning(f"  Checkpoint not found: {ckpt} — skipping")
                continue

        elif baseline == "yolo_seg":
            ckpt = seeded_ckpt or "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt"
            if Path(ckpt).exists():
                ckpt_used = ckpt
                log.info("  YOLO-seg: evaluating from T0-T1 checkpoint (polygon-to-raster)")
                all_preds = _load_yolo_predictions(test_loader, device, ckpt, conf=args.yolo_conf)
            else:
                log.warning(f"  Checkpoint not found: {ckpt} — skipping")
                continue

        elif baseline in ("sam2_zero_shot", "sam2_finetuned"):
            if baseline == "sam2_finetuned":
                ckpt_used = seeded_ckpt or "experiments/baselines/checkpoints/sam2_finetuned/best_model.pt"
            all_preds = _load_sam2_predictions(
                baseline, test_loader, device, finetuned_ckpt=seeded_ckpt)

        elif baseline == "segsem_repro":
            all_preds = _load_segsem_predictions(test_loader, device)

        else:
            log.warning(f"  Unknown baseline: {baseline}")
            continue

        # Compute metrics
        agg, tile_metrics = _evaluate_loader(
            all_preds, test_loader, baseline, output_dir
        )

        # Provenance: which seed / checkpoint file produced this row.
        agg["seed"] = args.seed
        agg["checkpoint"] = ckpt_used
        agg["yolo_conf"] = args.yolo_conf if baseline == "yolo_seg" else None

        # Save
        _save_results(baseline, agg, tile_metrics, output_dir)

        # Print headline
        log.info(f"\n  === {baseline} headline metrics ===")
        for key in ["dice", "iou", "precision", "recall", "hausdorff_95", "compactness_error"]:
            v = agg.get(key, float("nan"))
            log.info(f"    {key:20s}: {v:.4f}")

        log.info(f"  Wall clock: {time.time()-t0:.1f}s")

    # Regenerate Table 2 draft from all available summary JSONs (full sweep only)
    if selection is None:
        _write_table2(output_dir)


def _write_table2(output_dir: Path):
    """Aggregate per-baseline summaries into experiments/baselines/table2_draft.csv."""
    import csv as _csv

    rows = []
    for baseline in ALL_BASELINES:
        sp = output_dir / f"{baseline}_summary.json"
        if not sp.exists():
            log.warning(f"  Table2: no summary for {baseline} — skipped")
            continue
        with open(sp) as f:
            s = json.load(f)
        rows.append({
            "Baseline": baseline,
            "Dice": round(s.get("dice", float("nan")), 4),
            "IoU": round(s.get("iou", float("nan")), 4),
            "Precision": round(s.get("precision", float("nan")), 4),
            "Recall": round(s.get("recall", float("nan")), 4),
            "HD95 (px)": round(s.get("hausdorff_95", float("nan")), 2),
            "Compactness Error": round(s.get("compactness_error", float("nan")), 4),
            "n_tiles": s.get("n_tiles", ""),
        })

    if not rows:
        log.warning("  Table2: no summaries found — nothing written")
        return

    out = Path("experiments/baselines/table2_draft.csv")
    with open(out, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log.info(f"  Table2 draft written: {out} ({len(rows)}/{len(ALL_BASELINES)} baselines)")


if __name__ == "__main__":
    main()
