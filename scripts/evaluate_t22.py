"""
scripts/evaluate_t22.py
========================
Evaluation script for Task T2.2 (Validate Stage 3 U-Net against CARDE baseline).

Loads a trained U-Net checkpoint, runs deterministic inference on the test set,
computes comprehensive evaluation metrics (median Dice, global aggregate Dice,
mean Dice, IQR, precision, recall, pixel accuracy, ECE), saves results to JSON,
and generates a per-tile Dice distribution histogram.

Usage
-----
    python scripts/evaluate_t22.py \
        --checkpoint experiments/checkpoints/unet/best_model.pt \
        --data-root  data \
        --output-dir experiments/stage3_baseline
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stage3_unet.model import UNet
from src.utils.data_loader import get_tile_loaders
from src.utils.metrics import MetricTracker, expected_calibration_error

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def evaluate_checkpoint(
    checkpoint_path: str,
    data_root: str = "data",
    output_dir: str = "experiments/stage3_baseline",
    batch_size: int = 32,
    device_str: str = "auto",
) -> Dict:
    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    log.info("Loading checkpoint from %s ...", ckpt_p)
    ckpt = torch.load(str(ckpt_p), map_location=device, weights_only=False)

    cfg = ckpt.get("config", {})
    in_channels = cfg.get("in_channels", 2)
    seed = cfg.get("seed", 42)
    features = cfg.get("features", [64, 128, 256, 512])
    bottleneck_dropout = cfg.get("bottleneck_dropout", 0.0)

    log.info("Model configuration: in_channels=%d, features=%s, seed=%d", in_channels, features, seed)

    model = UNet(
        in_channels=in_channels,
        out_channels=1,
        features=features,
        bottleneck_dropout=bottleneck_dropout,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    log.info("Building test DataLoader (in_channels=%d, z_score=%s) ...", in_channels, (in_channels == 2))
    _, _, test_loader = get_tile_loaders(
        data_root=data_root,
        batch_size=batch_size,
        seed=seed,
        in_channels=in_channels,
        z_score=(in_channels == 2),
    )

    log.info("Evaluating on %d test tiles ...", len(test_loader.dataset))

    tracker = MetricTracker()
    all_tile_dices: List[float] = []
    gt_pos_tile_dices: List[float] = []
    empty_tile_dices: List[float] = []
    all_probs: List[np.ndarray] = []
    all_gts: List[np.ndarray] = []

    tp_total = 0.0
    fp_total = 0.0
    fn_total = 0.0
    tn_total = 0.0

    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            probs = torch.sigmoid(model(images))
            probs_np = probs.cpu().numpy()
            masks_np = masks.cpu().numpy()

            tracker.update(probs_np, masks_np, threshold=0.5)

            preds_bin = (probs >= 0.5).float()
            for b in range(images.shape[0]):
                p_flat = preds_bin[b, 0].cpu().numpy().ravel()
                g_flat = masks[b, 0].cpu().numpy().ravel()

                inter = float((p_flat * g_flat).sum())
                p_sum = float(p_flat.sum())
                g_sum = float(g_flat.sum())

                tp_total += inter
                fp_total += float((p_flat * (1.0 - g_flat)).sum())
                fn_total += float(((1.0 - p_flat) * g_flat).sum())
                tn_total += float(((1.0 - p_flat) * (1.0 - g_flat)).sum())

                tile_d = (2.0 * inter + 1e-6) / (p_sum + g_sum + 1e-6)
                all_tile_dices.append(tile_d)

                if g_sum > 0:
                    gt_pos_tile_dices.append(tile_d)
                else:
                    empty_tile_dices.append(tile_d)

                all_probs.append(probs_np[b, 0])
                all_gts.append(masks_np[b, 0])

    tracker_results = tracker.compute()

    # Statistical distribution of per-tile Dice
    all_d = np.array(all_tile_dices)
    gt_pos_d = np.array(gt_pos_tile_dices)
    q1, median_d, q3 = np.percentile(all_d, [25, 50, 75])
    iqr = q3 - q1

    global_agg_dice = float((2.0 * tp_total) / (2.0 * tp_total + fp_total + fn_total + 1e-6))
    pixel_acc = float((tp_total + tn_total) / (tp_total + tn_total + fp_total + fn_total + 1e-6))
    precision = float((tp_total) / (tp_total + fp_total + 1e-6))
    recall = float((tp_total) / (tp_total + fn_total + 1e-6))

    # Standard ECE across full test volume
    all_probs_flat = np.concatenate([p.ravel() for p in all_probs])
    all_gts_flat = np.concatenate([g.ravel() for g in all_gts])
    ece_val = expected_calibration_error(all_probs_flat, all_gts_flat)

    results = {
        "checkpoint": str(ckpt_p),
        "in_channels": in_channels,
        "n_test_tiles": len(all_d),
        "n_gt_positive_tiles": len(gt_pos_d),
        "n_empty_tiles": len(empty_tile_dices),
        "metrics": {
            "median_test_dice": float(median_d),
            "dice_q1": float(q1),
            "dice_q3": float(q3),
            "dice_iqr": float(iqr),
            "dice_min": float(all_d.min()),
            "dice_max": float(all_d.max()),
            "global_aggregate_dice": float(global_agg_dice),
            "mean_test_dice_all": float(all_d.mean()),
            "mean_test_dice_gt_pos": float(gt_pos_d.mean()) if len(gt_pos_d) else 0.0,
            "precision": float(precision),
            "recall": float(recall),
            "pixel_accuracy": float(pixel_acc),
            "ece": float(ece_val),
        },
        "comparison_with_carde": {
            "carde_reference_median_dice": 0.980,
            "carde_reference_iqr": "0.964 - 0.991",
            "measured_median_dice": float(median_d),
            "delta_to_reference": float(median_d - 0.980),
        }
    }

    # Save results JSON
    json_path = out_p / "t22_evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Saved evaluation JSON to %s", json_path)

    # Plot & Save Histogram
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hist(all_d, bins=30, range=(0.0, 1.0), color="#1f77b4", edgecolor="black", alpha=0.7, label=f"Test Tiles (n={len(all_d)})")
    ax.axvline(median_d, color="red", linestyle="--", linewidth=2, label=f"Median Dice = {median_d:.4f}")
    ax.axvline(0.980, color="green", linestyle=":", linewidth=2, label="CARDE Target = 0.9800")
    ax.set_title(f"Task T2.2 — Test Tile Dice Distribution (in_channels={in_channels})", fontsize=13, pad=12)
    ax.set_xlabel("Dice-Sørensen Coefficient", fontsize=11)
    ax.set_ylabel("Number of Tiles", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", frameon=True)

    fig_path = out_p / "t22_tile_dice_histogram.png"
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()
    log.info("Saved histogram figure to %s", fig_path)

    # Print summary table
    log.info("\n" + "=" * 60)
    log.info("TASK T2.2 EVALUATION SUMMARY")
    log.info("=" * 60)
    log.info("  Median Test Dice      : %.4f  (CARDE: 0.980)", median_d)
    log.info("  IQR (Q1 - Q3)         : %.4f - %.4f", q1, q3)
    log.info("  Global Aggregate Dice : %.4f", global_agg_dice)
    log.info("  Mean Dice (GT > 0)    : %.4f", gt_pos_d.mean() if len(gt_pos_d) else 0.0)
    log.info("  Mean Dice (All tiles) : %.4f", all_d.mean())
    log.info("  Recall (Sensitivity)  : %.4f", recall)
    log.info("  Precision             : %.4f", precision)
    log.info("  Pixel Accuracy        : %.4f", pixel_acc)
    log.info("  ECE                   : %.4f", ece_val)
    log.info("=" * 60)

    return results


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate trained U-Net checkpoint on test set (Task T2.2)."
    )
    p.add_argument(
        "--checkpoint",
        default="experiments/checkpoints/unet/best_model.pt",
        help="Path to best_model.pt checkpoint file.",
    )
    p.add_argument(
        "--data-root",
        default="data",
        help="Path to dataset root folder.",
    )
    p.add_argument(
        "--output-dir",
        default="experiments/stage3_baseline",
        help="Directory to save evaluation report and histogram.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size.",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="'auto', 'cpu', or 'cuda'",
    )
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device_str=args.device,
    )
