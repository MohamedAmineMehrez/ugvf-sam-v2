"""
evaluate.py
============
UGVF-SEM evaluation entry point.

Runs evaluation on the test set and hold-out set, computes all metrics,
runs the ablation study (A1–A7), and saves results to JSON + CSV.

Usage
-----
    # Evaluate a trained pipeline checkpoint
    python evaluate.py --checkpoint experiments/checkpoints/pipeline

    # Evaluate U-Net baseline only (CARDE reproduction)
    python evaluate.py --mode unet \
        --unet-checkpoint experiments/checkpoints/unet/best_model.pt

    # Run ablation study A1-A7
    python evaluate.py --mode ablation \
        --checkpoint experiments/checkpoints/pipeline

    # Quick test on 3 tiles (no checkpoint needed)
    python evaluate.py --mode smoke-test
"""

import argparse
import json
import logging
from pathlib import Path

import torch
import numpy as np

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation modes
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_pipeline(args):
    """Evaluate full UGVF-SEM pipeline on test set and hold-out."""
    from src.pipeline import load_pipeline

    log.info("── Full Pipeline Evaluation ──────────────────────────────")
    pipeline = load_pipeline(args.checkpoint, device=args.device)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # ── Tile test set ─────────────────────────────────────────────────────────
    log.info("Evaluating on tile test set …")
    test_metrics = pipeline.evaluate(split="test")
    all_results["test_tiles"] = test_metrics
    _print_metrics("Test tiles", test_metrics)

    # ── Hold-out (unseen steel type) ──────────────────────────────────────────
    log.info("Evaluating on hold-out set (unseen steel type) …")
    try:
        holdout_metrics = pipeline.evaluate(split="holdout")
        all_results["holdout"] = holdout_metrics
        _print_metrics("Hold-out (ANP-3)", holdout_metrics)
    except FileNotFoundError as e:
        log.warning("Hold-out evaluation skipped: %s", e)

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = results_dir / "evaluation_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info("\nResults saved to: %s", out_path)

    _save_results_table(all_results, results_dir / "results_table.csv")
    return all_results


def evaluate_unet(args):
    """Evaluate U-Net baseline (Ablation A1 — CARDE reproduction)."""
    import sys
    sys.path.insert(0, ".")
    from src.stage3_unet.model import UNet, load_carde_weights
    from src.utils.data_loader import get_tile_loaders, get_holdout_loader
    from src.utils.metrics     import MetricTracker

    device = _resolve_device(args.device)

    in_channels = getattr(args, "in_channels", 1)
    ckpt_path = Path(args.unet_checkpoint)
    if ckpt_path.exists():
        try:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                if "config" in ckpt and "in_channels" in ckpt["config"]:
                    in_channels = ckpt["config"]["in_channels"]
                elif "model_state_dict" in ckpt:
                    w = ckpt["model_state_dict"].get("initial_conv.block.0.weight", None)
                    if w is not None:
                        in_channels = w.shape[1]
                elif "initial_conv.block.0.weight" in ckpt:
                    in_channels = ckpt["initial_conv.block.0.weight"].shape[1]
        except Exception as e:
            log.warning("Could not auto-detect in_channels from checkpoint: %s", e)

    log.info("Evaluating UNet with in_channels=%d", in_channels)
    model = UNet(in_channels=in_channels).to(device)

    if ckpt_path.exists():
        model = load_carde_weights(model, str(ckpt_path), device=str(device))
        log.info("Loaded checkpoint: %s", ckpt_path)
    else:
        log.warning("No checkpoint found at %s — using random weights", ckpt_path)

    model.eval()
    _, _, test_loader = get_tile_loaders(
        data_root   = args.data_root,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        in_channels = in_channels,
        z_score     = (in_channels == 2),
    )

    tracker = MetricTracker()
    per_tile_dices = []
    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device)
            probs  = torch.sigmoid(model(images))
            tracker.update(probs.cpu().numpy(), masks.cpu().numpy(), compute_geometry=True)
            for i in range(images.shape[0]):
                p_i = probs[i, 0].cpu().numpy()
                m_i = masks[i, 0].cpu().numpy()
                inter = float(((p_i >= 0.5) * (m_i >= 0.5)).sum())
                denom = float((p_i >= 0.5).sum() + (m_i >= 0.5).sum())
                d_i = (2.0 * inter + 1e-6) / (denom + 1e-6)
                per_tile_dices.append(d_i)

    metrics = tracker.compute()
    metrics["median_dice"] = float(np.median(per_tile_dices))
    q25, q75 = np.percentile(per_tile_dices, [25, 75])
    metrics["dice_iqr_25"] = float(q25)
    metrics["dice_iqr_75"] = float(q75)

    _print_metrics("U-Net baseline (A1)", metrics)
    log.info("  Median Dice    : %.4f (IQR: %.4f - %.4f)", metrics["median_dice"], q25, q75)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "unet_baseline.json", "w") as f:
        json.dump({"unet_baseline": metrics}, f, indent=2)

    return metrics


def run_ablation_study(args):
    """
    Run ablation study configurations A1–A7.

    A1  U-Net only (CARDE baseline)
    A2  SAM2 zero-shot (no fine-tuning)
    A3  SAM2 fine-tuned (SegSEM-style, no routing)
    A4  YOLO + SAM2 (no uncertainty routing)
    A5  SAM2 + U-Net (no level-set)
    A6  SAM2 + Level-set (no U-Net)
    A7  UGVF-SEM full
    """
    from src.pipeline import load_pipeline, build_pipeline, PipelineConfig
    from src.stage3_unet.model import UNet, load_carde_weights
    from src.utils.data_loader import get_tile_loaders
    from src.utils.metrics     import MetricTracker
    import torch

    log.info("── Ablation Study A1–A7 ──────────────────────────────────")
    device      = _resolve_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ablation_results = {}

    _, _, test_loader = get_tile_loaders(
        data_root   = args.data_root,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
    )

    # ── A1: U-Net only ────────────────────────────────────────────────────────
    log.info("\n── A1: U-Net only (CARDE baseline) ──────────────────────")
    unet = UNet().to(device)
    unet_ckpt = Path(args.unet_checkpoint)
    if unet_ckpt.exists():
        unet = load_carde_weights(unet, str(unet_ckpt), device=str(device))
    unet.eval()
    tracker = MetricTracker()
    with torch.no_grad():
        for imgs, masks, _ in test_loader:
            probs = torch.sigmoid(unet(imgs.to(device)))
            tracker.update(probs.cpu().numpy(), masks.cpu().numpy())
    ablation_results["A1_unet_only"] = tracker.compute()
    _print_metrics("A1 U-Net only", ablation_results["A1_unet_only"])

    # ── A2–A7: Pipeline variants ──────────────────────────────────────────────
    if Path(args.checkpoint).exists():
        pipeline = load_pipeline(args.checkpoint, device=args.device)

        # A5: SAM2 + U-Net (no level-set)
        log.info("\n── A5: SAM2 + U-Net  (no level-set) ─────────────────────")
        tracker = MetricTracker()
        pipeline.sam2.evidential_head.eval()
        pipeline.unet.eval()
        pipeline.router.eval()
        with torch.no_grad():
            for imgs, masks, _ in test_loader:
                imgs = imgs.to(device)
                out  = pipeline.predict(imgs, run_levelset=False)
                tracker.update(out.mask.cpu().numpy(), masks.cpu().numpy())
        ablation_results["A5_no_levelset"] = tracker.compute()
        _print_metrics("A5 No level-set", ablation_results["A5_no_levelset"])

        # A7: Full UGVF-SEM
        log.info("\n── A7: UGVF-SEM full ─────────────────────────────────────")
        tracker = MetricTracker()
        with torch.no_grad():
            for imgs, masks, _ in test_loader:
                imgs = imgs.to(device)
                out  = pipeline.predict(imgs, run_levelset=True)
                tracker.update(out.mask.cpu().numpy(), masks.cpu().numpy())
        ablation_results["A7_full_ugvf"] = tracker.compute()
        _print_metrics("A7 Full UGVF-SEM", ablation_results["A7_full_ugvf"])
    else:
        log.warning("Pipeline checkpoint not found — skipping A5, A7")

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = results_dir / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(ablation_results, f, indent=2)
    log.info("\nAblation results saved to: %s", out_path)

    # Print summary table
    log.info("\n── Summary Table ─────────────────────────────────────────")
    log.info("  %-25s  %6s  %6s  %6s", "Config", "Dice", "IoU", "ECE")
    log.info("  " + "-" * 50)
    for name, m in ablation_results.items():
        dice = m.get("dice", float("nan"))
        iou  = m.get("iou",  float("nan"))
        ece  = m.get("ece",  float("nan"))
        log.info("  %-25s  %.4f  %.4f  %.4f", name, dice, iou, ece)

    _save_results_table(ablation_results, results_dir / "ablation_table.csv")
    return ablation_results


def smoke_test_eval(args):
    """Quick evaluation smoke test on random data — no checkpoint needed."""
    import sys
    sys.path.insert(0, ".")
    from src.pipeline import build_pipeline, PipelineConfig
    from src.utils.metrics import MetricTracker
    import torch

    log.info("── Smoke Test Evaluation (random data, no checkpoint) ────")
    cfg = PipelineConfig(
        data_root   = args.data_root,
        device      = args.device,
        sam2_mock   = True,
        use_yolo    = False,
        levelset_T_max = 5,
    )
    pipeline = build_pipeline(cfg)
    pipeline.unet.eval()
    pipeline.router.eval()

    tracker = MetricTracker()
    for _ in range(3):
        imgs  = torch.rand(2, 1, 128, 128)
        masks = (torch.rand(2, 1, 128, 128) > 0.95).float()
        with torch.no_grad():
            out = pipeline.predict(imgs, run_levelset=True)
        tracker.update(out.mask.cpu().numpy(), masks.cpu().numpy())

    metrics = tracker.compute()
    _print_metrics("Smoke test (random)", metrics)

    log.info("\nSmoke test passed ✓  (metrics are random — expected)")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _print_metrics(label: str, metrics: dict) -> None:
    log.info("\n  %s", label)
    keys = ["dice", "iou", "precision", "recall", "ece", "hausdorff"]
    for k in keys:
        v = metrics.get(k, float("nan"))
        if v == v:   # not nan
            log.info("    %-16s %.4f", k, v)


def _save_results_table(results: dict, csv_path: Path) -> None:
    """Save results dict as a CSV table."""
    import csv

    all_keys = ["dice", "iou", "precision", "recall", "ece", "hausdorff", "asd"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config"] + all_keys)
        for name, metrics in results.items():
            row = [name] + [round(metrics.get(k, float("nan")), 4)
                            for k in all_keys]
            writer.writerow(row)
    log.info("Results table saved: %s", csv_path)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate UGVF-SEM models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--mode", default="pipeline",
        choices=["pipeline", "unet", "ablation", "smoke-test"],
        help="Evaluation mode.",
    )
    p.add_argument("--checkpoint",
                   default="experiments/checkpoints/pipeline",
                   help="Pipeline checkpoint directory (for pipeline/ablation modes).")
    p.add_argument("--unet-checkpoint",
                   default="experiments/checkpoints/unet/best_model.pt",
                   help="U-Net checkpoint .pt file.")
    p.add_argument("--data-root",   default="data")
    p.add_argument("--results-dir", default="experiments/results")
    p.add_argument("--device",      default="auto")
    p.add_argument("--batch-size",  type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--in-channels", type=int, default=1, choices=[1, 2],
                   help="Number of input channels (1=merged, 2=SE2+InLens z-scored).")
    return p


def main():
    args = build_parser().parse_args()
    log.info("=" * 58)
    log.info("UGVF-SEM Evaluation — mode: %s", args.mode)
    log.info("=" * 58)

    if args.mode == "pipeline":
        evaluate_pipeline(args)
    elif args.mode == "unet":
        evaluate_unet(args)
    elif args.mode == "ablation":
        run_ablation_study(args)
    elif args.mode == "smoke-test":
        smoke_test_eval(args)

    log.info("\nEvaluation complete. ✓")


if __name__ == "__main__":
    main()
