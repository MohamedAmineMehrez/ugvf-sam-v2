"""
scripts/trace_stage_metrics.py
==============================
Baseline diagnostic for T3.2 bilevel optimization.

Runs the frozen, already-trained cascade (checkpoints from T0–T2.4) on the 3
holdout images and reports per-stage Dice:
  1. YOLO proposal → SAM2+evidential mask
  2. Routing blend
  3. U-Net refinement
  4. Level-set output

This gives the pre-T3.2 baseline so we can measure what the bilevel loop improves.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_yolo.inference import YOLODetector
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage3_unet.model import UNet, load_carde_weights
from src.routing import SoftRouter, prompt_mask, apply_prompt_gate
from src.stage4_levelset.evolution import LevelSetEvolver, EvolverConfig
from src.utils.data_loader import get_holdout_loader, CarbideHoldOutDataset
from src.utils.data_loader import inference_2ch_from_merged
from src.utils.metrics import dice_score, iou_score, compute_all_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("trace_stage_metrics")


def _dbg_stats(tag, t):
    """Temporary Step-1 probe: input/output distribution at the U-Net."""
    t = t.detach().cpu().float()
    log.info(f"  [DBG] {tag}: shape={tuple(t.shape)} dtype={t.dtype} "
             f"min={t.min():.4f} max={t.max():.4f} mean={t.mean():.6f} "
             f"frac0={(t == 0).float().mean():.4f}")


def run_baseline_diagnostics(
    device: str = "cpu",
    sam2_mock: bool = False,
    use_yolo: bool = True,
    limit: int = 3,
    head_ckpt: str = "experiments/checkpoints/evidential_stage2_v2/best_head.pt",
    u_temperature: float = 1.0,
    top_k: int = 0,
    beta: float = 1.0,
    lambda1: float = 0.01,
    lambda2: float = 0.001,
    lambda3: float = 0.1,
) -> Dict:
    """
    Run the full frozen cascade on 3 holdout images and compute per-stage Dice.
    
    Returns a dict with per-image and aggregate metrics.
    """
    log.info("=" * 70)
    log.info("UGVF-SEM Baseline Diagnostics (Pre-T3.2 Bilevel)")
    log.info("=" * 70)
    
    device_t = torch.device(device)
    results = {
        "device": device,
        "sam2_mock": sam2_mock,
        "use_yolo": use_yolo,
        "per_image": [],
        "aggregate": {},
    }
    
    # ── Load Holdout Dataset ──────────────────────────────────────────────────
    holdout_ds = CarbideHoldOutDataset(data_root="data")
    log.info(f"Holdout dataset: {len(holdout_ds)} images")
    
    # ── Stage 1: YOLO ─────────────────────────────────────────────────────────
    yolo = None
    if use_yolo:
        try:
            yolo = YOLODetector(
                weights="experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt",
                conf_thresh=0.25,
                device=device,
            )
            log.info("YOLO detector loaded ✓")
        except Exception as e:
            log.warning(f"YOLO not available: {e} — using grid prompts")
            yolo = None
    
    # ── Stage 2: SAM2 + Evidential Head ──────────────────────────────────────
    sam2 = SAM2Wrapper(
        checkpoint="models/sam2/sam2.1_hiera_large.pt",
        config_file="models/sam2/sam2.1_hiera_large.yaml",
        device=device,
        mock_mode=sam2_mock,
        u_temperature=u_temperature,
    )
    
    # Load trained evidential head if available
    head_ckpt_p = Path(head_ckpt)
    if head_ckpt_p.exists():
        sam2.load_head(str(head_ckpt_p))
        log.info(f"Loaded trained EvidentialHead from {head_ckpt_p} ✓")
    else:
        log.warning(f"No trained EvidentialHead found at {head_ckpt_p} — using initialized head")
    
    sam2.eval()
    
    # ── Stage 3: U-Net ────────────────────────────────────────────────────────
    unet = UNet(in_channels=2, out_channels=1).to(device_t)
    unet_ckpt = Path("experiments/checkpoints/unet/best_model.pt")
    if unet_ckpt.exists():
        unet = load_carde_weights(unet, str(unet_ckpt), device=device)
        log.info(f"Loaded trained U-Net from {unet_ckpt} ✓")
    else:
        log.warning(f"No trained U-Net found at {unet_ckpt} — using initialized U-Net")
    unet.eval()
    
    # ── Routing ────────────────────────────────────────────────────────────────
    router = SoftRouter(beta_init=beta).to(device_t)
    router.eval()
    
    # ── Stage 4: Level-Set ────────────────────────────────────────────────────
    ls_config = EvolverConfig.from_yaml("config/level_set_params.yaml")
    ls_config.T_max = 10  # Reduced for speed in baseline
    evolver = LevelSetEvolver(config=ls_config, device=device_t)
    evolver.update_config(lambda1=lambda1, lambda2=lambda2, lambda3=lambda3)
    
    all_dice = {
        "sam2": [],
        "unet": [],
        "blended": [],
        "levelset": [],
    }
    
    # ── Process Each Holdout Image (first 3 only for speed) ────────────────────
    n_images = min(limit, len(holdout_ds))  # Only first N as per roadmap
    with torch.no_grad():
        for idx in range(n_images):
            image, gt_mask, meta = holdout_ds[idx]
            stem = meta["stem"]
            log.info(f"\n{'─' * 70}")
            log.info(f"Processing holdout image {idx+1}/{n_images}: {stem}")
            
            image = image.unsqueeze(0).to(device_t)      # [1, 1, H, W]
            gt = gt_mask.unsqueeze(0).to(device_t)       # [1, 1, H, W]
            
            # 2-channel U-Net input: canonical z-score+stack, mirroring the
            # _load_tif(in_channels=2) training preprocessing exactly.
            image_2ch = (inference_2ch_from_merged(image) if image.shape[1] == 1
                         else image)
            
            # ── Stage 1: YOLO (training-scale tiled on full images) ────────────
            yolo_box = None
            yolo_det = None
            if yolo is not None:
                try:
                    det = yolo.detect_auto(image.squeeze(0))
                    yolo_box = det.best_box
                    yolo_det = det if det.has_detections else None
                    log.info(f"  YOLO box: {yolo_box.tolist() if yolo_box is not None else 'None'}")
                    if yolo_box is not None:
                        log.info(f"  Detections: n={det.n_detected}")
                except Exception as e:
                    log.warning(f"  YOLO detection failed: {e}")
            
            # ── Stage 2: SAM2 multi-prompt union ───────────────────────────────
            sam2_img = image if image.shape[1] == 1 else image.mean(dim=1, keepdim=True)
            sam2_boxes = None
            if yolo_det is not None:
                _order = yolo_det.scores.argsort(descending=True)
                sam2_boxes = yolo_det.boxes[_order]
            _top_k = top_k if top_k > 0 else None
            sam2_result = sam2.predict_multi_box(sam2_img, sam2_boxes,
                                                 top_k=_top_k)
            
            sam2_probs = sam2_result.probs        # [1, 1, H, W]
            u_composite = sam2_result.u_composite # [1, 1, H, W]
            
            sam2_dice = dice_score(sam2_probs.cpu().numpy(), gt.cpu().numpy())
            log.info(f"  Stage 2 (SAM2): Dice = {sam2_dice:.4f}")
            _dbg_stats("u_composite", u_composite)
            _dbg_stats("dirichlet_S", sam2_result.alpha.sum(dim=1, keepdim=True))
            
            # ── Stage 3: U-Net ─────────────────────────────────────────────────
            unet_logits = unet(image_2ch.to(device_t))
            unet_probs = torch.sigmoid(unet_logits)
            
            unet_dice = dice_score(unet_probs.cpu().numpy(), gt.cpu().numpy())
            log.info(f"  Stage 3 (U-Net): Dice = {unet_dice:.4f}")
            _dbg_stats("unet_in ch0", image_2ch[:, 0:1])
            _dbg_stats("unet_in ch1", image_2ch[:, 1:2])
            _dbg_stats("unet_logits", unet_logits)
            _dbg_stats("unet_probs", unet_probs)
            _dbg_stats("gt_mask", gt)
            
            # ── Routing Blend (prompt-level gate: no box -> U-Net direct) ──────
            routing_result = router(sam2_probs, unet_probs, u_composite)
            _pm = prompt_mask(yolo_box, 1, sam2_probs.device)
            if float(_pm.item()) < 0.5:
                log.info("  Prompt gate: box=None -> U-Net direct (blend bypassed)")
            blended, _gw = apply_prompt_gate(
                routing_result.blended, unet_probs,
                routing_result.weights, _pm)
            _beta = routing_result.beta
            _fallback = float((_gw > 0.5).float().mean().item())
            
            blended_dice = dice_score(blended.cpu().numpy(), gt.cpu().numpy())
            log.info(f"  Routing Blend: Dice = {blended_dice:.4f}")
            log.info(f"    β = {_beta:.4f}, fallback = {_fallback:.1%}")
            
            # ── Stage 4: Level-Set ─────────────────────────────────────────────
            ls_output = evolver.evolve(
                prob_map=blended,
                image=sam2_img,
                uncertainty=u_composite,
                verbose=False,
            )
            ls_mask = ls_output.mask
            
            ls_dice = dice_score(ls_mask.cpu().numpy(), gt.cpu().numpy())
            log.info(f"  Stage 4 (Level-Set): Dice = {ls_dice:.4f}")
            log.info(f"    iterations = {ls_output.n_iterations}, converged = {ls_output.converged}")
            
            # ── Full metrics for this image ────────────────────────────────────
            img_metrics = compute_all_metrics(
                pred=ls_mask.cpu().numpy(),
                gt=gt.cpu().numpy(),
                uncertainties=u_composite.cpu().numpy(),
            )
            
            img_record = {
                "image": stem,
                "stage_sam2_dice": round(sam2_dice, 4),
                "stage_unet_dice": round(unet_dice, 4),
                "stage_blended_dice": round(blended_dice, 4),
                "stage_levelset_dice": round(ls_dice, 4),
                "stage_sam2_iou": round(iou_score(sam2_probs.cpu().numpy(), gt.cpu().numpy()), 4),
                "stage_unet_iou": round(iou_score(unet_probs.cpu().numpy(), gt.cpu().numpy()), 4),
                "stage_blended_iou": round(iou_score(blended.cpu().numpy(), gt.cpu().numpy()), 4),
                "stage_levelset_iou": round(iou_score(ls_mask.cpu().numpy(), gt.cpu().numpy()), 4),
                "routing_beta": round(_beta, 4),
                "routing_fallback_rate": round(_fallback, 4),
                "levelset_iterations": ls_output.n_iterations,
                "levelset_converged": ls_output.converged,
                "full_metrics": {k: round(v, 4) if np.isfinite(v) else str(v) for k, v in img_metrics.items()},
            }
            results["per_image"].append(img_record)
            
            for k in all_dice:
                all_dice[k].append(img_record[f"stage_{k}_dice"])
    
    # ── Aggregate Statistics ───────────────────────────────────────────────────
    for k, vals in all_dice.items():
        if vals:
            results["aggregate"][f"{k}_mean_dice"] = round(float(np.mean(vals)), 4)
            results["aggregate"][f"{k}_std_dice"] = round(float(np.std(vals)), 4)
            results["aggregate"][f"{k}_min_dice"] = round(float(np.min(vals)), 4)
            results["aggregate"][f"{k}_max_dice"] = round(float(np.max(vals)), 4)
    
    results["aggregate"]["n_images"] = len(holdout_ds)
    
    # ── Save Results ───────────────────────────────────────────────────────────
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "T3.2_baseline_diagnostics.json"
    
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    
    log.info(f"\n{'=' * 70}")
    log.info("BASELINE SUMMARY")
    log.info(f"{'=' * 70}")
    for k in ["sam2", "unet", "blended", "levelset"]:
        mean_k = results["aggregate"].get(f"{k}_mean_dice", "N/A")
        log.info(f"  {k:12s} mean Dice: {mean_k}")
    
    log.info(f"\nResults saved to: {out_file}")
    
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run baseline diagnostics for T3.2")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--sam2-mock", action="store_true", help="Use mock SAM2")
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLO")
    parser.add_argument("--limit", type=int, default=3, help="Max holdout images (debug)")
    parser.add_argument("--head-ckpt", default="experiments/checkpoints/evidential_stage2_v2/best_head.pt")
    parser.add_argument("--u-temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0,
                        help="SAM2 multi-prompt boxes per image (0 = all)")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lambda1", type=float, default=0.01)
    parser.add_argument("--lambda2", type=float, default=0.001)
    parser.add_argument("--lambda3", type=float, default=0.1)
    args = parser.parse_args()
    
    run_baseline_diagnostics(
        device=args.device,
        sam2_mock=args.sam2_mock,
        use_yolo=not args.no_yolo,
        limit=args.limit,
        head_ckpt=args.head_ckpt,
        u_temperature=args.u_temperature,
        top_k=args.top_k,
        beta=args.beta,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        lambda3=args.lambda3,
    )


if __name__ == "__main__":
    main()