"""
scripts/validate_routing_real.py
================================
Validation script for Task T2.3 (Soft Routing on Real Stage 2 & Stage 3 Cached Outputs).

Validates the soft uncertainty-guided routing mechanism on REAL SEM test tiles from the
Rodare dataset (#4124) test split using cached Stage 2 evidential outputs:
  1. Pre-computes and caches Stage 2 evidential outputs (SAM2 + Evidential Head) and
     Stage 3 predictions (CARDE-matching U-Net) for 3 real test tiles.
  2. Runs SoftRouting (beta=1.0) and SoftRouter from src/routing.py on real uncertainty maps.
  3. Records comprehensive spatial and distribution statistics for w(x):
     - mean, min, max, std
     - fraction of pixels routed to U-Net (w > 0.5)
     - boundary vs interior vs matrix spatial breakdown
  4. Generates publication-grade visual validation figure:
     experiments/figures/routing_real_validation.png (300 DPI)
  5. Saves quantitative summary metrics to experiments/routing_real_validation_metrics.json.

Usage:
  python scripts/validate_routing_real.py
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.routing import SoftRouting, SoftRouter, RoutingResult
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage3_unet.model import UNet
from src.utils.data_loader import CarbideTileDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("validate_routing_real")


def compute_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute binary Dice similarity coefficient."""
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    intersection = (p * t).sum().item()
    cardinality = p.sum().item() + t.sum().item()
    if cardinality == 0.0:
        return 1.0
    return (2.0 * intersection + eps) / (cardinality + eps)


def cache_stage2_stage3_outputs(
    test_indices: List[int],
    cache_dir: Path,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> List[Path]:
    """
    Run Stage 2 (SAM2 + Evidential Head) and Stage 3 (CARDE U-Net) on real test tiles
    and cache the outputs to disk as .pt files.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = []

    # Datasets: 1-channel for SAM2, 2-channel for U-Net
    ds_1ch = CarbideTileDataset("data", split="test", augment=False, seed=42, in_channels=1)
    ds_2ch = CarbideTileDataset("data", split="test", augment=False, seed=42, in_channels=2, z_score=False)

    # Check which tiles need computing
    indices_to_compute = []
    for idx in test_indices:
        _, _, meta = ds_1ch[idx]
        stem = Path(meta["image_path"]).stem
        cache_file = cache_dir / f"{stem}_stage2_stage3.pt"
        if not cache_file.exists():
            indices_to_compute.append(idx)
        cached_paths.append(cache_file)

    if not indices_to_compute:
        log.info(f"All {len(test_indices)} tiles are already cached in {cache_dir}.")
        return cached_paths

    log.info(f"Computing Stage 2 & Stage 3 outputs for {len(indices_to_compute)} tiles on {device}...")

    # Load SAM2 + Evidential Head (T2.1 setup)
    sam2_wrapper = SAM2Wrapper(
        checkpoint="models/sam2/sam2.1_hiera_large.pt",
        config_file="models/sam2/sam2.1_hiera_large.yaml",
        device=device,
        mock_mode=False,
    )
    head_ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / "evidential_stage2" / "best_head.pt"
    if head_ckpt.exists():
        sam2_wrapper.load_head(str(head_ckpt))
        log.info("Loaded trained Evidential Head from: %s", head_ckpt)
    else:
        log.warning("Trained Evidential Head not found at %s! Using initialized head.", head_ckpt)
    sam2_wrapper.eval()

    # Load U-Net (T2.2 setup)
    unet = UNet(in_channels=2, out_channels=1).to(device)
    unet_ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / "unet" / "best_model.pt"
    if unet_ckpt.exists():
        ckpt_data = torch.load(str(unet_ckpt), map_location=device, weights_only=False)
        sd = ckpt_data.get("state_dict", ckpt_data.get("model_state_dict", ckpt_data))
        unet.load_state_dict(sd)
        log.info("Loaded trained CARDE U-Net from: %s", unet_ckpt)
    else:
        log.warning("U-Net checkpoint not found at %s! Using initialized U-Net.", unet_ckpt)
    unet.eval()

    for idx in indices_to_compute:
        img1, mask, meta = ds_1ch[idx]
        img2, _, _ = ds_2ch[idx]
        stem = Path(meta["image_path"]).stem
        cache_file = cache_dir / f"{stem}_stage2_stage3.pt"

        img1_t = img1.unsqueeze(0).to(device)  # [1, 1, 128, 128]
        img2_t = img2.unsqueeze(0).to(device)  # [1, 2, 128, 128]

        with torch.no_grad():
            # Stage 2 SAM2 Evidential Prediction
            res_sam2 = sam2_wrapper.predict(img1_t)
            
            # Stage 3 U-Net Prediction
            logits_unet = unet(img2_t)
            probs_unet = torch.sigmoid(logits_unet)

        payload = {
            "stem": stem,
            "idx": idx,
            "image": img1.cpu(),
            "image_2ch": img2.cpu(),
            "gt_mask": mask.cpu(),
            "sam2_probs": res_sam2.probs.squeeze(0).cpu(),
            "sam2_score": res_sam2.score,
            "u_composite": res_sam2.u_composite.squeeze(0).cpu(),
            "alpha": res_sam2.alpha.squeeze(0).cpu(),
            "u_aleatoric": res_sam2.uncertainty.u_aleatoric.squeeze(0).cpu(),
            "u_epistemic": res_sam2.uncertainty.u_epistemic.squeeze(0).cpu(),
            "u_task": res_sam2.uncertainty.u_task.squeeze(0).cpu(),
            "unet_probs": probs_unet.squeeze(0).cpu(),
        }
        torch.save(payload, cache_file)
        log.info("Cached real tile outputs to: %s", cache_file)

    return cached_paths


def run_real_routing_validation(cached_paths: List[Path]) -> Dict:
    """Run SoftRouting on cached Stage 2 outputs and compute quantitative metrics."""
    router = SoftRouter(beta_init=1.0)
    soft_routing = SoftRouting(beta_init=1.0)

    tile_records = []
    spatial_data_for_plot = []

    log.info("=" * 65)
    log.info("Running Soft Routing on Cached Real SEM Tiles (beta=1.0)")
    log.info("=" * 65)

    for cache_path in cached_paths:
        data = torch.load(str(cache_path), weights_only=False)
        stem = data["stem"]

        image = data["image"]                 # [1, 128, 128]
        gt_mask = data["gt_mask"]             # [1, 128, 128]
        sam2_probs = data["sam2_probs"]       # [1, 128, 128]
        u_comp = data["u_composite"]         # [1, 128, 128]
        unet_probs = data["unet_probs"]       # [1, 128, 128]

        # Add batch dim [1, 1, 128, 128]
        u_b = u_comp.unsqueeze(0)
        sam2_b = sam2_probs.unsqueeze(0)
        unet_b = unet_probs.unsqueeze(0)

        # Run SoftRouting
        w, mu_U, sigma_U = soft_routing(u_b)
        
        # Run SoftRouter for blended prediction
        result: RoutingResult = router(
            sam2_probs=sam2_b,
            unet_probs=unet_b,
            uncertainty=u_b,
        )

        w_np = w.detach().squeeze().numpy()
        u_np = u_comp.detach().squeeze().numpy()
        img_np = image.squeeze().numpy()
        gt_np = gt_mask.squeeze().numpy() > 0.5
        sam2_np = sam2_probs.detach().squeeze().numpy()
        unet_np = unet_probs.detach().squeeze().numpy()
        blended_np = result.blended.detach().squeeze().numpy()

        # Compute regions: boundary, interior, matrix
        boundary_mask = ndi.binary_dilation(gt_np) ^ ndi.binary_erosion(gt_np)
        interior_mask = ndi.binary_erosion(gt_np, iterations=2)
        matrix_mask = ~(ndi.binary_dilation(gt_np, iterations=2))

        # Pixel counts
        total_pixels = w_np.size
        frac_unet = float((w_np > 0.5).mean())
        frac_sam2 = float((w_np <= 0.5).mean())

        # Boundary vs Matrix stats
        w_boundary_mean = float(w_np[boundary_mask].mean()) if boundary_mask.sum() > 0 else float("nan")
        w_interior_mean = float(w_np[interior_mask].mean()) if interior_mask.sum() > 0 else float("nan")
        w_matrix_mean = float(w_np[matrix_mask].mean()) if matrix_mask.sum() > 0 else float("nan")

        # Dice scores
        dice_sam2 = compute_dice(sam2_probs, gt_mask)
        dice_unet = compute_dice(unet_probs, gt_mask)
        dice_blend = compute_dice(result.blended.squeeze(0), gt_mask)

        rec = {
            "tile": stem,
            "carbide_area_pct": round(float(gt_np.mean()) * 100, 2),
            "mean_u": round(float(u_np.mean()), 4),
            "std_u": round(float(u_np.std()), 4),
            "min_u": round(float(u_np.min()), 4),
            "max_u": round(float(u_np.max()), 4),
            "mu_U_norm": round(float(mu_U.item()), 4),
            "sigma_U_norm": round(float(sigma_U.item()), 4),
            "mean_w": round(float(w_np.mean()), 4),
            "min_w": round(float(w_np.min()), 4),
            "max_w": round(float(w_np.max()), 4),
            "pct_w_gt_05": round(frac_unet * 100, 2),
            "w_boundary_mean": round(w_boundary_mean, 4),
            "w_interior_mean": round(w_interior_mean, 4),
            "w_matrix_mean": round(w_matrix_mean, 4),
            "dice_sam2": round(dice_sam2, 4),
            "dice_unet": round(dice_unet, 4),
            "dice_blended": round(dice_blend, 4),
        }
        tile_records.append(rec)

        spatial_data_for_plot.append({
            "stem": stem,
            "image": img_np,
            "gt": gt_np,
            "uncertainty": u_np,
            "weights": w_np,
            "sam2": sam2_np,
            "unet": unet_np,
            "blended": blended_np,
            "metrics": rec,
        })

        log.info(
            f"Tile {stem:12s} | Mean U={rec['mean_u']:.4f} | Mean w={rec['mean_w']:.4f} | "
            f"w>0.5: {rec['pct_w_gt_05']:5.1f}% | Boundary w={rec['w_boundary_mean']:.4f} vs Matrix w={rec['w_matrix_mean']:.4f}"
        )

    # Summary across all tiles
    summary = {
        "n_tiles": len(tile_records),
        "mean_u_overall": round(float(np.mean([r["mean_u"] for r in tile_records])), 4),
        "mean_w_overall": round(float(np.mean([r["mean_w"] for r in tile_records])), 4),
        "mean_pct_w_gt_05": round(float(np.mean([r["pct_w_gt_05"] for r in tile_records])), 2),
        "mean_w_boundary": round(float(np.mean([r["w_boundary_mean"] for r in tile_records])), 4),
        "mean_w_matrix": round(float(np.mean([r["w_matrix_mean"] for r in tile_records])), 4),
        "mean_dice_sam2": round(float(np.mean([r["dice_sam2"] for r in tile_records])), 4),
        "mean_dice_unet": round(float(np.mean([r["dice_unet"] for r in tile_records])), 4),
        "mean_dice_blended": round(float(np.mean([r["dice_blended"] for r in tile_records])), 4),
        "tiles": tile_records,
    }

    # Save summary json
    metrics_path = PROJECT_ROOT / "experiments" / "routing_real_validation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Saved validation metrics to: %s", metrics_path)

    # Generate Figure
    fig_path = PROJECT_ROOT / "experiments" / "figures" / "routing_real_validation.png"
    generate_routing_real_figure(spatial_data_for_plot, fig_path)

    return summary


def generate_routing_real_figure(samples: List[Dict], save_path: Path):
    """
    Generate publication-grade 4-column qualitative validation figure.
    Matching the aesthetic and layout of levelset_spatial_validation.png.

    Columns:
      (a) Raw SEM image with Ground Truth contour (dotted cyan)
      (b) Composite uncertainty map U(x) (inferno colormap, [0, 1])
      (c) Routing weight map w(x) (magma colormap, [0, 1])
      (d) w(x) overlaid as contour on the SEM image:
          - w=0.5 contour (solid lime/yellow)
          - w=0.7 contour (solid orange)
          - GT contour (dotted cyan)
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(samples)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.8 * n_rows), dpi=300)

    col_titles = [
        "(a) Raw SEM Image $I$",
        "(b) Composite Uncertainty $U(x)$",
        "(c) Routing Weight $w(x)$",
        "(d) Spatial Routing Demarcation",
    ]

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=13, fontweight="bold", pad=10)

    for row_idx, s in enumerate(samples):
        img = s["image"]
        u = s["uncertainty"]
        w = s["weights"]
        gt = s["gt"]
        m = s["metrics"]

        # -------------------------------------------------------------
        # (a) Raw SEM Image
        # -------------------------------------------------------------
        axes[row_idx, 0].imshow(img, cmap="gray", interpolation="nearest")
        # Overlay ground truth contour
        if gt.sum() > 0:
            axes[row_idx, 0].contour(gt, levels=[0.5], colors=["cyan"], linestyles=["dotted"], linewidths=[1.5])
        axes[row_idx, 0].set_ylabel(
            f"{s['stem']}\n(Carbides: {m['carbide_area_pct']}%)",
            fontsize=11, fontweight="bold", labelpad=8
        )
        axes[row_idx, 0].text(
            4, 16, "Cyan: GT",
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.65),
        )
        axes[row_idx, 0].axis("off")

        # -------------------------------------------------------------
        # (b) Composite Uncertainty Map U(x)
        # -------------------------------------------------------------
        im_u = axes[row_idx, 1].imshow(u, cmap="inferno", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[row_idx, 1].text(
            4, 16, f"Mean U: {m['mean_u']:.3f}",
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.65),
        )
        axes[row_idx, 1].axis("off")
        cbar_u = plt.colorbar(im_u, ax=axes[row_idx, 1], fraction=0.046, pad=0.03)
        cbar_u.ax.tick_params(labelsize=8)

        # -------------------------------------------------------------
        # (c) Routing Weight Map w(x)
        # -------------------------------------------------------------
        im_w = axes[row_idx, 2].imshow(w, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[row_idx, 2].text(
            4, 16, f"Mean w: {m['mean_w']:.3f} | >0.5: {m['pct_w_gt_05']:.1f}%",
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.65),
        )
        axes[row_idx, 2].axis("off")
        cbar_w = plt.colorbar(im_w, ax=axes[row_idx, 2], fraction=0.046, pad=0.03)
        cbar_w.ax.tick_params(labelsize=8)

        # -------------------------------------------------------------
        # (d) Spatial Routing Demarcation Overlaid on SEM Image
        # -------------------------------------------------------------
        axes[row_idx, 3].imshow(img, cmap="gray", interpolation="nearest")
        # Draw w=0.5 contour (yellow/lime: U-Net transition boundary)
        cs1 = axes[row_idx, 3].contour(w, levels=[0.5], colors=["lime"], linewidths=[1.8])
        # Draw w=0.7 contour (orange: high uncertainty / strong fallback)
        cs2 = axes[row_idx, 3].contour(w, levels=[0.7], colors=["darkorange"], linewidths=[1.8])
        # Draw GT contour (dotted cyan)
        if gt.sum() > 0:
            axes[row_idx, 3].contour(gt, levels=[0.5], colors=["cyan"], linestyles=["dotted"], linewidths=[1.3])

        axes[row_idx, 3].text(
            4, 16, f"Bnd w: {m['w_boundary_mean']:.3f} | Mtx w: {m['w_matrix_mean']:.3f}",
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.65),
        )
        axes[row_idx, 3].axis("off")

    # Add global figure legend for column (d)
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="cyan", lw=1.5, linestyle="dotted", label="Ground Truth Boundary"),
        Line2D([0], [0], color="lime", lw=1.8, label="Routing Threshold $w(x) = 0.5$ (Balanced)"),
        Line2D([0], [0], color="darkorange", lw=1.8, label="Strong Fallback $w(x) = 0.7$ (U-Net Dominates)"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=3,
        fontsize=10,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.01),
    )

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    log.info("Saved publication figure to: %s", save_path)


def main():
    test_indices = [6, 7, 13]  # image_01099, image_01396, image_00514
    cache_dir = PROJECT_ROOT / "experiments" / "cache" / "stage2_outputs"

    cached_paths = cache_stage2_stage3_outputs(test_indices, cache_dir)
    results = run_real_routing_validation(cached_paths)

    print("\n" + "=" * 65)
    print("TASK T2.3 REAL-DATA VALIDATION SUMMARY")
    print("=" * 65)
    print(f"Tiles Evaluated       : {results['n_tiles']}")
    print(f"Mean Uncertainty U    : {results['mean_u_overall']:.4f}")
    print(f"Mean Routing Weight w : {results['mean_w_overall']:.4f}")
    print(f"Boundary Mean w       : {results['mean_w_boundary']:.4f}")
    print(f"Matrix Mean w         : {results['mean_w_matrix']:.4f}")
    print(f"Pixels with w > 0.5   : {results['mean_pct_w_gt_05']:.1f}%")
    print("=" * 65)


if __name__ == "__main__":
    main()
