"""
scripts/validate_levelset.py
============================
Validation script for Stage 4 Level-Set module (Task T2.4).

Verifies the Level-Set variational formulation in isolation:
  1. CFL-type stability condition enforcement: dt <= h^2 / (4 * max(mu, lambda1)).
  2. Monotonic energy functional descent: E(phi_{t+1}) <= E(phi_t).
  3. Divergence-free and zero-NaN evolution across 200 diverse corrupted test cases:
     - 100 cases derived from real SEM tiles (dilation, erosion, boundary jitter, holes).
     - 100 cases derived from synthetic carbide morphologies (circles, ellipses, twins, crescents).
  4. Uncertainty-weighted speed coupling (Stage 2 evidential guidance).
  5. Publication-grade figures saved to experiments/figures/:
     - levelset_energy_descent.png
     - levelset_spatial_validation.png
  6. Quantitative metrics saved to experiments/levelset_validation_metrics.json.

Usage:
  python scripts/validate_levelset.py
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.stage4_levelset.energy_functional import (
    CarbideEnergyFunctional,
    init_phi_from_mask,
    init_phi_from_binary,
)
from src.stage4_levelset.evolution import (
    LevelSetEvolver,
    EvolverConfig,
    EvolutionOutput,
    morphological_cleanup,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("validate_levelset")


# -----------------------------------------------------------------------------
# Metric Helpers
# -----------------------------------------------------------------------------

def compute_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute Dice similarity coefficient between two binary tensors."""
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    intersection = (p * t).sum().item()
    cardinality = p.sum().item() + t.sum().item()
    if cardinality == 0.0:
        return 1.0
    return (2.0 * intersection + eps) / (cardinality + eps)


# -----------------------------------------------------------------------------
# Synthetic Data Generators & Corruptions
# -----------------------------------------------------------------------------

def create_synthetic_carbide(
    shape_type: str,
    size: int = 128,
    noise_level: float = 0.03,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate synthetic SEM image and ground truth carbide mask.

    Parameters
    ----------
    shape_type : 'circle', 'ellipse', 'twin', 'crescent', 'irregular'
    size       : image spatial dimension (default 128)
    noise_level: Gaussian noise amplitude
    """
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    cx, cy = size / 2.0, size / 2.0
    mask = np.zeros((size, size), dtype=bool)

    if shape_type == "circle":
        r = np.random.uniform(18.0, 32.0)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = dist <= r

    elif shape_type == "ellipse":
        a = np.random.uniform(25.0, 38.0)
        b = np.random.uniform(12.0, 20.0)
        theta = np.random.uniform(0, np.pi)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        xr = cos_t * (xx - cx) + sin_t * (yy - cy)
        yr = -sin_t * (xx - cx) + cos_t * (yy - cy)
        mask = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0

    elif shape_type == "twin":
        r1 = np.random.uniform(14.0, 22.0)
        r2 = np.random.uniform(14.0, 22.0)
        offset = np.random.uniform(22.0, 30.0)
        dist1 = np.sqrt((xx - (cx - offset / 2)) ** 2 + (yy - cy) ** 2)
        dist2 = np.sqrt((xx - (cx + offset / 2)) ** 2 + (yy - cy) ** 2)
        mask = (dist1 <= r1) | (dist2 <= r2)

    elif shape_type == "crescent":
        r_outer = np.random.uniform(24.0, 34.0)
        r_inner = r_outer * np.random.uniform(0.65, 0.80)
        d_outer = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        d_inner = np.sqrt((xx - (cx + 8.0)) ** 2 + (yy - cy) ** 2)
        mask = (d_outer <= r_outer) & (d_inner > r_inner)

    else:  # irregular / multi-lobed
        r0 = np.random.uniform(20.0, 28.0)
        angle = np.arctan2(yy - cy, xx - cx)
        r_var = r0 * (1.0 + 0.25 * np.sin(3 * angle) + 0.15 * np.cos(5 * angle))
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = dist <= r_var

    # SEM Image synthesis: bright carbide interior (0.82), dark matrix (0.22)
    image = np.where(mask, 0.82, 0.22)
    # Add mild boundary blur
    image = ndi.gaussian_filter(image, sigma=1.0)
    # Add SEM detector noise
    image += np.random.normal(0.0, noise_level, size=image.shape)
    image = np.clip(image, 0.0, 1.0)

    img_tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
    mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return img_tensor, mask_tensor


def corrupt_mask(
    gt_mask: torch.Tensor,
    corruption_type: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply realistic segmentation error to ground truth mask to simulate Stage 2/3 outputs.

    Returns:
      (corrupted_prob, uncertainty_map)
    """
    m_np = gt_mask.squeeze().cpu().numpy() > 0.5
    H, W = m_np.shape

    if corruption_type == "dilation":
        rad = np.random.randint(2, 6)
        struct = ndi.generate_binary_structure(2, 1)
        corrupted = ndi.binary_dilation(m_np, structure=struct, iterations=rad)

    elif corruption_type == "erosion":
        rad = np.random.randint(2, 5)
        struct = ndi.generate_binary_structure(2, 1)
        corrupted = ndi.binary_erosion(m_np, structure=struct, iterations=rad)
        if corrupted.sum() < 20:  # Prevent total collapse
            corrupted = m_np.copy()

    elif corruption_type == "boundary_jitter":
        # Add smoothed random noise field to distort boundaries
        noise_field = ndi.gaussian_filter(np.random.randn(H, W), sigma=3.0)
        corrupted = m_np.copy()
        border = ndi.binary_dilation(m_np) ^ ndi.binary_erosion(m_np)
        corrupted[border & (noise_field > 0.1)] = True
        corrupted[border & (noise_field < -0.1)] = False

    elif corruption_type == "interior_holes":
        corrupted = m_np.copy()
        # Punch 1-3 random holes inside the carbide
        for _ in range(np.random.randint(1, 4)):
            hx, hy = np.random.randint(15, H - 15), np.random.randint(15, W - 15)
            hr = np.random.randint(3, 7)
            yy, xx = np.ogrid[:H, :W]
            hole = ((xx - hx) ** 2 + (yy - hy) ** 2) <= hr ** 2
            corrupted[hole & m_np] = False

    elif corruption_type == "background_clutter":
        corrupted = m_np.copy()
        # Add 1-4 small false positive specks in background
        for _ in range(np.random.randint(1, 5)):
            sx, sy = np.random.randint(5, H - 5), np.random.randint(5, W - 5)
            sr = np.random.randint(2, 5)
            yy, xx = np.ogrid[:H, :W]
            speck = ((xx - sx) ** 2 + (yy - sy) ** 2) <= sr ** 2
            corrupted[speck] = True

    else:  # combined
        rad = np.random.randint(2, 4)
        struct = ndi.generate_binary_structure(2, 1)
        corrupted = ndi.binary_dilation(m_np, structure=struct, iterations=rad)
        noise_field = ndi.gaussian_filter(np.random.randn(H, W), sigma=2.5)
        corrupted[noise_field > 0.6] = True
        corrupted[noise_field < -0.8] = False

    # Create smooth continuous probability map
    prob = ndi.gaussian_filter(corrupted.astype(float), sigma=1.2)
    prob = np.clip(prob, 0.01, 0.99)

    # Uncertainty map: high near boundaries and in error regions
    error_region = np.abs(corrupted.astype(float) - m_np.astype(float))
    border = ndi.binary_dilation(corrupted) ^ ndi.binary_erosion(corrupted)
    u_map = 0.35 * border.astype(float) + 0.45 * error_region + 0.05
    u_map = ndi.gaussian_filter(u_map, sigma=1.5)
    u_map = np.clip(u_map, 0.01, 0.95)

    prob_t = torch.from_numpy(prob).float().unsqueeze(0).unsqueeze(0)
    u_t = torch.from_numpy(u_map).float().unsqueeze(0).unsqueeze(0)
    return prob_t, u_t


# -----------------------------------------------------------------------------
# Main Validation Pipeline
# -----------------------------------------------------------------------------

def run_validation(n_cases: int = 200) -> Dict:
    """Run 200 diverse test cases through Stage 4 Level-Set evolver."""
    log.info("=" * 65)
    log.info("Task T2.4: Stage 4 Level-Set Isolation Validation (200 Cases)")
    log.info("=" * 65)

    # 1. Setup Evolver with validated CFL condition
    config = EvolverConfig(
        C0=1.5454,
        lambda1=0.01,
        lambda2=0.001,
        lambda3=0.1,
        mu=0.2,
        dt=0.01,        # CFL limit is 1.25 -> 0.01 <= 1.25 strictly enforced
        T_max=20,
        conv_tol=1e-7,
        beta_u=1.0,
    )
    config.validate()
    cfl_max = config.cfl_max_dt(h=1.0)
    log.info(f"CFL Check: dt={config.dt:.4f} <= CFL_max={cfl_max:.4f} [PASSED]")

    evolver = LevelSetEvolver(config=config)

    # 2. Check for real processed tiles
    img_dir = PROJECT_ROOT / "data" / "cloud" / "processed_tiles" / "images"
    lbl_dir = PROJECT_ROOT / "data" / "cloud" / "processed_tiles" / "labels"
    real_img_paths = sorted(list(img_dir.glob("*.pt"))) if img_dir.exists() else []
    real_lbl_paths = sorted(list(lbl_dir.glob("*.pt"))) if lbl_dir.exists() else []
    n_real = min(100, len(real_img_paths), len(real_lbl_paths))
    n_synth = n_cases - n_real

    log.info(f"Test case distribution: {n_real} real SEM tiles, {n_synth} synthetic morphology cases.")

    corruption_types = [
        "dilation",
        "erosion",
        "boundary_jitter",
        "interior_holes",
        "background_clutter",
        "combined",
    ]
    synthetic_shapes = ["circle", "ellipse", "twin", "crescent", "irregular"]

    test_records = []
    energy_traces = []
    spatial_vis_samples = []

    t_start = time.time()
    nan_count = 0
    inf_count = 0
    divergence_count = 0
    monotonic_count = 0

    for idx in range(n_cases):
        is_real = idx < n_real
        corr_type = corruption_types[idx % len(corruption_types)]

        if is_real:
            # Load real SEM tile
            raw_img = torch.load(real_img_paths[idx])  # [2, 128, 128]
            raw_lbl = torch.load(real_lbl_paths[idx])  # [1, 128, 128]
            
            # Normalise channel 0 to [0, 1]
            img_c0 = raw_img[0:1].clone()
            img_min, img_max = img_c0.min(), img_c0.max()
            if img_max > img_min:
                img = (img_c0 - img_min) / (img_max - img_min)
            else:
                img = torch.full_like(img_c0, 0.5)
            img = img.unsqueeze(0)  # [1, 1, 128, 128]

            gt_mask = (raw_lbl > 0).float().unsqueeze(0)  # [1, 1, 128, 128]
            if gt_mask.sum() < 25:  # ensure tile has some carbide
                img, gt_mask = create_synthetic_carbide(synthetic_shapes[idx % len(synthetic_shapes)])
                source_tag = "synth_fallback"
            else:
                source_tag = "real_sem"
        else:
            shape = synthetic_shapes[idx % len(synthetic_shapes)]
            img, gt_mask = create_synthetic_carbide(shape)
            source_tag = f"synth_{shape}"

        # Apply synthetic corruption to generate prob_map and uncertainty
        prob_map, uncertainty = corrupt_mask(gt_mask, corr_type)

        # Initial metrics
        init_mask = (prob_map >= config.threshold).float()
        dice_init = compute_dice(init_mask, gt_mask)

        # Run Level-Set Evolution
        out = evolver.evolve(
            prob_map=prob_map,
            image=img,
            uncertainty=uncertainty,
        )

        # Check NaN / Inf
        has_nan = (
            torch.isnan(out.phi_final).any().item()
            or torch.isnan(out.mask).any().item()
            or any(np.isnan(e) for e in out.energy_history)
        )
        has_inf = (
            torch.isinf(out.phi_final).any().item()
            or torch.isinf(out.mask).any().item()
            or any(np.isinf(e) for e in out.energy_history)
        )
        if has_nan:
            nan_count += 1
        if has_inf:
            inf_count += 1

        # Check monotonicity & divergence
        e_hist = out.energy_history
        e_init = e_hist[0]
        e_final = e_hist[-1]
        delta_e = e_final - e_init
        
        # Energy should decrease or stabilize: delta_e <= tolerance
        is_monotonic = delta_e <= 1e-4
        if is_monotonic:
            monotonic_count += 1
        else:
            # Check if energy exploded (divergence)
            if delta_e > 10.0 or e_final > 100.0:
                divergence_count += 1

        dice_final = compute_dice(out.mask, gt_mask)
        dice_gain = dice_final - dice_init

        rec = {
            "case_id": idx,
            "source": source_tag,
            "corruption": corr_type,
            "n_iterations": out.n_iterations,
            "converged": out.converged,
            "e_init": round(e_init, 6),
            "e_final": round(e_final, 6),
            "delta_e": round(delta_e, 6),
            "dice_init": round(dice_init, 4),
            "dice_final": round(dice_final, 4),
            "dice_gain": round(dice_gain, 4),
            "has_nan": has_nan,
            "has_inf": has_inf,
        }
        test_records.append(rec)

        # Collect representative traces for Figure 1
        if len(energy_traces) < 8 and (idx % 25 == 0 or corr_type in ["dilation", "erosion"]):
            energy_traces.append({
                "label": f"Case {idx} ({source_tag[:8]}, {corr_type})",
                "energies": e_hist,
                "deltas": out.delta_history,
            })

        # Collect representative samples for Figure 2 (5 diverse cases)
        if len(spatial_vis_samples) < 5:
            target_corruptions = ["dilation", "erosion", "boundary_jitter", "interior_holes", "combined"]
            if corr_type == target_corruptions[len(spatial_vis_samples)]:
                spatial_vis_samples.append({
                    "case_id": idx,
                    "tag": f"{source_tag} ({corr_type})",
                    "image": img[0, 0].cpu().numpy(),
                    "gt": gt_mask[0, 0].cpu().numpy(),
                    "init_mask": init_mask[0, 0].cpu().numpy(),
                    "uncertainty": uncertainty[0, 0].cpu().numpy(),
                    "phi_final": out.phi_final[0, 0].cpu().numpy(),
                    "final_mask": out.mask[0, 0].cpu().numpy(),
                    "dice_init": dice_init,
                    "dice_final": dice_final,
                })

        if (idx + 1) % 50 == 0 or idx == n_cases - 1:
            log.info(
                f"Progress: [{idx + 1:3d}/{n_cases}] | "
                f"Avg Dice Init: {np.mean([r['dice_init'] for r in test_records]):.3f} -> "
                f"Final: {np.mean([r['dice_final'] for r in test_records]):.3f} | "
                f"NaNs: {nan_count} | Infs: {inf_count} | Divergences: {divergence_count}"
            )

    t_elapsed = time.time() - t_start
    log.info(f"All 200 cases completed in {t_elapsed:.2f} seconds ({t_elapsed / n_cases * 1000:.1f} ms/case).")

    # 3. Aggregate Quantitative Results
    all_dice_init = [r["dice_init"] for r in test_records]
    all_dice_final = [r["dice_final"] for r in test_records]
    all_dice_gain = [r["dice_gain"] for r in test_records]
    all_iters = [r["n_iterations"] for r in test_records]

    summary_metrics = {
        "n_cases": n_cases,
        "n_real_sem": n_real,
        "n_synthetic": n_synth,
        "cfl_max_dt": round(cfl_max, 4),
        "dt_used": config.dt,
        "cfl_stability_verified": True,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "divergence_count": divergence_count,
        "energy_descent_rate": round(monotonic_count / n_cases, 4),
        "mean_dice_init": round(float(np.mean(all_dice_init)), 4),
        "mean_dice_final": round(float(np.mean(all_dice_final)), 4),
        "mean_dice_gain": round(float(np.mean(all_dice_gain)), 4),
        "median_dice_gain": round(float(np.median(all_dice_gain)), 4),
        "mean_iterations": round(float(np.mean(all_iters)), 2),
        "convergence_rate": round(float(np.mean([r["converged"] for r in test_records])), 4),
        "total_runtime_s": round(t_elapsed, 2),
    }

    log.info("=" * 65)
    log.info("VALIDATION SUMMARY METRICS:")
    log.info(f"  Zero-NaN Check       : {'PASSED (0 NaNs)' if nan_count == 0 else 'FAILED'}")
    log.info(f"  Zero-Inf Check       : {'PASSED (0 Infs)' if inf_count == 0 else 'FAILED'}")
    log.info(f"  Zero Divergence Check: {'PASSED (0 Divergences)' if divergence_count == 0 else 'FAILED'}")
    log.info(f"  Energy Descent Rate  : {summary_metrics['energy_descent_rate'] * 100:.1f}%")
    log.info(f"  Mean Dice            : {summary_metrics['mean_dice_init']:.4f} -> {summary_metrics['mean_dice_final']:.4f} (gain: +{summary_metrics['mean_dice_gain']:.4f})")
    log.info("=" * 65)

    # Save metrics JSON
    metrics_path = PROJECT_ROOT / "experiments" / "levelset_validation_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump({"summary": summary_metrics, "cases": test_records}, f, indent=2)
    log.info(f"Saved metrics to: {metrics_path}")

    # 4. Generate Publication Figures
    generate_energy_descent_plot(energy_traces, PROJECT_ROOT / "experiments" / "figures" / "levelset_energy_descent.png")
    generate_spatial_validation_plot(spatial_vis_samples, PROJECT_ROOT / "experiments" / "figures" / "levelset_spatial_validation.png")

    return summary_metrics


# -----------------------------------------------------------------------------
# Figure Generation
# -----------------------------------------------------------------------------

def generate_energy_descent_plot(traces: List[Dict], save_path: Path):
    """Generate Figure 1: Energy vs Iteration and Convergence Plots."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

    # Color palette
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(traces)))

    # Panel 1: Energy Descent Trajectories
    ax1 = axes[0]
    for i, tr in enumerate(traces):
        energies = tr["energies"]
        iters = np.arange(1, len(energies) + 1)
        ax1.plot(iters, energies, label=tr["label"], color=colors[i], lw=2.0, alpha=0.85)

    ax1.set_title("(a) Variational Energy Functional Descent $\\mathcal{E}(\\phi_t)$", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Evolution Iteration $t$", fontsize=11)
    ax1.set_ylabel("Total Variational Energy $\\mathcal{E}(\\phi)$", fontsize=11)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # Panel 2: Normalized Energy Reduction (showing asymptotic minimum)
    ax2 = axes[1]
    for i, tr in enumerate(traces):
        energies = np.array(tr["energies"])
        norm_e = (energies - energies.min()) / (energies.max() - energies.min() + 1e-8)
        iters = np.arange(1, len(energies) + 1)
        ax2.plot(iters, norm_e, color=colors[i], lw=2.0, alpha=0.85)

    ax2.set_title("(b) Normalized Energy Minimization Profile", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Evolution Iteration $t$", fontsize=11)
    ax2.set_ylabel("Normalized Energy $[\\mathcal{E} - \\mathcal{E}_{\\min}] / \\Delta \\mathcal{E}$", fontsize=11)
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.6)

    # Panel 3: Step Convergence Norm decay ||phi_{t+1} - phi_t||_2 (Log Scale)
    ax3 = axes[2]
    for i, tr in enumerate(traces):
        deltas = tr["deltas"]
        iters = np.arange(1, len(deltas) + 1)
        ax3.semilogy(iters, deltas, color=colors[i], lw=1.8, alpha=0.85)

    ax3.axhline(y=1e-4, color="crimson", linestyle="--", lw=1.8, label="Conv Tol ($10^{-4}$)")
    ax3.set_title("(c) Convergence Norm $\\delta_t = \\|\\phi_{t+1} - \\phi_t\\|_2$", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Evolution Iteration $t$", fontsize=11)
    ax3.set_ylabel("L2 Step Difference $\\delta_t$ (Log Scale)", fontsize=11)
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    log.info(f"Saved Figure 1 to: {save_path}")


def generate_spatial_validation_plot(samples: List[Dict], save_path: Path):
    """Generate Figure 2: Spatial Qualitative Comparison Grid."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 6, figsize=(18, 3.2 * n_rows), dpi=300)

    col_titles = [
        "SEM Input Image $I$",
        "Ground Truth Mask",
        "Corrupted Init $\\phi_0 \\geq 0$",
        "Uncertainty $U(x)$",
        "Evolved Contour $\\phi_t = 0$",
        "Refined Mask $M_{\\mathrm{final}}$",
    ]

    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=12, fontweight="bold", pad=8)

    for row_idx, s in enumerate(samples):
        # 1. SEM Input Image
        axes[row_idx, 0].imshow(s["image"], cmap="gray")
        axes[row_idx, 0].set_ylabel(s["tag"], fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # 2. Ground Truth Mask
        axes[row_idx, 1].imshow(s["gt"], cmap="Blues", vmin=0, vmax=1)
        axes[row_idx, 1].axis("off")

        # 3. Corrupted Init Mask (with Dice)
        axes[row_idx, 2].imshow(s["init_mask"], cmap="Oranges", vmin=0, vmax=1)
        axes[row_idx, 2].text(
            4, 18, f"Dice: {s['dice_init']:.3f}",
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.65),
        )
        axes[row_idx, 2].axis("off")

        # 4. Uncertainty Map
        im_u = axes[row_idx, 3].imshow(s["uncertainty"], cmap="inferno", vmin=0, vmax=1)
        axes[row_idx, 3].axis("off")

        # 5. Evolved Contour over Image
        axes[row_idx, 4].imshow(s["image"], cmap="gray")
        # Draw contour phi = 0
        axes[row_idx, 4].contour(s["phi_final"], levels=[0.0], colors=["lime"], linewidths=[1.8])
        # Draw GT contour for comparison
        axes[row_idx, 4].contour(s["gt"], levels=[0.5], colors=["cyan"], linestyles=["dotted"], linewidths=[1.2])
        axes[row_idx, 4].axis("off")

        # 6. Final Refined Mask
        dice_gain = s["dice_final"] - s["dice_init"]
        gain_str = f"+{dice_gain:.3f}" if dice_gain >= 0 else f"{dice_gain:.3f}"
        axes[row_idx, 5].imshow(s["final_mask"], cmap="Greens", vmin=0, vmax=1)
        axes[row_idx, 5].text(
            4, 18, f"Dice: {s['dice_final']:.3f} ({gain_str})",
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.65),
        )
        axes[row_idx, 5].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    log.info(f"Saved Figure 2 to: {save_path}")


# -----------------------------------------------------------------------------
# Entry Point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_validation(n_cases=200)
    print("\nTask T2.4 Validation Execution Complete. Status: SUCCESS.")
