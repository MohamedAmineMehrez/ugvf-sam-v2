"""
scripts/validate_routing.py
===========================
Validation script for SoftRouting module (Task T2.3).

Generates:
  1. 1D sigmoid sweep plot: w vs. U for beta in {0.5, 1.0, 2.0, 5.0} at fixed mu_U=0.5, sigma_U=0.15.
     Saved to experiments/figures/routing_sigmoid_sweep.png.
  2. 2D spatial validation plot: Synthetic 2D uncertainty map U and corresponding routing weights w (beta=2.0).
     Saved to experiments/figures/routing_spatial_validation.png.
  3. Summary statistics: Mean and std of w across beta values.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.routing import SoftRouting


def create_synthetic_2d_uncertainty(size: int = 256) -> torch.Tensor:
    """
    Generate synthetic 2D uncertainty map [1, 1, size, size].

    Features:
      - Low background uncertainty (U ≈ 0.05, highly confident matrix)
      - High uncertainty circular blob at center (U ≈ 0.85, ambiguous boundary)
      - Smooth transition region across boundary
    """
    y, x = np.ogrid[:size, :size]
    center_y, center_x = size / 2.0, size / 2.0
    radius = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

    # Blob radius = 64 pixels with smooth transition width of 8 pixels
    r0 = 64.0
    dr = 8.0
    transition = 1.0 / (1.0 + np.exp((radius - r0) / dr))

    # Base background uncertainty: 0.05, blob peak: 0.85
    u_map = 0.05 + 0.80 * transition
    # Add slight realistic spatial texture
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0.0, 0.015, size=(size, size))
    u_map = np.clip(u_map + noise, 0.0, 1.0).astype(np.float32)

    return torch.from_numpy(u_map).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]


def run_1d_sweep(output_path: Path) -> None:
    """Generate and save 1D sweep plot of w vs U across beta in {0.5, 1.0, 2.0, 5.0}."""
    betas = [0.5, 1.0, 2.0, 5.0]
    colors = ["#2b5c8f", "#2ca02c", "#ff7f0e", "#d62728"]
    u_vals = torch.linspace(0.0, 1.0, 300)
    mu_fixed = 0.5
    sigma_fixed = 0.15

    plt.figure(figsize=(8, 5.5), dpi=300)
    for beta_val, color in zip(betas, colors):
        module = SoftRouting(beta_init=beta_val)
        w, _, _ = module(u_vals, mu=mu_fixed, sigma=sigma_fixed)
        plt.plot(
            u_vals.numpy(),
            w.detach().numpy(),
            label=f"$\\beta = {beta_val:.1f}$",
            color=color,
            linewidth=2.2,
        )

    # Reference guidelines
    plt.axvline(x=0.5, color="gray", linestyle="--", alpha=0.6, label="$\\mu_U = 0.50$")
    plt.axhline(y=0.5, color="gray", linestyle=":", alpha=0.6)
    plt.axhline(y=0.1, color="black", linestyle="-.", alpha=0.3)
    plt.axhline(y=0.9, color="black", linestyle="-.", alpha=0.3)

    plt.title("Soft Uncertainty-Guided Routing: 1D Sigmoid Sweep\n$w(x) = \\sigma\\left(\\beta \\cdot \\frac{U(x) - \\mu_U}{\\sigma_U}\\right)$ with $\\mu_U=0.50, \\sigma_U=0.15$", fontsize=12, pad=12)
    plt.xlabel("Uncertainty $U(x)$", fontsize=11)
    plt.ylabel("Routing Weight $w(x)$", fontsize=11)
    plt.xlim(0.0, 1.0)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[OK] Saved 1D sigmoid sweep to {output_path}")


def run_2d_validation(u_map: torch.Tensor, output_path: Path, beta: float = 2.0) -> None:
    """Generate and save 2D spatial validation side-by-side plot for beta=2.0."""
    module = SoftRouting(beta_init=beta)
    w_map, mu_U, sigma_U = module(u_map)

    u_np = u_map.squeeze().numpy()
    w_np = w_map.squeeze().detach().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300)

    # 1. Synthetic Uncertainty Map
    im0 = axes[0].imshow(u_np, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"Synthetic Uncertainty Map $U(x)$\n$(\\mu_U = {mu_U.item():.3f},\\ \\sigma_U = {sigma_U.item():.3f})$", fontsize=11)
    axes[0].axis("off")
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cbar0.set_label("Uncertainty $U$", rotation=270, labelpad=14)

    # 2. Routing Weight Map w
    im1 = axes[1].imshow(w_np, cmap="plasma", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Routing Weight Map $w(x)$ ($\\beta = {beta:.1f}$)\n$w \\approx 0$ (SAM2) $\\rightarrow$ $w \\approx 1$ (U-Net)", fontsize=11)
    axes[1].axis("off")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.set_label("Routing Weight $w$", rotation=270, labelpad=14)

    fig.suptitle("UGVF-SEM Task T2.3: Spatial Uncertainty-Guided Routing Validation", fontsize=13, y=0.98)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[OK] Saved 2D spatial validation to {output_path}")


def print_summary_statistics(u_map: torch.Tensor) -> None:
    """Compute and print summary statistics (mean / std of w) across beta values."""
    betas = [0.5, 1.0, 2.0, 5.0]
    print("\n" + "=" * 65)
    print(f"{'Beta':<10} | {'Mean w':<12} | {'Std w':<12} | {'Min w':<10} | {'Max w':<10}")
    print("-" * 65)

    for beta in betas:
        module = SoftRouting(beta_init=beta)
        w, mu_U, sigma_U = module(u_map)
        w_vals = w.detach().numpy()
        mean_w = np.mean(w_vals)
        std_w = np.std(w_vals)
        min_w = np.min(w_vals)
        max_w = np.max(w_vals)
        print(f"{beta:<10.1f} | {mean_w:<12.4f} | {std_w:<12.4f} | {min_w:<10.4f} | {max_w:<10.4f}")
    print("=" * 65 + "\n")


def main() -> None:
    print("==========================================================")
    print("  UGVF-SEM Task T2.3: Soft Routing Module Validation      ")
    print("==========================================================")

    figures_dir = PROJECT_ROOT / "experiments" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. 1D sweep
    sweep_path = figures_dir / "routing_sigmoid_sweep.png"
    run_1d_sweep(sweep_path)

    # 2. Synthetic 2D map
    u_2d = create_synthetic_2d_uncertainty(size=256)
    spatial_path = figures_dir / "routing_spatial_validation.png"
    run_2d_validation(u_2d, spatial_path, beta=2.0)

    # 3. Summary statistics
    print_summary_statistics(u_2d)


if __name__ == "__main__":
    main()
