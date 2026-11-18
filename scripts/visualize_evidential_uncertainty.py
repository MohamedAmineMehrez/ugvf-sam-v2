"""
scripts/visualize_evidential_uncertainty.py
============================================
Task T2.1 Visual Validation: Run Evidential SAM2 on real carbide tiles
and generate multi-panel visual maps showing Dirichlet uncertainty decomposition.

Outputs:
  experiments/qa/evidential_uncertainty/
    ├── tile_00000_evidential_qa.png
    ├── tile_00001_evidential_qa.png
    └── summary.json
"""

import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage2_sam2.uncertainty import UncertaintyDecomposer


def visualize_stage2_uncertainty(num_samples: int = 5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[+] Initializing SAM2Wrapper on device: {device}...")

    wrapper = SAM2Wrapper(
        checkpoint="models/sam2/sam2.1_hiera_large.pt",
        config_file="models/sam2/sam2.1_hiera_large.yaml",
        device=device,
        mock_mode=False
    )
    wrapper.eval()

    image_dir = Path("data/cloud/processed_tiles/images")
    label_dir = Path("data/cloud/processed_tiles/labels")
    output_dir = Path("experiments/qa/evidential_uncertainty")
    output_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(list(image_dir.glob("*.tif")) + list(image_dir.glob("*.png")) + list(image_dir.glob("*.pt")))
    if not img_files:
        print("[!] No tiles found in data/cloud/processed_tiles/images!")
        return

    print(f"[+] Found {len(img_files)} tile images. Processing top {num_samples} samples...")

    summary_stats = []

    for img_p in img_files[:num_samples]:
        stem = img_p.stem
        lbl_p = label_dir / f"{stem}.pt"
        if not lbl_p.exists():
            lbl_p = label_dir / f"{stem}.png"

        # Load image
        if img_p.suffix == ".pt":
            img_t = torch.load(str(img_p))
            if torch.is_tensor(img_t):
                img_np = img_t.numpy()
            else:
                img_np = np.asarray(img_t)
            if img_np.ndim == 3 and img_np.shape[0] == 2:
                # Merge SE2 + InLens channels (0.5 * SE2 + 0.5 * InLens)
                img_np = 0.5 * img_np[0] + 0.5 * img_np[1]
            elif img_np.ndim == 3:
                img_np = img_np[0]
        elif img_p.suffix in [".tif", ".tiff"]:
            img_np = tifffile.imread(str(img_p))
        else:
            img_np = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)

        if img_np.dtype != np.float32:
            img_min, img_max = img_np.min(), img_np.max()
            img_np = (img_np.astype(np.float32) - img_min) / (img_max - img_min + 1e-8)

        # Convert to tensor [1, 1, H, W]
        img_tensor = torch.from_numpy(img_np).float()
        while img_tensor.ndim < 4:
            img_tensor = img_tensor.unsqueeze(0)
        if img_tensor.ndim > 4:
            img_tensor = img_tensor.squeeze()
            while img_tensor.ndim < 4:
                img_tensor = img_tensor.unsqueeze(0)
        img_tensor = img_tensor.to(device)


        # Load ground truth mask
        if lbl_p.exists():
            if lbl_p.suffix == ".pt":
                gt_t = torch.load(str(lbl_p))
                gt_np = gt_t.numpy().squeeze() if torch.is_tensor(gt_t) else gt_t.squeeze()
            else:
                gt_np = cv2.imread(str(lbl_p), cv2.IMREAD_GRAYSCALE)
            gt_np = (gt_np > 0).astype(np.float32)
        else:
            gt_np = np.zeros_like(img_np)

        # Compute bounding box from GT mask to simulate YOLO box prompt
        box_tensor = None
        ys, xs = np.where(gt_np > 0)
        if len(xs) > 0:
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
            box_tensor = torch.tensor([[x0, y0, x1, y1]], device=device).float()

        # Run Stage 2 prediction
        with torch.no_grad():
            res = wrapper.predict(img_tensor, box=box_tensor)

        probs_map = res.probs.squeeze().cpu().numpy()
        u_comp = res.u_composite.squeeze().cpu().numpy()
        u_al = res.uncertainty.u_aleatoric.squeeze().cpu().numpy()
        u_ep = res.uncertainty.u_epistemic.squeeze().cpu().numpy()
        u_task = res.uncertainty.u_task.squeeze().cpu().numpy()
        alpha_sum = res.uncertainty.S.squeeze().cpu().numpy()

        # Generate 6-panel plot
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        fig.suptitle(f"UGVF-SEM Stage 2 Evidential UQ — {stem} (Prompt: {res.prompt_type})", fontsize=14, fontweight="bold")

        # 1. Image + GT contour
        axes[0, 0].imshow(img_np, cmap="gray")
        if gt_np.sum() > 0:
            axes[0, 0].contour(gt_np, colors="lime", linewidths=1.5)
        axes[0, 0].set_title("SEM Image + GT Contour (Lime)")
        axes[0, 0].axis("off")

        # 2. Predicted Carbide Probability
        im1 = axes[0, 1].imshow(probs_map, cmap="magma", vmin=0, vmax=1)
        axes[0, 1].set_title("Evidential Probabilities (p)")
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
        axes[0, 1].axis("off")

        # 3. Composite Uncertainty Map
        im2 = axes[0, 2].imshow(u_comp, cmap="inferno", vmin=0, vmax=1)
        axes[0, 2].set_title("Composite Uncertainty U(x) [Routing]")
        plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)
        axes[0, 2].axis("off")

        # 4. Aleatoric Uncertainty
        im3 = axes[1, 0].imshow(u_al, cmap="viridis")
        axes[1, 0].set_title("Aleatoric (Image Noise)")
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)
        axes[1, 0].axis("off")

        # 5. Epistemic Uncertainty
        im4 = axes[1, 1].imshow(u_ep, cmap="plasma")
        axes[1, 1].set_title("Epistemic (Model Ignorance)")
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)
        axes[1, 1].axis("off")

        # 6. Task Uncertainty / Vacuity
        im5 = axes[1, 2].imshow(u_task, cmap="cividis")
        axes[1, 2].set_title("Task / Vacuity (K / S)")
        plt.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)
        axes[1, 2].axis("off")

        plt.tight_layout()
        out_fig = output_dir / f"{stem}_evidential_qa.png"
        plt.savefig(out_fig, dpi=150, bbox_inches="tight")
        plt.close()

        summary_stats.append({
            "tile": stem,
            "prompt_type": res.prompt_type,
            "min_evidence_S": float(alpha_sum.min()),
            "max_evidence_S": float(alpha_sum.max()),
            "mean_uncertainty_U": float(u_comp.mean()),
            "max_uncertainty_U": float(u_comp.max()),
        })

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary_stats, f, indent=2)

    print(f"[OK] Saved {len(summary_stats)} evidential QA visualization plots in {output_dir}")

if __name__ == "__main__":
    visualize_stage2_uncertainty()
