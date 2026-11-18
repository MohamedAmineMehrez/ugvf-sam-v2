"""
predict.py
===========
UGVF-SEM single-image inference entry point.

Loads a SEM image (TIF or PNG), runs the full four-stage pipeline,
and saves:
  - Binary segmentation mask  (PNG)
  - Uncertainty map           (PNG, colourmap)
  - Routing weight map        (PNG, colourmap)
  - Overlay figure            (PNG, image + mask + uncertainty side-by-side)
  - Metrics JSON              (if ground-truth mask is provided)

Usage
-----
    # Predict on a single tile
    python predict.py \
        --image  data/cloud/processed_tiles/images/tile_0001.tif \
        --checkpoint experiments/checkpoints/pipeline

    # Predict with ground-truth comparison
    python predict.py \
        --image  data/cloud/processed_tiles/images/tile_0001.tif \
        --mask   data/cloud/processed_tiles/labels/tile_0001.png \
        --checkpoint experiments/checkpoints/pipeline

    # Predict without level-set (faster)
    python predict.py \
        --image  path/to/image.tif \
        --checkpoint experiments/checkpoints/pipeline \
        --no-levelset

    # Test mode — no checkpoint needed
    python predict.py --smoke-test
"""

import argparse
import contextlib
import io
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Ensure project root is on sys.path
_PROJECT_ROOT = str(Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch
from PIL import Image

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

_matplotlib_modules = None
_matplotlib_import_error = None

def _get_matplotlib():
    """Import matplotlib once and cache the result for fallback handling."""
    global _matplotlib_modules, _matplotlib_import_error
    if _matplotlib_modules is not None or _matplotlib_import_error is not None:
        return _matplotlib_modules

    try:
        with contextlib.redirect_stderr(io.StringIO()):
            import matplotlib
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm
    except Exception as exc:
        _matplotlib_import_error = exc
        return None

    _matplotlib_modules = (matplotlib, plt, cm)
    return _matplotlib_modules


def _matplotlib_available() -> bool:
    return _get_matplotlib() is not None


# ─────────────────────────────────────────────────────────────────────────────
# Image I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path: str) -> torch.Tensor:
    """
    Load a SEM image from disk as [1, H, W] float32 tensor in [0, 1].
    Supports .tif, .tiff (8-bit and 16-bit), .png, .jpg.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile
            arr = tifffile.imread(str(path)).astype(np.float32)
        except ImportError:
            arr = np.array(Image.open(path)).astype(np.float32)
    elif path.suffix.lower() in {".pt", ".pth"}:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            t = obj
        elif isinstance(obj, np.ndarray):
            t = torch.from_numpy(obj)
        elif isinstance(obj, dict) and "image" in obj:
            t = obj["image"]
            if isinstance(t, np.ndarray):
                t = torch.from_numpy(t)
        else:
            raise ValueError(f"Unsupported .pt content for image: {type(obj)}")

        t = t.detach().cpu().float()

        # Handle common tensor shapes: (B,C,H,W), (C,H,W), (1,H,W), (H,W)
        if t.dim() == 4:
            # If batch dim present, take first element
            if t.shape[0] == 1:
                t = t.squeeze(0)
            else:
                log.warning("Image tensor has batch dim >1; using first element.")
                t = t[0]

        if t.dim() == 3:
            C = t.shape[0]
            # Collapse multi-channel to grayscale by averaging channels
            if C > 1:
                t = t.mean(dim=0)
            else:
                t = t.squeeze(0)

        if t.dim() == 2:
            t = t.unsqueeze(0)

        if t.max() > 1.0:
            t = t / float(t.max())

        return t  # [1, H, W]
    else:
        arr = np.array(Image.open(path).convert("L")).astype(np.float32)

    if arr.max() > 1.0:
        arr = arr / arr.max()

    return torch.from_numpy(arr).unsqueeze(0)   # [1, H, W]


def load_mask(path: str) -> torch.Tensor:
    """Load a binary ground-truth mask as [1, H, W] float32 {0, 1}."""
    path = Path(path)
    if path.suffix.lower() in {".pt", ".pth"}:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu()
        elif isinstance(obj, np.ndarray):
            t = torch.from_numpy(obj)
        elif isinstance(obj, dict) and "mask" in obj:
            t = obj["mask"]
            if isinstance(t, np.ndarray):
                t = torch.from_numpy(t)
        else:
            raise ValueError(f"Unsupported .pt content for mask: {type(obj)}")

        t = t.float()
        if t.dim() == 3 and t.shape[0] in (1, 3):
            if t.shape[0] == 3:
                t = t.mean(dim=0)
            else:
                t = t.squeeze(0)
        if t.dim() == 2:
            t = t.unsqueeze(0)

        arr = (t > 0.5).float()
        return arr

    arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    arr = (arr > 0).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0)   # [1, H, W]


def save_mask(mask: torch.Tensor, path: Path) -> None:
    """Save a binary mask [1, H, W] or [H, W] as a PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (mask.squeeze().cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(str(path))


def save_heatmap(tensor: torch.Tensor, path: Path, cmap: str = "hot") -> None:
    """Save a scalar map [1, H, W] or [H, W] as a colourmap PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor.squeeze().cpu().float().numpy()
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)

    try:
        mpl = _get_matplotlib()
        mpl_error = None
    except Exception as exc:
        mpl = None
        mpl_error = exc

    if mpl is None:
        log.warning(
            "matplotlib unavailable (%s) — saving grayscale heatmap instead.",
            type(mpl_error).__name__ if mpl_error is not None else \
            (type(_matplotlib_import_error).__name__ if _matplotlib_import_error else "ImportError"),
        )
        grey = (arr * 255).astype(np.uint8)
        Image.fromarray(grey, mode="L").save(str(path))
        return

    matplotlib, plt, cm = mpl
    try:
        coloured = (matplotlib.colormaps[cmap](arr)[:, :, :3] * 255).astype(np.uint8)
        Image.fromarray(coloured, mode="RGB").save(str(path))
    except Exception as exc:
        log.warning(
            "Failed to render heatmap with matplotlib (%s); saving grayscale heatmap instead.",
            type(exc).__name__,
        )
        grey = (arr * 255).astype(np.uint8)
        Image.fromarray(grey, mode="L").save(str(path))


# ─────────────────────────────────────────────────────────────────────────────
# Overlay figure
# ─────────────────────────────────────────────────────────────────────────────

def save_overlay_figure(
    image:       torch.Tensor,
    mask:        torch.Tensor,
    uncertainty: torch.Tensor,
    routing_w:   torch.Tensor,
    gt_mask:     Optional[torch.Tensor],
    save_path:   Path,
    title:       str = "UGVF-SEM Prediction",
) -> None:
    """
    Save a multi-panel figure showing:
      Panel 1: Raw SEM image
      Panel 2: Predicted binary mask (overlaid on image)
      Panel 3: Uncertainty map (hot colourmap)
      Panel 4: Routing weight map  (viridis)
      Panel 5: Ground-truth mask   (if provided)
    """
    try:
        mpl = _get_matplotlib()
        mpl_error = None
    except Exception as exc:
        mpl = None
        mpl_error = exc

    if mpl is None:
        log.warning(
            "matplotlib unavailable (%s) — using PIL fallback for overlay figure.",
            type(mpl_error).__name__ if mpl_error is not None else \
            (type(_matplotlib_import_error).__name__ if _matplotlib_import_error else "ImportError"),
        )
        _save_overlay_figure_pil(
            image=image,
            mask=mask,
            uncertainty=uncertainty,
            routing_w=routing_w,
            gt_mask=gt_mask,
            save_path=save_path,
        )
        return

    matplotlib, plt, cm = mpl

    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_np  = image.squeeze().cpu().numpy()
    msk_np  = mask.squeeze().cpu().numpy()
    unc_np  = uncertainty.squeeze().cpu().numpy()
    rw_np   = routing_w.squeeze().cpu().numpy()

    n_panels = 5 if gt_mask is not None else 4
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Panel 1: SEM image
    axes[0].imshow(img_np, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("SEM Image")
    axes[0].axis("off")

    # Panel 2: Mask overlay
    axes[1].imshow(img_np, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*img_np.shape, 4))
    overlay[msk_np > 0.5] = [1, 0.3, 0, 0.5]   # orange overlay
    axes[1].imshow(overlay)
    axes[1].set_title(f"Predicted Mask\n(carbide={msk_np.mean():.3f})")
    axes[1].axis("off")

    # Panel 3: Uncertainty
    im3 = axes[2].imshow(unc_np, cmap="hot", vmin=0, vmax=1)
    axes[2].set_title("Uncertainty U(x)")
    axes[2].axis("off")
    plt.colorbar(im3, ax=axes[2], fraction=0.046)

    # Panel 4: Routing weight
    im4 = axes[3].imshow(rw_np, cmap="viridis", vmin=0, vmax=1)
    axes[3].set_title("Routing w(x)\n(0=SAM2, 1=U-Net)")
    axes[3].axis("off")
    plt.colorbar(im4, ax=axes[3], fraction=0.046)

    # Panel 5: Ground-truth (optional)
    if gt_mask is not None:
        gt_np = gt_mask.squeeze().cpu().numpy()
        axes[4].imshow(img_np, cmap="gray", vmin=0, vmax=1)
        gt_overlay = np.zeros((*img_np.shape, 4))
        gt_overlay[gt_np > 0.5] = [0, 0.7, 0, 0.5]   # green overlay
        axes[4].imshow(gt_overlay)
        axes[4].set_title("Ground Truth")
        axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Overlay figure saved: %s", save_path)


def _save_overlay_figure_pil(
    image:       torch.Tensor,
    mask:        torch.Tensor,
    uncertainty: torch.Tensor,
    routing_w:   torch.Tensor,
    gt_mask:     Optional[torch.Tensor],
    save_path:   Path,
) -> None:
    """Fallback overlay figure using PIL when matplotlib is unavailable."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    img_np  = image.squeeze().cpu().numpy()
    msk_np  = mask.squeeze().cpu().numpy()
    unc_np  = uncertainty.squeeze().cpu().numpy()
    rw_np   = routing_w.squeeze().cpu().numpy()

    def to_rgb(arr: np.ndarray) -> Image.Image:
        return Image.fromarray((arr * 255).astype(np.uint8)).convert("RGB")

    sem_img = to_rgb(img_np)

    mask_overlay = sem_img.copy()
    mask_pixels = mask_overlay.load()
    for y in range(mask_overlay.height):
        for x in range(mask_overlay.width):
            if msk_np[y, x] > 0.5:
                r, g, b = mask_pixels[x, y]
                mask_pixels[x, y] = (min(255, r + 120), g, b)

    unc_img = to_rgb(unc_np)
    routing_img = to_rgb(rw_np)

    panels = [sem_img, mask_overlay, unc_img, routing_img]
    if gt_mask is not None:
        gt_np = gt_mask.squeeze().cpu().numpy()
        gt_overlay = sem_img.copy()
        gt_pixels = gt_overlay.load()
        for y in range(gt_overlay.height):
            for x in range(gt_overlay.width):
                if gt_np[y, x] > 0.5:
                    r, g, b = gt_pixels[x, y]
                    gt_pixels[x, y] = (r, min(255, g + 120), b)
        panels.append(gt_overlay)

    width = sem_img.width * len(panels)
    height = sem_img.height
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    for idx, panel in enumerate(panels):
        canvas.paste(panel, (idx * sem_img.width, 0))

    canvas.save(str(save_path))
    log.info("Overlay figure saved with PIL fallback: %s", save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_and_save_metrics(
    pred_mask:  torch.Tensor,
    gt_mask:    torch.Tensor,
    uncertainty: torch.Tensor,
    save_path:  Path,
) -> dict:
    """Compute all metrics and save to JSON."""
    from src.utils.metrics import compute_all_metrics

    try:
        metrics = compute_all_metrics(
            pred          = pred_mask.cpu().numpy(),
            gt            = gt_mask.cpu().numpy(),
            uncertainties = uncertainty.cpu().numpy(),
            threshold     = 0.5,
        )
    except Exception as exc:
        log.warning(
            "Failed to compute metrics (%s); metrics will be omitted.",
            type(exc).__name__,
        )
        return {}

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump({k: round(v, 6) for k, v in metrics.items()
                   if isinstance(v, float)}, f, indent=2)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main predict function
# ─────────────────────────────────────────────────────────────────────────────

def predict(
    image_path:   str,
    checkpoint:   str,
    output_dir:   str            = "experiments/results/predictions",
    gt_mask_path: Optional[str] = None,
    run_levelset: bool           = True,
    device:       str            = "auto",
    sam2_mock:    bool           = False,
) -> dict:
    """
    Run full UGVF-SEM inference on a single SEM image.

    Parameters
    ----------
    image_path    : path to .tif or .png SEM image
    checkpoint    : path to pipeline checkpoint directory
    output_dir    : where to save all outputs
    gt_mask_path  : optional ground-truth mask for metric computation
    run_levelset  : if True, run Stage 4 geometric refinement
    device        : 'auto' | 'cpu' | 'cuda'
    sam2_mock     : use mock SAM2 (for testing without SAM2 installed)

    Returns
    -------
    dict with paths to all saved output files and computed metrics
    """
    from src.pipeline import load_pipeline, build_pipeline, PipelineConfig

    out_dir  = Path(output_dir)
    img_stem = Path(image_path).stem

    # ── Load pipeline ─────────────────────────────────────────────────────────
    ckpt_path = Path(checkpoint) if checkpoint else None
    if ckpt_path and ckpt_path.exists() and (ckpt_path / "config.json").exists():
        log.info("Loading pipeline from checkpoint: %s", ckpt_path)
        pipeline = load_pipeline(str(ckpt_path), device=device)
    else:
        log.info(
            "Full pipeline checkpoint not found at %s. Initialising cascade with individual stage checkpoints...",
            ckpt_path,
        )
        # Check for individual stage checkpoints
        yolo_path = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt"
        unet_path = "experiments/checkpoints/unet/best_model.pt"
        use_yolo = Path(yolo_path).exists()
        unet_weights = unet_path if Path(unet_path).exists() else ""
        
        cfg = PipelineConfig(
            device           = device,
            sam2_checkpoint  = "models/sam2/sam2.1_hiera_large.pt",
            sam2_config      = "models/sam2/sam2.1_hiera_large.yaml",
            sam2_mock        = sam2_mock,
            use_yolo         = use_yolo,
            yolo_weights     = yolo_path,
            unet_in_channels = 2 if unet_weights else 1,
            unet_weights     = unet_weights,
        )
        pipeline = build_pipeline(cfg)

    # ── Load image ────────────────────────────────────────────────────────────
    log.info("Loading image: %s", image_path)
    image = load_image(image_path)
    H, W  = image.shape[1], image.shape[2]
    log.info("  Size: %d × %d px", H, W)

    # ── Load ground-truth ─────────────────────────────────────────────────────
    gt_mask = None
    if gt_mask_path:
        gt_mask = load_mask(gt_mask_path)
        log.info("Ground-truth mask loaded: %s", gt_mask_path)

    # ── Run inference ─────────────────────────────────────────────────────────
    log.info("Running UGVF-SEM inference …  (level-set=%s)", run_levelset)
    with torch.no_grad():
        output = pipeline.predict(
            image.unsqueeze(0),   # [1,1,H,W]
            run_levelset=run_levelset,
        )

    carbide_frac = output.mask.mean().item()
    log.info("  Carbide fraction : %.4f  (%.1f%% of pixels)",
             carbide_frac, carbide_frac * 100)
    log.info("  Uncertainty mean : %.4f",
             output.u_composite.mean().item())
    log.info("  Router β         : %.4f",
             pipeline.router.beta.item())

    # ── Save outputs ──────────────────────────────────────────────────────────
    saved = {}

    mask_path = out_dir / f"{img_stem}_mask.png"
    save_mask(output.mask, mask_path)
    saved["mask"] = str(mask_path)
    log.info("Mask saved: %s", mask_path)

    unc_path = out_dir / f"{img_stem}_uncertainty.png"
    save_heatmap(output.u_composite, unc_path, cmap="hot")
    saved["uncertainty"] = str(unc_path)
    log.info("Uncertainty map saved: %s", unc_path)

    routing_path = out_dir / f"{img_stem}_routing.png"
    save_heatmap(output.routing_weight, routing_path, cmap="viridis")
    saved["routing"] = str(routing_path)
    log.info("Routing weight map saved: %s", routing_path)

    overlay_path = out_dir / f"{img_stem}_overlay.png"
    save_overlay_figure(
        image        = image,
        mask         = output.mask.squeeze(0),
        uncertainty  = output.u_composite.squeeze(0),
        routing_w    = output.routing_weight.squeeze(0),
        gt_mask      = gt_mask,
        save_path    = overlay_path,
        title        = f"UGVF-SEM — {Path(image_path).name}",
    )
    saved["overlay"] = str(overlay_path)

    # ── Compute metrics (if GT provided) ─────────────────────────────────────
    metrics = {}
    if gt_mask is not None:
        metrics_path = out_dir / f"{img_stem}_metrics.json"
        metrics = compute_and_save_metrics(
            pred_mask   = output.mask.squeeze(0),
            gt_mask     = gt_mask,
            uncertainty = output.u_composite.squeeze(0),
            save_path   = metrics_path,
        )
        saved["metrics"] = str(metrics_path)

        log.info("\n── Metrics ───────────────────────────────────────────────")
        for k in ["dice", "iou", "precision", "recall", "ece", "hausdorff"]:
            v = metrics.get(k, float("nan"))
            if v == v:
                log.info("  %-16s %.4f", k, v)

    # ── Summary JSON ─────────────────────────────────────────────────────────
    summary = {
        "image"         : str(image_path),
        "image_size"    : [H, W],
        "carbide_frac"  : round(carbide_frac, 6),
        "u_mean"        : round(float(output.u_composite.mean()), 6),
        "router_beta"   : round(float(pipeline.router.beta.item()), 4),
        "run_levelset"  : run_levelset,
        "saved_files"   : saved,
        "metrics"       : {k: round(v, 6) for k, v in metrics.items()
                           if isinstance(v, float)},
    }
    summary_path = out_dir / f"{img_stem}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    saved["summary"] = str(summary_path)
    log.info("\nSummary saved: %s", summary_path)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    import tempfile, shutil

    print("=" * 55)
    print("UGVF-SEM  predict.py Smoke Test")
    print("=" * 55)

    import tifffile
    tmp = Path(tempfile.mkdtemp())

    # Create a fake 128×128 SEM tile + mask
    rng     = np.random.default_rng(42)
    img_arr = rng.random((128, 128), dtype=np.float32)
    msk_arr = (img_arr > 0.7).astype(np.uint8) * 255

    img_path = tmp / "test_tile.tif"
    msk_path = tmp / "test_mask.png"
    tifffile.imwrite(str(img_path), img_arr)
    Image.fromarray(msk_arr, mode="L").save(str(msk_path))

    print(f"\nFake tile  : {img_path}")
    print(f"Fake mask  : {msk_path}")

    # Run predict (no checkpoint — uses untrained weights + mock SAM2)
    summary = predict(
        image_path   = str(img_path),
        checkpoint   = str(tmp / "no_checkpoint"),
        output_dir   = str(tmp / "results"),
        gt_mask_path = str(msk_path),
        run_levelset = True,
        device       = "cpu",
        sam2_mock    = True,
    )

    # Verify outputs exist
    for key in ["mask", "uncertainty", "routing", "overlay", "summary"]:
        p = Path(summary["saved_files"][key])
        assert p.exists(), f"Missing output: {p}"
        print(f"  {key:<12} : {p.name}  [OK]")

    print(f"\n  carbide_frac : {summary['carbide_frac']:.4f}")
    print(f"  u_mean       : {summary['u_mean']:.4f}")

    if summary.get("metrics"):
        dice = summary["metrics"].get("dice", "N/A")
        ece  = summary["metrics"].get("ece",  "N/A")
        if isinstance(dice, float):
            print(f"  dice         : {dice:.4f}")
        else:
            print(f"  dice         : {dice}")
        if isinstance(ece, float):
            print(f"  ece          : {ece:.4f}")
        else:
            print(f"  ece          : {ece}")

    shutil.rmtree(tmp)
    print("\n" + "=" * 55)
    print("ALL TESTS PASSED [OK]")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run UGVF-SEM inference on SEM images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image", default=None,
                   help="Path to single input SEM image (.tif or .png).")
    p.add_argument("--mask", default=None,
                   help="Path to ground-truth mask (optional, for metric computation).")
    p.add_argument("--holdout", action="store_true",
                   help="Run end-to-end inference on held-out test images from data/cloud/preprocessed/hold-out/.")
    p.add_argument("--num-images", type=int, default=3,
                   help="Number of images to process when using --holdout (default 3 matching T3.1). Set to 0 or -1 for all.")
    p.add_argument("--images-dir", default=None,
                   help="Directory containing SEM images to predict.")
    p.add_argument("--checkpoint",
                   default="experiments/checkpoints/pipeline",
                   help="Pipeline checkpoint directory.")
    p.add_argument("--output-dir",
                   default="experiments/results/predictions",
                   help="Directory to save all outputs.")
    p.add_argument("--device",      default="auto")
    p.add_argument("--no-levelset", action="store_true",
                   help="Skip Stage 4 level-set refinement (faster).")
    p.add_argument("--sam2-mock",   action="store_true",
                   help="Use mock SAM2 (for testing without SAM2 installed).")
    p.add_argument("--smoke-test",  action="store_true",
                   help="Run smoke test (no real image or checkpoint needed).")
    return p


def main():
    args = build_parser().parse_args()

    if args.smoke_test:
        _smoke_test()
        return

    if args.holdout:
        from src.utils.data_loader import CarbideHoldOutDataset
        holdout_ds = CarbideHoldOutDataset(data_root="data")
        pairs = holdout_ds.pairs
        if args.num_images and args.num_images > 0:
            pairs = pairs[:args.num_images]
        log.info("Running cascade prediction on %d held-out test images...", len(pairs))
        
        all_metrics = {}
        for img_path, lbl_path in pairs:
            log.info("\n" + "=" * 60)
            log.info("Processing hold-out image: %s", img_path.name)
            log.info("=" * 60)
            summary = predict(
                image_path   = str(img_path),
                checkpoint   = args.checkpoint,
                output_dir   = args.output_dir,
                gt_mask_path = str(lbl_path) if lbl_path and Path(lbl_path).exists() else None,
                run_levelset = not args.no_levelset,
                device       = args.device,
                sam2_mock    = args.sam2_mock,
            )
            if summary.get("metrics"):
                all_metrics[img_path.name] = summary["metrics"]

        if all_metrics:
            summary_metrics_path = Path(args.output_dir) / "holdout_metrics_summary.json"
            summary_metrics_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Compute average across holdout images
            keys = ["dice", "iou", "precision", "recall", "ece", "compactness_error"]
            avg_metrics = {}
            for k in keys:
                vals = [m[k] for m in all_metrics.values() if k in m and isinstance(m[k], (int, float)) and m[k] == m[k]]
                if vals:
                    avg_metrics[f"mean_{k}"] = round(float(np.mean(vals)), 6)
                    avg_metrics[f"std_{k}"] = round(float(np.std(vals)), 6)
            
            full_summary = {
                "per_image": all_metrics,
                "summary": avg_metrics,
            }
            with open(summary_metrics_path, "w") as f:
                json.dump(full_summary, f, indent=2)
            log.info("\nHold-out aggregate summary saved: %s", summary_metrics_path)
            log.info("Aggregate Results:")
            for k, v in avg_metrics.items():
                log.info("  %-20s %s", k, v)
        log.info("\nHoldout processing complete. ✓")
        return

    if not args.image:
        print("ERROR: --image or --holdout is required. Use --smoke-test for a quick test.")
        print("Example:")
        print("  python predict.py --holdout")
        print("  python predict.py --image path/to/tile.tif --checkpoint experiments/checkpoints/pipeline")
        sys.exit(1)

    summary = predict(
        image_path   = args.image,
        checkpoint   = args.checkpoint,
        output_dir   = args.output_dir,
        gt_mask_path = args.mask,
        run_levelset = not args.no_levelset,
        device       = args.device,
        sam2_mock    = args.sam2_mock,
    )

    log.info("\n── Output files ──────────────────────────────────────────")
    for k, v in summary["saved_files"].items():
        log.info("  %-14s %s", k, v)
    log.info("\nDone. ✓")


if __name__ == "__main__":
    main()
