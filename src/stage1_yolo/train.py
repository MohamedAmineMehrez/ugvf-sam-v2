"""
src/stage1_yolo/train.py
========================
Fine-tune YOLOv8n-seg on the Rodare carbide SEM dataset — Stage 1 of UGVF-SEM.

Role of Stage 1 in the full pipeline
--------------------------------------
YOLO is the optional but valuable first stage. Given a full-resolution
SEM image (2048 × 1404 px), it detects carbide-rich bounding boxes and
coarse masks before sending them to SAM2.

Without YOLO:
  SAM2 uses a uniform grid of point prompts across the whole image
  → slow, may miss densely clustered carbides

With YOLO:
  SAM2 receives tight bounding boxes per detected carbide region
  → faster, more accurate SAM2 masks, better uncertainty estimates
  → directly improves Stage 2 evidential head calibration

Dataset preparation
--------------------
The Rodare dataset uses binary PNG masks (carbide=255, background=0).
YOLO segmentation requires a specific directory layout and label format:

  yolo_dataset/
  ├── images/
  │   ├── train/    ← .png converted from .tif tiles
  │   └── val/
  ├── labels/
  │   ├── train/    ← .txt  (YOLO polygon format)
  │   └── val/
  └── dataset.yaml

YOLO label format (one line per carbide instance):
  class_id x1 y1 x2 y2 ... xn yn   (normalised to [0,1], polygon vertices)
  e.g.: 0 0.23 0.15 0.45 0.15 0.45 0.46 0.23 0.46

Training configuration
-----------------------
  Model    : YOLOv8n-seg (nano — fastest, adequate for 128×128 tiles)
  Epochs   : 100  (matches CARDE protocol)
  Batch    : 4    (small dataset — 1536 train tiles)
  Image sz : 128  (exact tile size — no rescaling needed)
  Device   : auto (CUDA if available)
  Seed     : 42

Usage
-----
    # Full pipeline (prepare dataset + train)
    python src/stage1_yolo/train.py --data-root data --epochs 100

    # From Python
    from src.stage1_yolo.train import prepare_yolo_dataset, train_yolo
    dataset_yaml = prepare_yolo_dataset(data_root="data")
    train_yolo(dataset_yaml=dataset_yaml, weights="models/yolo/yolov8n-seg.pt")
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import binary_erosion, label
from tqdm import tqdm

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Paths matching data_loader.py layout
_CLOUD_SUBDIR       = "cloud"
_TILE_IMAGES_SUBDIR = "processed_tiles/images"
_TILE_LABELS_SUBDIR = "processed_tiles/labels"

# YOLO dataset layout (written inside data_root)
_YOLO_DATASET_DIR   = "yolo_dataset"

# Split matching data_loader.py (80/10/10, seed=42)
_TRAIN_FRAC = 0.80
_VAL_FRAC   = 0.10

# Minimum carbide pixel area to include as a YOLO instance
MIN_CARBIDE_AREA_PX = 9    # 3×3 pixels minimum

# Maximum polygon vertices per contour (subsampled for efficiency)
MAX_POLYGON_POINTS  = 50


# ─────────────────────────────────────────────────────────────────────────────
# Mask → YOLO label conversion
# ─────────────────────────────────────────────────────────────────────────────

def mask_to_yolo_polygons(
    mask_np:   np.ndarray,
    img_h:     int,
    img_w:     int,
    min_area:  int = MIN_CARBIDE_AREA_PX,
    max_pts:   int = MAX_POLYGON_POINTS,
) -> list:
    """
    Convert a binary segmentation mask to YOLO polygon label lines.

    Each connected component in the mask becomes one YOLO instance line:
        0 x1 y1 x2 y2 ... xn yn

    Coordinates are normalised to [0, 1].
    Boundary pixels are extracted via morphological erosion, then sorted
    by angle from the component centroid to form a valid polygon.

    Parameters
    ----------
    mask_np  : [H, W]  uint8 or bool  binary mask  (255 or 1 = carbide)
    img_h    : image height  (for normalisation)
    img_w    : image width
    min_area : minimum connected component area in pixels
    max_pts  : maximum polygon vertices (subsampled if exceeded)

    Returns
    -------
    list of str — one YOLO label line per carbide instance
    """
    binary   = (mask_np > 0).astype(np.uint8)
    labeled, n_comp = label(binary)
    lines    = []

    for i in range(1, n_comp + 1):
        component = (labeled == i).astype(np.uint8)
        area      = int(component.sum())
        if area < min_area:
            continue

        # Extract boundary via erosion
        struct   = np.ones((3, 3), dtype=np.uint8)
        eroded   = binary_erosion(component, structure=struct)
        boundary = component.astype(bool) & ~eroded.astype(bool)
        ys, xs   = np.where(boundary)

        if len(xs) < 4:
            # Fallback to bounding box polygon for tiny components
            ymin, ymax = ys.min(), ys.max()
            xmin, xmax = xs.min(), xs.max()
            xs_ord = np.array([xmin, xmax, xmax, xmin], dtype=float)
            ys_ord = np.array([ymin, ymin, ymax, ymax], dtype=float)
        else:
            # Sort boundary pixels by angle from centroid → convex-ish polygon
            cy, cx = float(ys.mean()), float(xs.mean())
            angles = np.arctan2(ys.astype(float) - cy,
                                xs.astype(float) - cx)
            order  = np.argsort(angles)
            xs_ord = xs[order].astype(float)
            ys_ord = ys[order].astype(float)

            # Subsample to max_pts vertices
            if len(xs_ord) > max_pts:
                step   = len(xs_ord) // max_pts
                xs_ord = xs_ord[::step]
                ys_ord = ys_ord[::step]

        # Normalise to [0, 1]
        xs_norm = np.clip(xs_ord / img_w, 0.0, 1.0)
        ys_norm = np.clip(ys_ord / img_h, 0.0, 1.0)

        # Build label line: "0 x1 y1 x2 y2 ..."
        coords = " ".join(
            f"{x:.6f} {y:.6f}" for x, y in zip(xs_norm, ys_norm)
        )
        lines.append(f"0 {coords}")

    return lines


# ─────────────────────────────────────────────────────────────────────────────
# Dataset preparation
# ─────────────────────────────────────────────────────────────────────────────

def prepare_yolo_dataset(
    data_root:   str = "data",
    output_dir:  str = None,
    seed:        int = 42,
    train_frac:  float = _TRAIN_FRAC,
    val_frac:    float = _VAL_FRAC,
    overwrite:   bool = False,
) -> str:
    """
    Convert CARDE tile dataset to YOLO segmentation format.

    Reads from:
        data/cloud/processed_tiles/{images,labels}/

    Writes to:
        data/yolo_dataset/
        ├── images/{train,val}/   ← PNG images (converted from TIF)
        ├── labels/{train,val}/   ← YOLO polygon .txt files
        └── dataset.yaml

    Parameters
    ----------
    data_root  : project data directory
    output_dir : where to write the YOLO dataset  (default: data_root/yolo_dataset)
    seed       : random seed for reproducible train/val split
    train_frac : fraction of tiles for training  (default 0.80)
    val_frac   : fraction of tiles for validation (default 0.10)
    overwrite  : if True, delete and recreate existing dataset

    Returns
    -------
    str — path to the generated dataset.yaml file

    Notes
    -----
    - The split here matches data_loader.py (same seed, same fractions)
      so YOLO and U-Net are trained on identical tile subsets.
    - Test tiles (remaining 10%) are not included in the YOLO dataset
      to preserve a clean evaluation set.
    - Empty label files are written for tiles with no carbide pixels
      (YOLO requires label files even for negative examples).
    """
    import random

    try:
        import tifffile
        _USE_TIFFFILE = True
    except ImportError:
        _USE_TIFFFILE = False
        log.warning("tifffile not installed — using PIL for TIF reading")

    # ── Paths ─────────────────────────────────────────────────────────────────
    cloud_root  = Path(data_root) / _CLOUD_SUBDIR
    image_dir   = cloud_root / _TILE_IMAGES_SUBDIR
    label_dir   = cloud_root / _TILE_LABELS_SUBDIR
    out_dir     = Path(output_dir or (Path(data_root) / _YOLO_DATASET_DIR))

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Tile image directory not found: {image_dir}\n"
            "Run download_dataset.py first."
        )

    # ── Check if already exists ───────────────────────────────────────────────
    yaml_path = out_dir / "dataset.yaml"
    if yaml_path.exists() and not overwrite:
        log.info("YOLO dataset already exists at %s — skipping preparation.", out_dir)
        log.info("  Use --overwrite to rebuild.")
        return str(yaml_path)

    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
        log.info("Removed existing dataset: %s", out_dir)

    # ── Create directory structure ────────────────────────────────────────────
    for split in ["train", "val"]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # ── Collect and split tiles ───────────────────────────────────────────────
    image_exts = {".tif", ".tiff", ".png", ".pt", ".pth"}
    label_exts = {".png", ".tif", ".tiff", ".pt", ".pth"}

    all_images = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in image_exts
    )
    label_by_stem = {
        p.stem: p for p in label_dir.iterdir()
        if p.suffix.lower() in label_exts
    }

    if not all_images:
        raise FileNotFoundError(f"No image tiles found in {image_dir}")

    # Deterministic split matching data_loader.py
    rng     = random.Random(seed)
    indices = list(range(len(all_images)))
    rng.shuffle(indices)

    n       = len(all_images)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)

    train_idx = set(indices[:n_train])
    val_idx   = set(indices[n_train : n_train + n_val])
    # test tiles are excluded (not written to YOLO dataset)

    log.info("=" * 55)
    log.info("Preparing YOLO dataset from %d tiles", n)
    log.info("  train: %d  val: %d  test (excluded): %d",
             len(train_idx), len(val_idx), n - n_train - n_val)
    log.info("  Output: %s", out_dir)
    log.info("=" * 55)

    stats = {"train": {"images": 0, "instances": 0, "empty": 0},
             "val":   {"images": 0, "instances": 0, "empty": 0}}

    for idx, img_path in enumerate(tqdm(all_images, desc="Converting tiles")):
        # Determine split
        if idx in train_idx:
            split = "train"
        elif idx in val_idx:
            split = "val"
        else:
            continue   # skip test tiles

        stem      = img_path.stem
        lbl_path  = label_by_stem.get(stem)
        # ── Load image and convert to PNG ─────────────────────────────────────
        if img_path.suffix.lower() in {".pt", ".pth"}:
            import torch
            obj = torch.load(str(img_path), map_location="cpu", weights_only=True)
            if isinstance(obj, torch.Tensor):
                arr = obj.detach().cpu().numpy()
            elif isinstance(obj, np.ndarray):
                arr = obj
            elif isinstance(obj, dict) and "image" in obj:
                arr = obj["image"]
                if isinstance(arr, torch.Tensor):
                    arr = arr.detach().cpu().numpy()
            else:
                raise ValueError(
                    f"Unsupported .pt/.pth content for image tile: {type(obj)}"
                )
            arr = np.asarray(arr)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            elif arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            elif arr.ndim == 3:
                arr = arr.mean(axis=0)
            if arr.max() > 1:
                arr = (arr / (arr.max() + 1e-8) * 255).astype(np.uint8)
            else:
                arr = (arr * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("L")
        elif _USE_TIFFFILE and img_path.suffix.lower() in {".tif", ".tiff"}:
            import tifffile as tf
            arr = tf.imread(str(img_path))
            # Normalise to uint8
            if arr.dtype != np.uint8:
                arr = (arr / (arr.max() + 1e-8) * 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("L")
        else:
            pil_img = Image.open(img_path).convert("L")

        H, W = pil_img.height, pil_img.width

        # Save as PNG for YOLO
        dst_img = out_dir / "images" / split / f"{stem}.png"
        pil_img.save(str(dst_img))

        # ── Load mask and convert to YOLO labels ──────────────────────────────
        dst_lbl = out_dir / "labels" / split / f"{stem}.txt"

        if lbl_path and lbl_path.exists():
            if lbl_path.suffix.lower() in {".pt", ".pth"}:
                import torch
                obj = torch.load(str(lbl_path), map_location="cpu", weights_only=True)
                if isinstance(obj, torch.Tensor):
                    mask_np = obj.detach().cpu().numpy()
                elif isinstance(obj, np.ndarray):
                    mask_np = obj
                elif isinstance(obj, dict) and "mask" in obj:
                    mask_np = obj["mask"]
                    if isinstance(mask_np, torch.Tensor):
                        mask_np = mask_np.detach().cpu().numpy()
                else:
                    raise ValueError(
                        f"Unsupported .pt/.pth content for mask tile: {type(obj)}"
                    )
                mask_np = np.asarray(mask_np)
                if mask_np.ndim == 3 and mask_np.shape[0] == 1:
                    mask_np = mask_np[0]
                elif mask_np.ndim == 3 and mask_np.shape[2] == 1:
                    mask_np = mask_np[:, :, 0]
                mask_np = (mask_np > 0.5).astype(np.uint8) * 255
            else:
                mask_np = np.array(Image.open(lbl_path).convert("L"))
            yolo_lines = mask_to_yolo_polygons(mask_np, H, W)
        else:
            yolo_lines = []   # negative tile

        # Write label file (empty file = no carbides in this tile)
        dst_lbl.write_text("\n".join(yolo_lines))

        n_instances = len(yolo_lines)
        stats[split]["images"]    += 1
        stats[split]["instances"] += n_instances
        if n_instances == 0:
            stats[split]["empty"] += 1

    # ── Write dataset.yaml ────────────────────────────────────────────────────
    dataset_cfg = {
        "path" : str(out_dir.resolve()),
        "train": "images/train",
        "val"  : "images/val",
        "nc"   : 1,
        "names": ["carbide"],
    }
    with open(yaml_path, "w") as f:
        yaml.dump(dataset_cfg, f, default_flow_style=False, sort_keys=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\nDataset preparation complete:")
    for split in ["train", "val"]:
        s = stats[split]
        log.info(
            "  %-5s  images=%d  carbide_instances=%d  empty_tiles=%d",
            split, s["images"], s["instances"], s["empty"],
        )
    log.info("  Dataset YAML: %s", yaml_path)

    # Save stats JSON for logging
    with open(out_dir / "preparation_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return str(yaml_path)


# ─────────────────────────────────────────────────────────────────────────────
# YOLO fine-tuning
# ─────────────────────────────────────────────────────────────────────────────

def train_yolo(
    dataset_yaml:  str,
    weights:       str   = "models/yolo/yolov8n-seg.pt",
    save_dir:      str   = "experiments/checkpoints/yolo",
    epochs:        int   = 100,
    batch:         int   = 4,
    imgsz:         int   = 128,
    lr0:           float = 1e-4,
    seed:          int   = 42,
    device_str:    str   = "auto",
    patience:      int   = 20,
    workers:       int   = 4,
    verbose:       bool  = True,
) -> Dict:
    """
    Fine-tune YOLOv8n-seg on the carbide SEM dataset.

    Starts from the COCO-pretrained YOLOv8n-seg weights and adapts
    to single-class carbide segmentation on 128×128 tiles.

    Parameters
    ----------
    dataset_yaml : path to dataset.yaml from prepare_yolo_dataset()
    weights      : path to pretrained YOLOv8n-seg.pt weights
    save_dir     : directory for results and best weights
    epochs       : max training epochs  (default 100)
    batch        : batch size  (default 4 — small dataset)
    imgsz        : tile size  (default 128 — exact CARDE tile size)
    lr0          : initial learning rate  (default 1e-4)
    seed         : random seed
    device_str   : 'auto', 'cpu', 'cuda', '0'
    patience     : early stopping patience (epochs without improvement)
    workers      : DataLoader workers
    verbose      : print per-epoch progress

    Returns
    -------
    dict with keys:
      'best_weights'    : path to best model weights
      'results_dir'     : path to results directory
      'final_map50'     : final mAP@0.5 on validation set
      'final_map50_95'  : final mAP@0.5:0.95 on validation set

    Raises
    ------
    ImportError  if ultralytics is not installed
    FileNotFoundError  if weights or dataset.yaml not found

    Example
    -------
    >>> yaml_path = prepare_yolo_dataset("data")
    >>> results   = train_yolo(yaml_path, weights="models/yolo/yolov8n-seg.pt")
    >>> print(results['best_weights'])
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError(
            "ultralytics not installed.\n"
            "Install with: pip install ultralytics"
        )

    weights_path = Path(weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"YOLOv8 weights not found: {weights_path}\n"
            "Run: python data/download_models.py --yolo-only"
        )

    yaml_path = Path(dataset_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {yaml_path}\n"
            "Run: prepare_yolo_dataset() first."
        )

    if tuple(map(int, np.__version__.split(".")[:2])) >= (2, 0):
        log.warning(
            "Detected NumPy %s; YOLO training is tested with numpy<2.0.0. "
            "If this environment contains NumPy 2.x, downgrade with `pip install 'numpy<2'` "
            "to avoid compiled-package import errors.",
            np.__version__,
        )

    # Resolve device
    import torch
    device = device_str
    if device_str == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    elif device_str.lower().startswith("cuda") or device_str == "0":
        if not torch.cuda.is_available():
            log.warning(
                "CUDA not available — falling back to CPU for YOLO training."
            )
            device = "cpu"

    save_path = Path(save_dir).resolve()
    save_path.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("UGVF-SEM  YOLOv8n-seg Training — Stage 1")
    log.info("=" * 55)
    log.info("  Weights    : %s", weights_path)
    log.info("  Dataset    : %s", yaml_path)
    log.info("  Device     : %s", device)
    log.info("  Epochs     : %d  (patience=%d)", epochs, patience)
    log.info("  Batch/imgsz: %d / %d", batch, imgsz)
    log.info("  Save dir   : %s", save_path)

    # Disable Ray tuning callbacks to avoid NumPy 2 incompatibility in pandas
    # (Ray tries to import pandas/numexpr which fail on NumPy 2 in mixed environments)
    import sys
    import os
    os.environ["YOLO_VERBOSE"] = "False"
    
    # Prevent Ray from being imported by mocking it
    class _RayMock:
        class tune:
            pass
    if "ray" not in sys.modules:
        sys.modules["ray"] = _RayMock()
        sys.modules["ray.tune"] = _RayMock.tune

    # Load pretrained model
    model = YOLO(str(weights_path))

    # ── Register Visual QA Callback (Task T1.4) ──────────────────────────────
    qa_dir = save_path / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir = Path(dataset_yaml).parent / "images" / "val"
    val_lbl_dir = Path(dataset_yaml).parent / "labels" / "val"

    def on_fit_epoch_end(trainer):
        import cv2  # local import: cv2.imwrite is used below (NameError guard, T1.4)

        epoch = trainer.epoch + 1
        if epoch % 10 == 0 or epoch == 1 or epoch == getattr(trainer, "epochs", 100):
            ep_qa_dir = qa_dir / f"epoch_{epoch:03d}"
            ep_qa_dir.mkdir(parents=True, exist_ok=True)
            # trainer.model is the raw module (no .predict API) — run QA
            # through the public YOLO wrapper on the latest weights instead.
            w_dir = Path(getattr(trainer, "save_dir", save_path)) / "weights"
            w_path = w_dir / "last.pt"
            if not w_path.exists():
                w_path = w_dir / "best.pt"
            if not w_path.exists():
                log.warning(f"QA hook: no weights in {w_dir} — skipping epoch {epoch}")
                return
            from ultralytics import YOLO as _YOLOQA
            qa_model = _YOLOQA(str(w_path))
            val_samples = sorted(list(val_img_dir.glob("*.png")))[:5]
            for img_p in val_samples:
                try:
                    lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
                    rendered = render_qa_overlay_cv2(img_p, lbl_p, qa_model, conf=0.15)
                    if rendered is not None:
                        cv2.imwrite(str(ep_qa_dir / f"{img_p.stem}_overlay.png"), rendered)
                except Exception as e:
                    log.warning(f"QA hook plot failed on {img_p.name}: {e}")

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)



    # Train — ultralytics saves results to runs/segment/train*/
    try:
        train_results = model.train(
            data      = str(yaml_path),
            epochs    = epochs,
            batch     = batch,
            imgsz     = imgsz,
            lr0       = lr0,
            seed      = seed,
            device    = device,
            patience  = patience,
            workers   = workers,
            verbose   = verbose,
            project   = str(save_path),
            name      = "carbide_seg",
            exist_ok  = False,
            # Augmentation appropriate for SEM images
            flipud    = 0.3,        # vertical flip (SEM images have no orientation)
            fliplr    = 0.5,        # horizontal flip
            degrees   = 30.0,       # rotation
            translate = 0.1,
            scale     = 0.2,
            # Disable augmentations irrelevant for grayscale SEM
            hsv_h     = 0.0,        # no hue shift (grayscale)
            hsv_s     = 0.0,        # no saturation
            hsv_v     = 0.1,        # slight brightness only
            mosaic    = 0.5,        # mosaic augmentation
            copy_paste= 0.0,
        )
    except Exception as exc:
        msg = str(exc)
        if (
            "numpy.core.multiarray failed to import" in msg
            or "_ARRAY_API not found" in msg
            or "A module that was compiled using NumPy 1.x" in msg
        ):
            raise RuntimeError(
                "YOLO training failed due to NumPy compatibility issues. "
                "This repo is tested with numpy<2.0.0. "
                "Please install a NumPy 1.x-compatible environment, e.g. `pip install 'numpy<2'`, "
                "then reinstall ultralytics/matplotlib/pandas if necessary."
            ) from exc
        raise

    # Resolve the ACTUAL run dir deterministically: with exist_ok=False,
    # ultralytics suffixes carbide_seg, carbide_seg2, ... — the bare name is
    # not necessarily the latest run (hence "Best weights: None" with mAP>0).
    run_dirs = sorted(
        (p for p in save_path.glob("carbide_seg*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
    )
    if not run_dirs:
        raise FileNotFoundError(
            f"No carbide_seg* run dir under {save_path} — training produced nothing.")
    results_dir = run_dirs[-1]
    if len(run_dirs) > 1:
        log.warning("Multiple run dirs; using latest: %s", results_dir)
    best_weights = results_dir / "weights" / "best.pt"
    last_weights = results_dir / "weights" / "last.pt"

    # Copy best weights to a clean location
    final_weights = save_path / "yolov8n_carbide_best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, final_weights)
        log.info("Best weights saved to: %s", final_weights)
    elif last_weights.exists():
        shutil.copy2(last_weights, final_weights)
        log.warning("best.pt not found — using last.pt")
    else:
        raise FileNotFoundError(
            f"No weights in {results_dir / 'weights'} — refusing to report "
            f"metrics with best_weights=None.")

    # Extract metrics
    try:
        map50    = float(train_results.results_dict.get("metrics/mAP50(M)",   0.0))
        map50_95 = float(train_results.results_dict.get("metrics/mAP50-95(M)", 0.0))
    except Exception:
        map50, map50_95 = 0.0, 0.0

    summary = {
        "best_weights"   : str(final_weights),
        "results_dir"    : str(results_dir),
        "final_map50"    : round(map50,    4),
        "final_map50_95" : round(map50_95, 4),
        "dataset_yaml"   : str(yaml_path),
        "weights_used"   : str(weights_path),
        "epochs"         : epochs,
        "imgsz"          : imgsz,
        "batch"          : batch,
    }

    with open(save_path / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info("")
    log.info("Training complete.")
    log.info("  mAP@0.5     : %.4f", map50)
    log.info("  mAP@0.5:0.95: %.4f", map50_95)
    log.info("  Best weights: %s", final_weights)

    return summary


def render_qa_overlay_cv2(image_path: Path, label_path: Optional[Path], model, conf: float = 0.15) -> Optional[np.ndarray]:
    """
    Render high-contrast visual QA overlay:
      - Ground Truth Polygons: BRIGHT GREEN (thickness=2)
      - Predicted Bounding Boxes: BRIGHT RED (thickness=2) with confidence text
      - Predicted Segmentation Masks: Semi-transparent RED overlay

    model must be a YOLO-API-like object with .predict(source=, conf=,
    verbose=) — pass ultralytics.YOLO, never trainer.model (the raw module
    has no predict API; that silent failure is why the hook once never fired).
    """
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    H, W = img.shape[:2]

    # 1. Draw Ground Truth Polygons in BRIGHT GREEN
    if label_path and label_path.exists():
        lines = label_path.read_text().splitlines()
        for line in lines:
            parts = [float(x) for x in line.split()]
            if len(parts) > 4:
                coords = parts[1:]
                pts = np.array(
                    [[int(coords[i] * W), int(coords[i + 1] * H)] for i in range(0, len(coords), 2)],
                    np.int32,
                )
                cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

    # 2. Run YOLO prediction
    results = model.predict(source=str(image_path), conf=conf, verbose=False)
    if results and len(results) > 0:
        res = results[0]
        # Overlay predicted masks in semi-transparent RED
        if res.masks is not None and len(res.masks) > 0:
            overlay = img.copy()
            for mask_data in res.masks.data:
                mask_np = mask_data.cpu().numpy()
                mask_resized = cv2.resize(mask_np, (W, H)) > 0.5
                overlay[mask_resized] = [0, 0, 220]
            cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

        # Draw predicted boxes in BRIGHT RED
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                score = float(box.conf[0])
                cv2.rectangle(img, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 0, 255), 2)
                cv2.putText(
                    img,
                    f"{score:.2f}",
                    (xyxy[0], max(12, xyxy[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1,
                )

    return img


def dump_qa_overlays(
    weights_path: str = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt",
    val_images_dir: str = "data/yolo_dataset/images/val",
    val_labels_dir: str = "data/yolo_dataset/labels/val",
    output_dir: str = "experiments/checkpoints/yolo/qa",
    num_samples: int = 10,
    conf: float = 0.15,
):
    """
    Task T1.4: Generate qualitative visual dumps (predictive overlays) for visual QA.
    """
    import cv2
    from ultralytics import YOLO

    w_path = Path(weights_path)
    if not w_path.exists():
        log.error(f"Weights file not found: {w_path}")
        return

    val_img_dir = Path(val_images_dir)
    val_lbl_dir = Path(val_labels_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = sorted(list(val_img_dir.glob("*.png")) + list(val_img_dir.glob("*.tif")))[:num_samples]
    if not samples:
        log.warning(f"No validation samples found in {val_img_dir}")
        return

    log.info(f"Generating visual QA overlays for {len(samples)} samples using {w_path.name}...")
    model = YOLO(str(w_path))

    for img_p in samples:
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        rendered = render_qa_overlay_cv2(img_p, lbl_p, model, conf=conf)
        if rendered is not None:
            out_file = out_dir / f"{img_p.stem}_qa_overlay.png"
            cv2.imwrite(str(out_file), rendered)

    log.info(f"[OK] Saved {len(samples)} visual QA dumps to {out_dir}")



def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Prepare YOLO dataset and fine-tune YOLOv8n-seg for carbide detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root",  default="data",
                   help="Project data root directory.")
    p.add_argument("--weights",    default="models/yolo/yolov8n-seg.pt",
                   help="Path to pretrained YOLOv8n-seg.pt weights.")
    p.add_argument("--save-dir",   default="experiments/checkpoints/yolo",
                   help="Where to save training results.")
    p.add_argument("--epochs",     type=int,   default=100)
    p.add_argument("--batch",      type=int,   default=4)
    p.add_argument("--imgsz",      type=int,   default=128)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--device",     default="auto",
                   help="'auto', 'cpu', 'cuda', or device index '0'.")
    p.add_argument("--patience",   type=int,   default=20,
                   help="Early stopping patience (epochs).")
    p.add_argument("--overwrite",  action="store_true",
                   help="Overwrite existing YOLO dataset preparation.")
    p.add_argument("--prepare-only", action="store_true",
                   help="Only prepare the dataset, do not train.")
    p.add_argument("--dump-qa",     action="store_true",
                   help="Dump qualitative visual QA overlays using best weights.")
    return p


if __name__ == "__main__":
    args   = _build_parser().parse_args()

    if args.dump_qa:
        dump_qa_overlays()
    else:
        yaml_p = prepare_yolo_dataset(
            data_root  = args.data_root,
            overwrite  = args.overwrite,
        )

        if not args.prepare_only:
            train_yolo(
                dataset_yaml = yaml_p,
                weights      = args.weights,
                save_dir     = args.save_dir,
                epochs       = args.epochs,
                batch        = args.batch,
                imgsz        = args.imgsz,
                lr0          = args.lr,
                seed         = args.seed,
                device_str   = args.device,
                patience     = args.patience,
            )

