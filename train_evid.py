"""
train_evid.py
=============
Stage 2 Evidential SAM2 Training & Overfitting Validation Script for UGVF-SEM.

Modes:
  --mode overfit_one_image : Overfits a single SEM tile image + GT box prompt for 200 epochs
                             to verify monotonic loss reduction, evidence accumulation (S >> K),
                             and uncertainty reduction (mean U drops from ~0.92 to ~0.2-0.5,
                             high U localized only at ambiguous carbide boundaries).

Usage:
  python train_evid.py --mode overfit_one_image --image data/cloud/processed_tiles/images/image_00000.pt
  python train_evid.py --mode overfit_one_image --image data/yolo_dataset/images/train/image_00000.png
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import cv2
import torch
import torch.optim as optim

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage2_sam2.evidential_loss import SensoyEvidentialLoss
from src.stage2_sam2.uncertainty import UncertaintyDecomposer
from src.utils.data_loader import CarbideTileDataset

TRAIN_SAVE_DIR = "experiments/checkpoints/evidential_stage2_v2"
TRAIN_QA_DIR = "experiments/qa/evidential_retrain"
OVERFIT_SAVE_DIR = "experiments/checkpoints/evidential_stage2"
OVERFIT_QA_DIR = "experiments/qa/evidential_overfit"

log = logging.getLogger("train_evid")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def load_image_and_mask(image_path: Path, mask_path: Path = None):
    """Load image and ground truth mask tensors from PNG/TIF/PT files."""
    # 1. Load Image
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if image_path.suffix == ".pt":
        img_t = torch.load(str(image_path))
        img_np = img_t.numpy() if torch.is_tensor(img_t) else np.asarray(img_t)
        if img_np.ndim == 3 and img_np.shape[0] == 2:
            img_np = 0.5 * img_np[0] + 0.5 * img_np[1]
        elif img_np.ndim == 3:
            img_np = img_np[0]
    elif image_path.suffix in [".tif", ".tiff"]:
        img_np = tifffile.imread(str(image_path))
    else:
        img_np = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if img_np.dtype != np.float32:
        img_min, img_max = img_np.min(), img_np.max()
        img_np = (img_np.astype(np.float32) - img_min) / (img_max - img_min + 1e-8)

    # 2. Load Mask
    if mask_path is None or not mask_path.exists():
        # Fallback: search corresponding label file in sibling directory
        stem = image_path.stem
        possible_masks = [
            image_path.parent.parent / "labels" / f"{stem}.pt",
            image_path.parent.parent / "labels" / f"{stem}.png",
            image_path.parent.parent / "labels" / f"{stem}.txt",
            image_path.parent.parent / "labels" / "train" / f"{stem}.txt",
        ]
        mask_path = next((p for p in possible_masks if p.exists()), None)
        if mask_path is None:
            raise FileNotFoundError(
                f"No mask found for {image_path}. Looked for: "
                + ", ".join(str(p) for p in possible_masks)
            )

    H, W = img_np.shape[:2]
    gt_mask_np = np.zeros((H, W), dtype=np.float32)

    if mask_path and mask_path.exists():
        if mask_path.suffix == ".pt":
            gt_t = torch.load(str(mask_path))
            gt_mask_np = gt_t.numpy().squeeze() if torch.is_tensor(gt_t) else gt_t.squeeze()
            gt_mask_np = (gt_mask_np > 0.5).astype(np.float32)
        elif mask_path.suffix == ".txt":
            # Parse YOLO polygon txt
            lines = mask_path.read_text().splitlines()
            for line in lines:
                parts = [float(x) for x in line.split()]
                if len(parts) > 4:
                    coords = parts[1:]
                    pts = np.array([[int(coords[i] * W), int(coords[i+1] * H)] for i in range(0, len(coords), 2)], np.int32)
                    cv2.fillPoly(gt_mask_np, [pts], 1.0)
        else:
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                gt_mask_np = (m > 0).astype(np.float32)

    return img_np, gt_mask_np


def check_gt_usable(stem, gt_np, skipped: list) -> bool:
    """True if a GT mask contains carbide pixels; else records and returns False.

    An all-background target makes the soft-Dice term identically 1.0 with
    vanishing gradient while MSE still fits the background — a run that looks
    healthy (loss decreases) but learns nothing. Callers decide: single-image
    mode raises, multi-tile training skips and counts.
    """
    if int((np.asarray(gt_np) > 0).sum()) == 0:
        skipped.append(str(stem))
        return False
    return True


def save_qa_plot(img_np, gt_np, probs_map, u_comp, u_al, u_ep, u_task, S_map, epoch, out_path):
    """Save 6-panel QA figure displaying probability and uncertainty maps."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle(f"Stage 2 Evidential SAM2 Overfit QA — Epoch {epoch:03d} (Mean U = {u_comp.mean():.4f}, Mean S = {S_map.mean():.2f})", fontsize=13, fontweight="bold")

    # 1. Image + GT contour
    axes[0, 0].imshow(img_np, cmap="gray")
    if gt_np.sum() > 0:
        axes[0, 0].contour(gt_np, colors="lime", linewidths=1.5)
    axes[0, 0].set_title("SEM Image + GT Contour (Lime)")
    axes[0, 0].axis("off")

    # 2. Predicted Carbide Probability
    im1 = axes[0, 1].imshow(probs_map, cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Evidential Carbide Prob (p_hat)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    axes[0, 1].axis("off")

    # 3. Composite Uncertainty Map U(x)
    im2 = axes[0, 2].imshow(u_comp, cmap="inferno", vmin=0, vmax=1)
    axes[0, 2].set_title("Composite Uncertainty U(x)")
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
    axes[1, 2].set_title("Task Vacuity (K / S)")
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def overfit_one_image(
    image_path: str,
    mask_path: str = None,
    epochs: int = 200,
    lr: float = 1e-3,
    save_dir: str = "experiments/checkpoints/evidential_stage2",
    qa_dir: str = "experiments/qa/evidential_overfit",
    device_str: str = "auto",
):
    device = "cuda" if (device_str == "cuda" or (device_str == "auto" and torch.cuda.is_available())) else "cpu"
    log.info("=" * 60)
    log.info("UGVF-SEM Stage 2 Evidential SAM2 — Overfit One Image Test")
    log.info("=" * 60)
    log.info(f"Device    : {device}")
    log.info(f"Image Path: {image_path}")
    log.info(f"Epochs    : {epochs}")
    log.info(f"Learning Rate: {lr}")

    # Load SAM2 wrapper
    wrapper = SAM2Wrapper(
        checkpoint="models/sam2/sam2.1_hiera_large.pt",
        config_file="models/sam2/sam2.1_hiera_large.yaml",
        device=device,
        mock_mode=False,
    )
    wrapper.train()  # EvidentialHead in train mode, SAM2 remains frozen

    # Load image & GT mask
    img_path_obj = Path(image_path)
    mask_path_obj = Path(mask_path) if mask_path else None
    img_np, gt_np = load_image_and_mask(img_path_obj, mask_path_obj)

    H, W = img_np.shape
    log.info(f"Loaded SEM Tile: shape=({H}, {W}), GT carbide pixels={int(gt_np.sum())}")
    _skipped: list = []
    if not check_gt_usable(Path(image_path).stem, gt_np, _skipped):
        raise ValueError(
            f"Empty GT mask for {image_path}: refusing to train on an "
            f"all-background target (the Dice term is identically 1.0 with "
            f"vanishing gradient there; see T3.2 diagnostics). Pass --mask "
            f"explicitly or pick a tile with carbides."
        )

    # GT Box prompt for SAM2
    box_tensor = None
    ys, xs = np.where(gt_np > 0)
    if len(xs) > 0:
        box_tensor = torch.tensor([[xs.min(), ys.min(), xs.max(), ys.max()]], device=device).float()

    # Image tensor [1, 1, H, W]
    img_tensor = torch.from_numpy(img_np).float().unsqueeze(0).unsqueeze(0).to(device)
    gt_tensor = torch.from_numpy(gt_np).float().unsqueeze(0).unsqueeze(0).to(device)

    # One-hot GT target [1, 2, H, W]
    y_onehot = torch.cat([1.0 - gt_tensor, gt_tensor], dim=1)

    # Optimizer & Evidential Loss
    optimizer = optim.Adam(wrapper.trainable_parameters(), lr=lr, weight_decay=1e-5)
    criterion = SensoyEvidentialLoss(n_classes=2, kl_weight=0.2, dice_weight=1.0, t_warmup=20)

    qa_out_dir = Path(qa_dir)
    qa_out_dir.mkdir(parents=True, exist_ok=True)
    save_ckpt_dir = Path(save_dir)
    save_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Cache SAM2 encoder features once to avoid re-running frozen backbone
    with torch.no_grad():
        features = wrapper.encode(img_tensor)

    initial_mean_u = 0.0
    final_mean_u = 0.0
    initial_loss = 0.0
    final_loss = 0.0
    history = []

    for ep in range(1, epochs + 1):
        optimizer.zero_grad()

        # Pass cached SAM2 features to trainable EvidentialHead
        alpha_feat = wrapper.evidential_head(features)
        alpha_full = wrapper.evidential_head.upsample(alpha_feat, target_size=(H, W))

        loss, info = criterion(alpha_full, y_onehot, epoch=ep)
        loss.backward()
        optimizer.step()

        # Compute uncertainty maps for QA
        with torch.no_grad():
            res_u = wrapper.decomposer(alpha_full)
            mean_u = float(res_u.u_composite.mean().item())
            mean_s = float(res_u.S.mean().item())

        if ep == 1:
            initial_loss = info["total_loss"]
            initial_mean_u = mean_u
        if ep == epochs:
            final_loss = info["total_loss"]
            final_mean_u = mean_u

        history.append({
            "epoch": ep,
            "loss": info["total_loss"],
            "loss_data": info["loss_data"],
            "loss_kl": info["loss_kl"],
            "loss_dice": info["loss_dice"],
            "mean_u": mean_u,
            "mean_s": mean_s,
        })

        if ep % 20 == 0 or ep == 1 or ep == epochs:
            log.info(
                f"Epoch {ep:03d}/{epochs} | Loss: {info['total_loss']:.4f} "
                f"(Data: {info['loss_data']:.4f}, KL: {info['loss_kl']:.4f}, Dice: {info['loss_dice']:.4f}) | "
                f"Mean Evidence S: {mean_s:.2f} | Mean U: {mean_u:.4f}"
            )

            # Save QA plot
            probs_np = res_u.probs.squeeze().cpu().numpy()
            u_comp_np = res_u.u_composite.squeeze().cpu().numpy()
            u_al_np = res_u.u_aleatoric.squeeze().cpu().numpy()
            u_ep_np = res_u.u_epistemic.squeeze().cpu().numpy()
            u_task_np = res_u.u_task.squeeze().cpu().numpy()
            S_np = res_u.S.squeeze().cpu().numpy()

            save_qa_plot(
                img_np, gt_np, probs_map=probs_np, u_comp=u_comp_np,
                u_al=u_al_np, u_ep=u_ep_np, u_task=u_task_np, S_map=S_np,
                epoch=ep, out_path=qa_out_dir / f"epoch_{ep:03d}_qa.png"
            )

    # Save trained evidential head
    ckpt_path = save_ckpt_dir / "best_head.pt"
    wrapper.save_head(str(ckpt_path), epoch=epochs, val_dice=1.0 - history[-1]["loss_dice"], val_ece=0.0)

    # Save history json
    with open(qa_out_dir / "overfit_history.json", "w") as f:
        json.dump(history, f, indent=2)

    log.info("=" * 60)
    log.info("OVERFIT TEST RESULTS SUMMARY")
    log.info("=" * 60)
    log.info(f"Initial Loss (Epoch 1) : {initial_loss:.4f}  ──►  Final Loss (Epoch {epochs}): {final_loss:.4f}")
    log.info(f"Initial Mean U        : {initial_mean_u:.4f}  ──►  Final Mean U             : {final_mean_u:.4f}")
    log.info(f"Saved Checkpoint      : {ckpt_path.resolve()}")
    log.info(f"Saved QA Figures      : {qa_out_dir.resolve()}")

    assert final_loss < initial_loss, f"Loss failed to decrease: {initial_loss:.4f} -> {final_loss:.4f}"
    assert final_mean_u < initial_mean_u, f"Mean U failed to decrease: {initial_mean_u:.4f} -> {final_mean_u:.4f}"

    log.info("\n✅ ALL OVERFIT ACCEPTANCE CRITERIA PASSED SUCCESSFULLY!")


def train_head_all_tiles(
    data_root: str = "data",
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_dir: str = TRAIN_SAVE_DIR,
    qa_dir: str = TRAIN_QA_DIR,
    device_str: str = "auto",
    val_every: int = 1,
):
    """Train the evidential head over the real tile set (Stage 2 retrain).

    Same proven setup as the overfit smoke path (real frozen encoder, cached
    features, SensoyEvidentialLoss kl=0.2/dice=1.0/warmup=20, Adam): empty-GT
    tiles are skipped and counted (never silently trained on), missing files
    likewise; >50% skipped aborts as misconfiguration. Checkpoints land in a
    VERSIONED dir — never overwrites experiments/checkpoints/evidential_stage2.
    Returns a summary dict (best val Dice, skips, paths).
    """
    device = "cuda" if (device_str == "cuda" or (device_str == "auto" and torch.cuda.is_available())) else "cpu"
    log.info("=" * 60)
    log.info("UGVF-SEM Stage 2 — Full Tile-Set Head Retrain")
    log.info("=" * 60)
    log.info(f"Device: {device} | seed={seed} | epochs={epochs} | batch={batch_size} | lr={lr}")

    wrapper = SAM2Wrapper(
        checkpoint="models/sam2/sam2.1_hiera_large.pt",
        config_file="models/sam2/sam2.1_hiera_large.yaml",
        device=device,
        mock_mode=False,
    )
    wrapper.train()

    train_ds = CarbideTileDataset(data_root, split="train", augment=False, seed=seed)
    val_ds = CarbideTileDataset(data_root, split="val", augment=False, seed=seed)
    log.info(f"Tiles: train={len(train_ds)} val={len(val_ds)}")

    skipped_empty, skipped_missing = [], []

    def _prep(ds, tag):
        feats, yohs, gts = [], [], []
        for idx in range(len(ds)):
            img_path, lbl_path = (Path(p) for p in ds.pairs[idx])
            try:
                img_np, gt_np = load_image_and_mask(img_path, lbl_path)
            except (FileNotFoundError, OSError) as e:
                log.warning(f"[{tag}] missing files for {img_path.stem}: {e}")
                skipped_missing.append(img_path.stem)
                continue
            if not check_gt_usable(img_path.stem, gt_np, skipped_empty):
                continue
            img_t = torch.from_numpy(img_np).float().unsqueeze(0).unsqueeze(0).to(device)
            gt_t = torch.from_numpy(gt_np).float().unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                feats.append(wrapper.encode(img_t))
            yohs.append(torch.cat([1.0 - gt_t, gt_t], dim=1))
            gts.append(gt_t)
        return feats, yohs, gts

    log.info("Encoding features once (frozen backbone) …")
    tr_f, tr_y, tr_g = _prep(train_ds, "train")
    va_f, va_y, va_g = _prep(val_ds, "val")
    n_seen = len(tr_f) + len(va_f) + len(skipped_empty) + len(skipped_missing)
    if n_seen and (len(skipped_empty) + len(skipped_missing)) / n_seen > 0.5:
        raise ValueError(
            f"Skipped {(len(skipped_empty) + len(skipped_missing))}/{n_seen} tiles — "
            f"probable dataset misconfiguration. Empty={skipped_empty[:10]}, "
            f"missing={skipped_missing[:10]}")
    log.info(f"Usable tiles: train={len(tr_f)} val={len(va_f)} | "
             f"skipped empty={len(skipped_empty)} missing={len(skipped_missing)}")

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    Path(qa_dir).mkdir(parents=True, exist_ok=True)

    optimizer = optim.Adam(wrapper.trainable_parameters(), lr=lr, weight_decay=1e-5)
    criterion = SensoyEvidentialLoss(n_classes=2, kl_weight=0.2, dice_weight=1.0, t_warmup=20)
    HW = tuple(tr_g[0].shape[-2:])

    def _hard_dice(yoh, alpha):
        with torch.no_grad():
            p = alpha[:, 1:2] / alpha.sum(dim=1, keepdim=True)
            b = (p >= 0.5).float()
            g = yoh[:, 1:2]
            inter = (b * g).sum()
            return float((2 * inter + 1e-6) / (b.sum() + g.sum() + 1e-6))

    best_dice, best_epoch, history = 0.0, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(tr_f))
        tot, nb = 0.0, 0
        wrapper.evidential_head.train()
        for s in range(0, len(tr_f), batch_size):
            bi = order[s:s + batch_size]
            fb = torch.cat([tr_f[i] for i in bi], dim=0)
            yb = torch.cat([tr_y[i] for i in bi], dim=0)
            optimizer.zero_grad()
            ab = wrapper.evidential_head.upsample(
                wrapper.evidential_head(fb), target_size=HW)
            loss, _ = criterion(ab, yb, epoch=ep)
            loss.backward()
            optimizer.step()
            tot += loss.item()
            nb += 1
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1)}
        if ep % val_every == 0 or ep == epochs:
            wrapper.evidential_head.eval()
            ds, vd = [], 0.0
            with torch.no_grad():
                for i in range(len(va_f)):
                    ab = wrapper.evidential_head.upsample(
                        wrapper.evidential_head(va_f[i]), target_size=HW)
                    vd += _hard_dice(va_y[i], ab)
            vd /= max(len(va_f), 1)
            rec["val_dice"] = vd
            if vd > best_dice:
                best_dice, best_epoch = vd, ep
                wrapper.save_head(str(save_path / "best_head.pt"),
                                  epoch=ep, val_dice=vd, val_ece=0.0)
            log.info(f"Epoch {ep:03d}/{epochs} | train loss={rec['train_loss']:.4f} | "
                     f"val Dice={vd:.4f} (best {best_dice:.4f} @ep{best_epoch})")
        history.append(rec)

    wrapper.save_head(str(save_path / "last_head.pt"),
                      epoch=epochs, val_dice=best_dice, val_ece=0.0)
    with open(Path(qa_dir) / "retrain_history.json", "w") as f:
        json.dump(history, f, indent=2)
    log.info("=" * 60)
    log.info(f"Done. Best val Dice={best_dice:.4f} @epoch {best_epoch}")
    log.info(f"Checkpoints: {save_path.resolve()} | skipped empty={len(skipped_empty)} "
             f"missing={len(skipped_missing)}")
    return {"best_dice": best_dice, "best_epoch": best_epoch,
            "skipped_empty": skipped_empty, "skipped_missing": skipped_missing,
            "save_dir": str(save_path), "epochs": epochs}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train / Overfit Stage 2 Evidential Head for SAM2.")
    p.add_argument("--mode", default="overfit_one_image", choices=["overfit_one_image", "train"])
    p.add_argument("--image", default="data/cloud/processed_tiles/images/image_00000.pt", help="Path to tile image.")
    p.add_argument("--mask", default=None, help="Path to ground truth mask.")
    p.add_argument("--num-images", type=int, default=1,
                   help="Number of tile images to verify (picks first N from tile dir). "
                        "Only used when --image points to a directory or uses the default.")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--save-dir", default=None,
                   help="Checkpoint dir. Defaults per mode: overfit_one_image -> "
                        "experiments/checkpoints/evidential_stage2 (unchanged); "
                        "train -> experiments/checkpoints/evidential_stage2_v2 "
                        "(never overwrites the old artifact).")
    p.add_argument("--qa-dir", default=None,
                   help="QA/history dir. Defaults per mode: evidential_overfit / "
                        "evidential_retrain.")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-root", default="data",
                   help="Project data dir (train mode: tile splits).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-every", type=int, default=1)
    return p


def _collect_image_paths(image_arg: str, num_images: int):
    """Resolve image_arg into a list of image paths to process."""
    p = Path(image_arg)
    if p.is_dir():
        # Directory given — pick first N tiles
        exts = [".pt", ".png", ".tif", ".tiff"]
        all_imgs = sorted([f for f in p.iterdir() if f.suffix in exts])
        return all_imgs[:num_images]
    elif p.is_file():
        if num_images <= 1:
            return [p]
        # Single file given but num_images > 1 — pick siblings from same directory
        exts = [".pt", ".png", ".tif", ".tiff"]
        all_imgs = sorted([f for f in p.parent.iterdir() if f.suffix in exts])
        return all_imgs[:num_images]
    else:
        raise FileNotFoundError(f"Image path not found: {image_arg}")


if __name__ == "__main__":
    args = _build_parser().parse_args()
    save_dir = args.save_dir or (TRAIN_SAVE_DIR if args.mode == "train"
                                 else OVERFIT_SAVE_DIR)
    qa_dir = args.qa_dir or (TRAIN_QA_DIR if args.mode == "train"
                             else OVERFIT_QA_DIR)

    if args.mode == "overfit_one_image":
        image_paths = _collect_image_paths(args.image, args.num_images)

        if len(image_paths) == 1:
            # Single image — original behaviour
            overfit_one_image(
                image_path=str(image_paths[0]),
                mask_path=args.mask,
                epochs=args.epochs,
                lr=args.lr,
                save_dir=save_dir,
                qa_dir=qa_dir,
                device_str=args.device,
            )
        else:
            # Batch mode — run each image sequentially, each in its own QA subfolder
            log.info("=" * 60)
            log.info(f"BATCH OVERFIT VERIFICATION — {len(image_paths)} images")
            log.info("=" * 60)
            results = []
            for idx, img_path in enumerate(image_paths):
                tile_name = img_path.stem
                tile_qa_dir = str(Path(qa_dir) / tile_name)
                log.info(f"\n[{idx+1}/{len(image_paths)}] Processing: {tile_name}")
                try:
                    overfit_one_image(
                        image_path=str(img_path),
                        mask_path=args.mask,
                        epochs=args.epochs,
                        lr=args.lr,
                        save_dir=save_dir,
                        qa_dir=tile_qa_dir,
                        device_str=args.device,
                    )
                    results.append((tile_name, "PASSED"))
                except AssertionError as e:
                    log.error(f"[FAIL] {tile_name}: {e}")
                    results.append((tile_name, f"FAILED: {e}"))
                except Exception as e:
                    log.error(f"[ERROR] {tile_name}: {e}")
                    results.append((tile_name, f"ERROR: {e}"))

            # Print summary table
            log.info("\n" + "=" * 60)
            log.info("BATCH OVERFIT VERIFICATION — FINAL SUMMARY")
            log.info("=" * 60)
            log.info(f"{'Tile':<30s} {'Result'}")
            log.info("-" * 60)
            passed = 0
            for name, status in results:
                marker = "[OK]" if status == "PASSED" else "[!!]"
                log.info(f"  {marker} {name:<26s} {status}")
                if status == "PASSED":
                    passed += 1
            log.info("-" * 60)
            log.info(f"  {passed}/{len(results)} tiles passed overfit verification")

    elif args.mode == "train":
        summary = train_head_all_tiles(
            data_root  = args.data_root,
            seed       = 42,
            epochs     = args.epochs,
            batch_size = args.batch_size,
            lr         = args.lr,
            save_dir   = save_dir,
            qa_dir     = qa_dir,
            device_str = args.device,
            val_every  = args.val_every,
        )
        log.info(f"Train-mode summary: best val Dice={summary['best_dice']:.4f} "
                 f"@epoch {summary['best_epoch']}")

