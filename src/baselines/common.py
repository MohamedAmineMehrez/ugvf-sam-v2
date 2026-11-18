"""
src/baselines/common.py
=======================
Shared utilities for UGVF-SEM baseline models.

All baselines share:
  - 2-channel input convention (SE2 + InLens)
  - 128×128 tile size
  - Binary segmentation output
  - DiceLoss + Adam optimizer with unified budget

Unified training budget (fairness):
  max_epochs  = 150
  patience    = 14
  lr          = 2e-4
  seed        = 42
  augmentation: OFF
  batch_size  = 32
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.metrics import DiceLoss, dice_score

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Unified training budget
# ─────────────────────────────────────────────────────────────────────────────

UNIFIED_SEED       = 42
UNIFIED_MAX_EPOCHS = 150
UNIFIED_PATIENCE   = 14
UNIFIED_LR         = 2e-4
UNIFIED_BATCH_SIZE = 32
UNIFIED_IN_CHANNELS = 2


@dataclass
class BaselineTrainConfig:
    """Unified training configuration for all baselines."""
    data_root:   str  = "data"
    batch_size:  int  = UNIFIED_BATCH_SIZE
    seed:        int  = UNIFIED_SEED
    in_channels: int  = UNIFIED_IN_CHANNELS
    lr:          float = UNIFIED_LR
    weight_decay: float = 1e-5
    lr_factor:   float = 0.5
    lr_patience: int  = 7
    es_patience: int  = UNIFIED_PATIENCE
    max_epochs:  int  = UNIFIED_MAX_EPOCHS
    save_dir:    str  = "experiments/baselines/checkpoints"
    device:      str  = "auto"

    def get_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


# ─────────────────────────────────────────────────────────────────────────────
# Unified training loop (reused by Attention U-Net, DeepLabV3+)
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline(
    model:           nn.Module,
    train_loader:    DataLoader,
    val_loader:      DataLoader,
    config:          BaselineTrainConfig,
    model_name:      str  = "baseline",
    criterion:       Optional[nn.Module] = None,
) -> Dict:
    """
    Train a baseline model with the unified budget.

    Returns dict with training history and best checkpoint path.
    """
    device = config.get_device()
    model = model.to(device)

    if criterion is None:
        criterion = DiceLoss(apply_sigmoid=True)

    optimizer = Adam(model.parameters(), lr=config.lr,
                     weight_decay=config.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=config.lr_factor,
        patience=config.lr_patience, min_lr=1e-7,
    )

    save_dir = Path(config.save_dir) / model_name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best_model.pt"

    # Seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    best_val_dice = 0.0
    patience_counter = 0
    train_history = []
    val_history = []

    t0 = time.time()

    for epoch in range(config.max_epochs):
        # ── Train ──
        model.train()
        epoch_loss = 0.0
        epoch_dice = 0.0
        n_batches = 0
        for images, masks, _ in train_loader:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                d = dice_score(probs.cpu().numpy(), masks.cpu().numpy(), threshold=0.5)
            epoch_loss += loss.item()
            epoch_dice += d
            n_batches += 1

        train_loss = epoch_loss / max(n_batches, 1)
        train_dice = epoch_dice / max(n_batches, 1)

        # ── Validate ──
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        n_val = 0
        with torch.no_grad():
            for images, masks, _ in val_loader:
                images = images.to(device, non_blocking=True)
                masks  = masks.to(device, non_blocking=True)
                logits = model(images)
                loss = criterion(logits, masks)
                probs = torch.sigmoid(logits)
                d = dice_score(probs.cpu().numpy(), masks.cpu().numpy(), threshold=0.5)
                val_loss += loss.item()
                val_dice += d
                n_val += 1

        val_loss /= max(n_val, 1)
        val_dice /= max(n_val, 1)

        scheduler.step(val_dice)
        current_lr = optimizer.param_groups[0]["lr"]

        train_history.append({"epoch": epoch + 1, "loss": train_loss, "dice": train_dice})
        val_history.append({"epoch": epoch + 1, "loss": val_loss, "dice": val_dice})

        log.info(
            f"[{model_name}] Epoch {epoch+1}/{config.max_epochs}  "
            f"train_loss={train_loss:.4f} train_dice={train_dice:.4f}  "
            f"val_loss={val_loss:.4f} val_dice={val_dice:.4f}  lr={current_lr:.2e}"
        )

        # Early stopping
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_dice": val_dice,
                "config": config.__dict__,
            }, best_path)
        else:
            patience_counter += 1
            if patience_counter >= config.es_patience:
                log.info(f"[{model_name}] Early stopping at epoch {epoch+1}")
                break

    wall_clock = time.time() - t0

    # Load best checkpoint
    ckpt = torch.load(str(best_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = {
        "model_name": model_name,
        "best_val_dice": best_val_dice,
        "best_epoch": ckpt["epoch"],
        "total_epochs": len(train_history),
        "wall_clock_s": wall_clock,
        "n_params": n_params,
        "checkpoint_path": str(best_path),
        "train_history": train_history,
        "val_history": val_history,
    }

    # Save summary
    import json
    summary_path = save_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    log.info(
        f"[{model_name}] Done: best_val_dice={best_val_dice:.4f} "
        f"epochs={len(train_history)} wall_clock={wall_clock:.1f}s "
        f"params={n_params:,}"
    )

    return summary
