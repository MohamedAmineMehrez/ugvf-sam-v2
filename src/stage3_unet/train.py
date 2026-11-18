"""
src/stage3_unet/train.py
========================
Training loop for the UGVF-SEM U-Net baseline (Ablation A1).

Reproduces the CARDE training protocol (Haupt et al., 2025):
  - Loss          : Dice loss  (handles 23:1 class imbalance)
  - Optimiser     : Adam,  lr=2e-4,  weight_decay=1e-5
  - LR schedule   : ReduceLROnPlateau  factor=0.5, patience=7
  - Early stopping: patience=14 epochs  (val Dice)
  - Batch size    : 32
  - Tile size     : 128×128
  - Training set  : 1536 tiles  (80% of 1920)
  - Val set       :  192 tiles  (10%)

Additionally supports:
  - BCEDiceLoss  (α·BCE + (1−α)·Dice) — optional
  - TensorBoard logging
  - Checkpoint saving  (best val Dice)
  - Resume from checkpoint

Usage
-----
    # From command line
    python src/stage3_unet/train.py \\
        --data-root data \\
        --save-dir  experiments/checkpoints/unet \\
        --epochs    200 \\
        --batch-size 32

    # From Python
    from src.stage3_unet.train import train_unet
    results = train_unet(data_root="data", save_dir="experiments/checkpoints/unet")
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None

# Project imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root

from src.stage3_unet.model import UNet, load_carde_weights
from src.stage3_unet.curriculum import (
    CurriculumScheduler,
    rank_easy_to_hard,
)
from src.utils.memory_bank import (
    UncertaintyReservoirBank,
    mix_batch_with_replay,
)
from src.utils.data_loader import get_tile_loaders, inference_2ch_from_merged
from src.utils import data_loader as _dl  # _load_label reuse for empty-tile filter
from src.utils.metrics import (
    DiceLoss,
    BCEDiceLoss,
    MetricTracker,
    dice_score,
)

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Training configuration dataclass
# ─────────────────────────────────────────────────────────────────────────────

class TrainingConfig:
    """
    All hyperparameters in one place.
    Matches CARDE defaults exactly for the baseline run.
    Override any field for ablation studies.
    """
    # Data
    data_root:   str   = "data"
    batch_size:  int   = 32
    num_workers: int   = 4
    seed:        int   = 42
    in_channels: int   = 2

    # Model
    features:            list  = None      # None → [64,128,256,512] (CARDE)
    bottleneck_dropout:  float = 0.0       # 0 = deterministic

    # Optimiser
    lr:           float = 2e-4
    weight_decay: float = 1e-5

    # LR scheduler
    lr_factor:    float = 0.5
    lr_patience:  int   = 7
    lr_min:       float = 1e-7

    # Early stopping
    es_patience:  int   = 14

    # Training length
    max_epochs:   int   = 200

    # Loss function  ('dice' or 'bce_dice')
    loss_fn:      str   = "dice"
    bce_alpha:    float = 0.5      # weight for BCE in bce_dice

    # Checkpointing
    save_dir:     str   = "experiments/checkpoints/unet"
    log_dir:      str   = "experiments/logs/unet"

    # Resume
    resume_from:  Optional[str] = None

    def __init__(self, **kwargs):
        self.features = [64, 128, 256, 512]
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                raise ValueError(f"Unknown config key: {k}")

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ─────────────────────────────────────────────────────────────────────────────
# One epoch helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_epoch(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    optimiser: Optional[torch.optim.Optimizer],
    device:    torch.device,
    is_train:  bool,
) -> Tuple[float, float]:
    """
    Run one full epoch (train or validation).

    Parameters
    ----------
    model      : U-Net
    loader     : DataLoader yielding (image, mask, meta) batches
    criterion  : loss function (DiceLoss or BCEDiceLoss)
    optimiser  : Adam optimiser (None during validation)
    device     : torch device
    is_train   : True for gradient update, False for validation

    Returns
    -------
    (mean_loss, mean_dice)  — averaged over all batches
    """
    model.train(is_train)
    total_loss = 0.0
    total_dice = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for images, masks, _ in loader:
            images = images.to(device, non_blocking=True)  # [B,1,128,128]
            masks  = masks.to(device, non_blocking=True)   # [B,1,128,128]

            logits = model(images)
            loss   = criterion(logits, masks)

            if is_train:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

            # Metrics
            with torch.no_grad():
                probs     = torch.sigmoid(logits)
                batch_dice = dice_score(
                    probs.cpu().numpy(),
                    masks.cpu().numpy(),
                    threshold=0.5,
                )

            total_loss += loss.item()
            total_dice += batch_dice
            n_batches  += 1

    return total_loss / max(n_batches, 1), total_dice / max(n_batches, 1)


# ─────────────────────────────────────────────────────────────────────────────
# T3.3 opt-in epoch: curriculum subset + memory-bank replay (off by default)
# ─────────────────────────────────────────────────────────────────────────────

def _run_epoch_with_hooks(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer,
    device:    torch.device,
    bank:      Optional[UncertaintyReservoirBank] = None,
    n_replay:  int = 0,
    replay_strategy: str = "uniform",
    feed_bank: bool = True,
    sample_uncertainties=None,
) -> Tuple[float, float]:
    """Train one epoch, mixing bank replay into each batch (T3.3 hook).

    Each incoming batch is concatenated with up to ``n_replay`` replayed
    bank samples (no-op when the bank is empty/disabled), then a gradient
    step is taken.  Afterwards the *incoming* (non-replay) samples are
    offered to the bank.  Their uncertainty is ``sample_uncertainties[pos]``
    — static per-tile evidential U aligned to underlying-dataset positions
    via ``meta["idx"]`` — when provided (full-scale T3.3, D7); otherwise a
    per-sample loss proxy is used (standalone-trainer fallback, D5).
    Samples are stored as detached CPU clones so the bank never pins GPU
    memory.  ``sample_uncertainties=None`` preserves the exact D5 behaviour.
    """
    import torch.nn.functional as F

    model.train(True)
    total_loss = 0.0
    total_dice = 0.0
    n_batches  = 0

    pos_w = getattr(criterion, "pos_weight", None)
    if isinstance(criterion, BCEDiceLoss):
        pos_w = criterion.pos_weight

    for images, masks, meta in loader:
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)
        n_incoming = images.shape[0]

        if bank is not None and n_replay > 0 and len(bank) > 0:
            images, masks, _ = mix_batch_with_replay(
                images, masks, bank, n_replay=n_replay,
                strategy=replay_strategy)

        logits = model(images)
        loss   = criterion(logits, masks)

        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        if bank is not None and feed_bank:
            static_u = None
            if sample_uncertainties is not None:
                try:
                    pos = meta["idx"]
                    if torch.is_tensor(pos):
                        pos = pos.tolist()
                    static_u = [float(sample_uncertainties[int(p)])
                                for p in pos]
                except (KeyError, TypeError, IndexError, ValueError):
                    static_u = None
            if static_u is not None and len(static_u) >= n_incoming:
                # Static cached evidential U (full-scale T3.3, D7): feed only
                # the incoming rows (replay rows are appended after them).
                for b in range(n_incoming):
                    bank.add(
                        {"image": images[b].detach().cpu().clone(),
                         "mask": masks[b].detach().cpu().clone()},
                        static_u[b],
                    )
                per_sample = None
            else:
                # Per-sample loss proxy (D5 fallback).
                with torch.no_grad():
                    px = F.binary_cross_entropy_with_logits(
                        logits.detach(),
                        (masks.detach() > 0.5).float(),
                        pos_weight=pos_w.to(logits.device)
                        if pos_w is not None else None,
                        reduction="none",
                    )
                    per_sample = px.view(px.shape[0], -1).mean(dim=1)
            if per_sample is not None:
                for b in range(px.shape[0]):
                    bank.add(
                        {"image": images[b].detach().cpu().clone(),
                         "mask": masks[b].detach().cpu().clone()},
                        float(per_sample[b].item()),
                    )

        with torch.no_grad():
            probs     = torch.sigmoid(logits)
            batch_dice = dice_score(
                probs.cpu().numpy(),
                masks.cpu().numpy(),
                threshold=0.5,
            )

        total_loss += loss.item()
        total_dice += batch_dice
        n_batches  += 1

    return total_loss / max(n_batches, 1), total_dice / max(n_batches, 1)


def _build_epoch_loader(train_dataset, epoch_positions: np.ndarray,
                        batch_size: int, num_workers: int,
                        pin_memory: bool, merged_input: bool):
    """DataLoader over one curriculum epoch-subset (T3.3 hook).

    ``epoch_positions`` are positions into ``train_dataset`` (the unwrapped
    underlying train dataset, i.e. ``_MergedInputLoader.dataset`` in merged
    mode, else the train loader's dataset).
    """
    import numpy as _np
    import os as _os
    from torch.utils.data import DataLoader as _DL, Subset as _Subset

    _w = 0 if _os.name == "nt" else num_workers
    sub = _Subset(train_dataset, [int(i) for i in _np.asarray(epoch_positions)])
    dl = _DL(sub, batch_size=batch_size, shuffle=True, num_workers=_w,
             pin_memory=pin_memory,
             drop_last=(len(sub) > batch_size))
    if merged_input:
        return _MergedInputLoader(dl)
    return dl


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

class _MergedInputLoader:
    """Inference-parity adapter: 1ch merged tiles -> canonical z-dup 2ch.

    Applies inference_2ch_from_merged per batch so training sees EXACTLY the
    deployment preprocessing. Exposes .dataset for compatibility.
    """
    def __init__(self, loader):
        self.loader = loader
        self.dataset = loader.dataset

    def __iter__(self):
        for images, masks, meta in self.loader:
            yield inference_2ch_from_merged(images), masks, meta

    def __len__(self):
        return len(self.loader)


def _filter_empty_tiles(dataset):
    """Return (Subset, n_dropped): drop all-background tiles (train only).

    Pure-background tiles carry no minority-class Dice gradient; dropping
    them mirrors YOLO sparse-object practice (roadmap T1.3). Val/test splits
    are NEVER filtered so gates stay comparable.
    """
    from torch.utils.data import Subset
    keep = []
    for i, (img_p, lbl_p) in enumerate(dataset.pairs):
        m = _dl._load_label(Path(lbl_p))
        if (m > 0).sum() > 0:
            keep.append(i)
    return Subset(dataset, keep), len(dataset) - len(keep)


def train_unet(
    data_root:  str  = "data",
    save_dir:   str  = "experiments/checkpoints/unet",
    log_dir:    str  = "experiments/logs/unet",
    epochs:     int  = 200,
    batch_size: int  = 32,
    lr:         float = 2e-4,
    loss_fn:    str  = "dice",
    seed:       int  = 42,
    resume_from: Optional[str] = None,
    features:   Optional[list] = None,
    in_channels: int = 2,
    bottleneck_dropout: float  = 0.0,
    num_workers: int = 4,
    device_str:  str = "auto",
    verbose:     bool = True,
    merged_input: bool = False,
    warm_start:  str  = "",
    train_max_tiles: Optional[int] = None,   # T3.4 low-data budget: deterministic
                        # prefix of the seeded train order (val/test untouched)
    curriculum_cfg:   Optional[dict] = None,
    memory_bank_cfg:  Optional[dict] = None,
    difficulties:     Optional[list] = None,
    physics_aug_cfg:  Optional[dict] = None,   # T3.4 opt-in (None = off)
) -> Dict:
    """
    Train the UGVF-SEM U-Net baseline.

    Parameters
    ----------
    data_root          : project data directory
    save_dir           : where to save checkpoints and results
    log_dir            : TensorBoard log directory
    epochs             : maximum number of training epochs
    batch_size         : tiles per batch
    lr                 : initial learning rate
    loss_fn            : 'dice' or 'bce_dice'
    seed               : random seed
    resume_from        : path to checkpoint to resume from
    features           : U-Net feature channels (None → CARDE default)
    in_channels        : number of input channels (1=merged, 2=SE2+InLens z-scored)
    merged_input       : build 2ch inputs from 1ch merged tiles via the canonical
                         inference_2ch_from_merged transform (deployment parity)
    warm_start         : path to .pt weights to initialise from (same arch)
    curriculum_cfg     : T3.3 opt-in dict, e.g. {"enabled": True, "f0": 0.2,
                         "t_ramp": 5, "seed": 42} (None/off = baseline order).
                         Ranks train tiles easy->hard by ``difficulties``
                         (mean evidential U per tile); without difficulties
                         falls back to a seeded shuffle (pacing still applies).
    memory_bank_cfg    : T3.3 opt-in dict, e.g. {"enabled": True,
                         "capacity": 256, "mode": "uncertainty", "seed": 42,
                         "replay_per_batch": 8, "replay_strategy": "uniform"}.
                         Each epoch mixes current-batch samples with replayed
                         bank samples. Bank-feed uncertainties are the static
                         cached evidential ``difficulties`` when provided
                         (full-scale T3.3, D7; standard data path only),
                         else the per-sample loss proxy (D5 fallback).
    difficulties       : per-train-tile difficulty scores (len must match the
                         train set); typically mean U_total from the evidential
                         head (draft Section 3.4, ``bar{U}_i``).
    bottleneck_dropout : dropout in bottleneck (0=deterministic)
    num_workers        : DataLoader workers
    device_str         : 'auto', 'cuda', 'cpu', or 'cuda:0'
    verbose            : print per-epoch progress

    Returns
    -------
    dict with keys:
      'best_dice'       : best validation Dice achieved
      'best_epoch'      : epoch at which best Dice was achieved
      'final_lr'        : learning rate at end of training
      'train_history'   : list of per-epoch train metrics
      'val_history'     : list of per-epoch val metrics
      'checkpoint_path' : path to best checkpoint
    """
    # ── Setup ─────────────────────────────────────────────────────────────────
    torch.manual_seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    log_path  = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("UGVF-SEM  U-Net Training (in_channels=%d)", in_channels)
    log.info("=" * 55)
    log.info("Device      : %s", device)
    log.info("Data root   : %s", data_root)
    log.info("Save dir    : %s", save_path)
    log.info("Loss fn     : %s", loss_fn)
    log.info("In channels : %d", in_channels)
    log.info("Batch size  : %d", batch_size)
    log.info("Max epochs  : %d", epochs)

    # ── Data loaders ──────────────────────────────────────────────────────────
    log.info("Loading datasets …")
    _load_ch = 1 if merged_input else in_channels
    train_loader, val_loader, test_loader = get_tile_loaders(
        data_root   = data_root,
        batch_size  = batch_size,
        seed        = seed,
        num_workers = num_workers,
        pin_memory  = (device.type == "cuda"),
        in_channels = _load_ch,
        z_score     = (_load_ch == 2),
        physics_aug_cfg = physics_aug_cfg,
    )
    if physics_aug_cfg is not None and physics_aug_cfg.get("enabled", False):
        log.info("T3.4 physics augmentation ON: prob=%.2f seed=%d",
                 physics_aug_cfg.get("prob", 0.5),
                 physics_aug_cfg.get("seed", seed))
    log.info(
        "Tiles — train: %d  val: %d  test: %d",
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
    )
    if merged_input:
        if in_channels != 2:
            raise ValueError("merged_input requires in_channels=2")
        from torch.utils.data import DataLoader as _DL
        kept, n_dropped = _filter_empty_tiles(train_loader.dataset)
        log.info("Merged mode: dropped %d empty train tiles, kept %d",
                 n_dropped, len(kept))
        train_loader = _DL(kept, batch_size=batch_size, shuffle=True,
                           num_workers=num_workers,
                           pin_memory=(device.type == "cuda"),
                           drop_last=True)
        train_loader = _MergedInputLoader(train_loader)
        val_loader = _MergedInputLoader(val_loader)
        test_loader = _MergedInputLoader(test_loader)

    # ── T3.4 low-data budget: deterministic prefix subset (train only) ──────
    if train_max_tiles is not None:
        from torch.utils.data import DataLoader as _DL2, Subset as _Subset2
        import os as _os2
        _base = train_loader.dataset
        n_avail = len(_base)
        n_keep = min(int(train_max_tiles), n_avail)
        _w2 = 0 if _os2.name == "nt" else num_workers
        train_loader = _DL2(_Subset2(_base, list(range(n_keep))),
                            batch_size=batch_size, shuffle=True,
                            num_workers=_w2,
                            pin_memory=(device.type == "cuda"),
                            drop_last=(n_keep > batch_size))
        log.info("T3.4 budget: kept %d/%d train tiles (prefix, val/test untouched)",
                 n_keep, n_avail)

    # ── Model ─────────────────────────────────────────────────────────────────
    _features = features or [64, 128, 256, 512]
    model = UNet(
        in_channels        = in_channels,
        out_channels       = 1,
        features           = _features,
        bottleneck_dropout = bottleneck_dropout,
    ).to(device)
    log.info("Model: %s", model)
    if warm_start:
        from src.stage3_unet.model import load_carde_weights  # strict same-arch load
        model = load_carde_weights(model, warm_start, device=str(device))
        log.info("Warm-started U-Net from: %s", warm_start)

    # ── Loss function ─────────────────────────────────────────────────────────
    # pos_weight for BCE: carbide_frac ≈ 0.043  →  background/foreground ≈ 22.3
    pos_weight = torch.tensor([22.3]).to(device)

    if loss_fn == "dice":
        criterion = DiceLoss(apply_sigmoid=True)
    elif loss_fn == "bce_dice":
        criterion = BCEDiceLoss(alpha=0.5, apply_sigmoid=True,
                                pos_weight=pos_weight)
    else:
        raise ValueError(f"Unknown loss_fn: '{loss_fn}'. Use 'dice' or 'bce_dice'.")

    # ── Optimiser and scheduler ───────────────────────────────────────────────
    optimiser = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(
        optimiser,
        mode     = "max",      # maximise val Dice
        factor   = 0.5,
        patience = 7,
        min_lr   = 1e-7,
    )

    # ── Resume from checkpoint ────────────────────────────────────────────────
    start_epoch = 0
    best_dice   = 0.0
    best_epoch  = 0

    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimiser.load_state_dict(ckpt["optimiser_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_dice   = ckpt.get("best_dice", 0.0)
        log.info("Resumed from epoch %d  (best Dice so far: %.4f)",
                 start_epoch - 1, best_dice)

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = None
    if SummaryWriter is not None:
        writer = SummaryWriter(log_dir=str(log_path))
        writer.add_text("config/model",   str(model.get_architecture_summary()))
        writer.add_text("config/loss_fn", loss_fn)
    else:
        log.warning(
            "TensorBoard is not installed; training logs will be disabled."
        )

    # ── T3.3 opt-in hooks: curriculum scheduler + memory bank ───────────────
    # Both default to None (baseline behaviour bit-identical when disabled).
    scheduler_obj = CurriculumScheduler.from_config(curriculum_cfg)
    if isinstance(curriculum_cfg, CurriculumScheduler):
        scheduler_obj = curriculum_cfg
    bank = None
    if isinstance(memory_bank_cfg, UncertaintyReservoirBank):
        bank = memory_bank_cfg
    else:
        bank = UncertaintyReservoirBank.from_config(memory_bank_cfg)
    n_replay = int((memory_bank_cfg or {}).get("replay_per_batch", 0)) \
        if isinstance(memory_bank_cfg, dict) else 0
    replay_strategy = str((memory_bank_cfg or {}).get("replay_strategy", "uniform")) \
        if isinstance(memory_bank_cfg, dict) else "uniform"
    use_hooks = scheduler_obj is not None or bank is not None

    ranked_order = None
    if scheduler_obj is not None:
        import numpy as _np
        train_dataset = train_loader.dataset  # unwrapped (see _MergedInputLoader)
        n_train = len(train_dataset)
        if difficulties is not None:
            if len(difficulties) != n_train:
                raise ValueError(
                    f"difficulties len {len(difficulties)} != train set {n_train}")
            ranked_order = rank_easy_to_hard(difficulties,
                                             seed=scheduler_obj.seed)
        else:
            # Seeded-shuffle fallback (pacing fractions still apply; D5 note).
            rng = _np.random.default_rng(scheduler_obj.seed)
            ranked_order = rng.permutation(n_train).astype(_np.int64)
        log.info("T3.3 curriculum ON: f0=%.2f t_ramp=%d seed=%d (N=%d)",
                 scheduler_obj.f0, scheduler_obj.t_ramp,
                 scheduler_obj.seed, n_train)
    if bank is not None:
        log.info("T3.3 memory bank ON: capacity=%d mode=%s replay/batch=%d (%s)",
                 bank.capacity, bank.mode, n_replay, replay_strategy)

    # ── Training loop ─────────────────────────────────────────────────────────
    train_history = []
    val_history   = []
    es_counter    = 0          # early stopping counter
    best_ckpt_path = save_path / "best_model.pt"

    log.info("\nStarting training …\n")

    for epoch in range(start_epoch, epochs):
        t_start = time.time()

        # Train (curriculum epoch-subset + replay when hooks enabled)
        if use_hooks and scheduler_obj is not None:
            import numpy as _np
            epoch_positions = scheduler_obj.epoch_indices(
                ranked_order, epoch - start_epoch)
            epoch_loader = _build_epoch_loader(
                train_dataset, epoch_positions, batch_size, num_workers,
                pin_memory=(device.type == "cuda"), merged_input=merged_input)
        else:
            epoch_loader = train_loader
        if use_hooks and bank is not None:
            # Static cached evidential U for the bank feed (D7): aligned to
            # underlying-dataset positions; standard path only (in merged
            # mode the filtered Subset breaks positional alignment, so the
            # loss-proxy fallback applies there).
            import numpy as _np_static
            static_u = (_np_static.asarray(difficulties, dtype=_np_static.float64)
                        if (difficulties is not None and not merged_input)
                        else None)
            train_loss, train_dice = _run_epoch_with_hooks(
                model, epoch_loader, criterion, optimiser, device,
                bank=bank, n_replay=n_replay,
                replay_strategy=replay_strategy,
                sample_uncertainties=static_u)
        else:
            train_loss, train_dice = _run_epoch(
                model, epoch_loader, criterion, optimiser, device, is_train=True
            )

        # Validate
        val_loss, val_dice = _run_epoch(
            model, val_loader, criterion, None, device, is_train=False
        )

        # LR scheduler (monitors val Dice)
        scheduler.step(val_dice)
        current_lr = optimiser.param_groups[0]["lr"]

        epoch_time = time.time() - t_start

        # ── Logging ───────────────────────────────────────────────────────────
        # curr_frac: fraction of the train set visible this epoch (1.0 when
        # no scheduler); bank_size: reservoir occupancy after the epoch
        # (0 when no bank). Added for the T3.3 full-scale ablation (D7).
        curr_frac = (scheduler_obj.fraction_at(epoch - start_epoch)
                     if scheduler_obj is not None else 1.0)
        bank_size = len(bank) if bank is not None else 0
        train_history.append({"loss": train_loss, "dice": train_dice,
                              "curr_frac": curr_frac, "bank_size": bank_size})
        val_history.append(  {"loss": val_loss,   "dice": val_dice})

        if writer is not None:
            writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
            writer.add_scalars("dice", {"train": train_dice, "val": val_dice}, epoch)
            writer.add_scalar("lr", current_lr, epoch)

        if verbose:
            log.info(
                "Epoch %4d/%d | "
                "train loss %.4f  dice %.4f | "
                "val loss %.4f  dice %.4f | "
                "lr %.2e | %.1fs",
                epoch + 1, epochs,
                train_loss, train_dice,
                val_loss,   val_dice,
                current_lr, epoch_time,
            )

        # ── Checkpoint (best val Dice) ────────────────────────────────────────
        if val_dice > best_dice:
            best_dice  = val_dice
            best_epoch = epoch + 1
            es_counter = 0

            torch.save({
                "epoch"               : epoch,
                "model_state_dict"    : model.state_dict(),
                "optimiser_state_dict": optimiser.state_dict(),
                "val_dice"            : val_dice,
                "val_loss"            : val_loss,
                "best_dice"           : best_dice,
                "config": {
                    "features"           : _features,
                    "in_channels"        : in_channels,
                    "bottleneck_dropout" : bottleneck_dropout,
                    "loss_fn"            : loss_fn,
                    "seed"               : seed,
                },
            }, best_ckpt_path)

            log.info("  ✓ New best Dice: %.4f  (saved checkpoint)", best_dice)
        else:
            es_counter += 1
            if es_counter >= 14:   # early stopping patience = 14 (CARDE)
                log.info(
                    "Early stopping at epoch %d  "
                    "(no improvement for 14 epochs).",
                    epoch + 1,
                )
                break

    # ── Final evaluation on test set ──────────────────────────────────────────
    log.info("\nEvaluating best model on test set …")
    ckpt_best = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt_best["model_state_dict"])
    model = model.to(device)
    model.eval()

    test_tracker = MetricTracker()
    all_tile_dices = []
    gt_pos_tile_dices = []
    tp_total = 0.0
    fp_total = 0.0
    fn_total = 0.0

    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device)
            masks  = masks.to(device)
            probs  = torch.sigmoid(model(images))
            test_tracker.update(
                probs.cpu().numpy(),
                masks.cpu().numpy(),
                threshold=0.5,
            )

            # Per-tile metrics (for median and aggregate calculation matching CARDE)
            preds_bin = (probs >= 0.5).float()
            for b in range(images.shape[0]):
                p_flat = preds_bin[b, 0].cpu().numpy().ravel()
                g_flat = masks[b, 0].cpu().numpy().ravel()

                inter = float((p_flat * g_flat).sum())
                p_sum = float(p_flat.sum())
                g_sum = float(g_flat.sum())

                tp_total += inter
                fp_total += float((p_flat * (1.0 - g_flat)).sum())
                fn_total += float(((1.0 - p_flat) * g_flat).sum())

                tile_d = (2.0 * inter + 1e-6) / (p_sum + g_sum + 1e-6)
                all_tile_dices.append(tile_d)
                if g_sum > 0:
                    gt_pos_tile_dices.append(tile_d)

    test_results = test_tracker.compute()
    import numpy as np
    median_tile_dice = float(np.median(all_tile_dices)) if all_tile_dices else float("nan")
    mean_gt_pos_dice = float(np.mean(gt_pos_tile_dices)) if gt_pos_tile_dices else float("nan")
    global_agg_dice  = float((2.0 * tp_total) / (2.0 * tp_total + fp_total + fn_total + 1e-6))

    test_results["median_tile_dice"] = median_tile_dice
    test_results["mean_gt_pos_dice"] = mean_gt_pos_dice
    test_results["global_agg_dice"]  = global_agg_dice

    log.info("Test set results:")
    log.info("  %-18s %.4f  (CARDE primary benchmark)", "Median Tile Dice", median_tile_dice)
    log.info("  %-18s %.4f", "Global Agg Dice", global_agg_dice)
    log.info("  %-18s %.4f", "Mean GT>0 Dice", mean_gt_pos_dice)
    for k, v in test_results.items():
        if k not in {"median_tile_dice", "mean_gt_pos_dice", "global_agg_dice"} and v == v:   # not NaN
            log.info("  %-18s %.4f", k, v)

    # ── Save training summary ─────────────────────────────────────────────────
    summary = {
        "best_dice"        : best_dice,
        "best_epoch"       : best_epoch,
        "final_lr"         : current_lr,
        "total_epochs"     : epoch + 1,
        "train_history"    : train_history,
        "val_history"      : val_history,
        "test_results"     : test_results,
        "checkpoint_path"  : str(best_ckpt_path),
        "train_max_tiles"    : train_max_tiles,
        "physics_aug"        : (dict(physics_aug_cfg)
                               if physics_aug_cfg is not None else None),
        "curriculum"       : (scheduler_obj.as_dict()
                              if scheduler_obj is not None else None),
        "memory_bank"      : ({"capacity": bank.capacity, "mode": bank.mode,
                               "seed": bank.seed, "size": len(bank),
                               "n_seen": bank.n_seen,
                               "replay_per_batch": n_replay,
                               "replay_strategy": replay_strategy}
                              if bank is not None else None),
    }
    with open(save_path / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if writer is not None:
        writer.close()

    log.info("\n" + "=" * 55)
    log.info("Training complete.")
    log.info("  Best val Dice    : %.4f  (epoch %d)", best_dice, best_epoch)
    log.info("  Median Test Dice : %.4f  (CARDE target: ~0.98)", median_tile_dice)
    log.info("  Global Agg Dice  : %.4f", global_agg_dice)
    log.info("  Checkpoint       : %s", best_ckpt_path)
    log.info("=" * 55)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train the UGVF-SEM U-Net carbide segmentation baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root",   default="data",
                   help="Project data directory.")
    p.add_argument("--save-dir",    default="experiments/checkpoints/unet",
                   help="Directory for checkpoints and results.")
    p.add_argument("--log-dir",     default="experiments/logs/unet",
                   help="TensorBoard log directory.")
    p.add_argument("--epochs",      type=int,   default=200)
    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--in-channels", type=int,   default=2, choices=[1, 2],
                   help="Number of input channels (1=merged, 2=SE2+InLens z-scored).")
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--loss-fn",     default="dice",
                   choices=["dice", "bce_dice"])
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--resume-from", default=None,
                   help="Path to checkpoint to resume training from.")
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--device",      default="auto",
                   help="'auto', 'cpu', 'cuda', or 'cuda:0'")
    p.add_argument("--dropout",     type=float, default=0.0,
                   help="Bottleneck dropout (0=deterministic, 0.2=MC-Dropout).")
    p.add_argument("--merged-input", action="store_true",
                   help="Train on merged-input tiles via the canonical "
                        "inference_2ch_from_merged transform (deployment parity). "
                        "Requires --in-channels 2; filters empty train tiles.")
    p.add_argument("--warm-start", default="",
                   help="Path to .pt weights for same-arch initialisation.")
    # ── T3.3 opt-in hooks (all off by default) ──────────────────────────────
    p.add_argument("--use-curriculum", action="store_true",
                   help="Enable T3.3 uncertainty-ranked curriculum ordering.")
    p.add_argument("--curriculum-f0", type=float, default=0.2,
                   help="Initial fraction of easiest tiles (linear pacing).")
    p.add_argument("--curriculum-t-ramp", type=int, default=5,
                   help="Epoch at which the full train set is visible.")
    p.add_argument("--use-memory-bank", action="store_true",
                   help="Enable T3.3 reservoir memory bank with replay.")
    p.add_argument("--bank-capacity", type=int, default=256,
                   help="Memory bank capacity (fixed, never exceeded).")
    p.add_argument("--bank-mode", default="uncertainty",
                   choices=["uniform", "uncertainty"],
                   help="Reservoir mode: textbook uniform or draft §3.4 "
                        "uncertainty-weighted retention.")
    p.add_argument("--replay-per-batch", type=int, default=8,
                   help="Bank samples mixed into each training batch.")
    # ── T3.4 physics augmentation (off by default) ─────────────────────────
    p.add_argument("--use-physics-aug", action="store_true",
                   help="Enable T3.4 Kanaya-Okayama synthetic augmentation.")
    p.add_argument("--physics-aug-prob", type=float, default=0.5,
                   help="Per-tile synthesis probability.")
    p.add_argument("--physics-aug-seed", type=int, default=42,
                   help="Seed for deterministic synthesis.")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    _curr_cfg = {"enabled": True, "f0": args.curriculum_f0,
                 "t_ramp": args.curriculum_t_ramp, "seed": args.seed} \
        if args.use_curriculum else None
    _bank_cfg = {"enabled": True, "capacity": args.bank_capacity,
                 "mode": args.bank_mode, "seed": args.seed,
                 "replay_per_batch": args.replay_per_batch} \
        if args.use_memory_bank else None
    _phys_cfg = {"enabled": True, "prob": args.physics_aug_prob,
                 "seed": args.physics_aug_seed} \
        if args.use_physics_aug else None
    train_unet(
        data_root          = args.data_root,
        save_dir           = args.save_dir,
        log_dir            = args.log_dir,
        epochs             = args.epochs,
        batch_size         = args.batch_size,
        in_channels        = args.in_channels,
        lr                 = args.lr,
        loss_fn            = args.loss_fn,
        seed               = args.seed,
        resume_from        = args.resume_from,
        num_workers        = args.num_workers,
        device_str         = args.device,
        bottleneck_dropout = args.dropout,
        merged_input       = args.merged_input,
        warm_start         = args.warm_start,
        curriculum_cfg     = _curr_cfg,
        memory_bank_cfg    = _bank_cfg,
        physics_aug_cfg    = _phys_cfg,
    )
