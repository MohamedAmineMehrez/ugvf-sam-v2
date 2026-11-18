"""
src/pipeline.py
================
UGVF-SEM full pipeline — bilevel orchestration of all four stages.

This is the central file that ties together every module built so far:

  Stage 1  YOLODetector     — ROI proposal (optional)
  Stage 2  SAM2Wrapper      — evidential foundation segmentation + UQ
  Stage 3  UNet             — uncertainty-guided refinement
  Routing  SoftRouter       — differentiable uncertainty-guided blend
  Stage 4  LevelSetEvolver  — variational geometric correction

Bilevel optimisation (Algorithm 2)
------------------------------------
The UGVF-SEM training follows a bilevel strategy:

  Outer loop  (every N_cycles):
    → Evaluate on validation set
    → Update variational weights λ₁,λ₂,λ₃ and routing sharpness β
       via grid search on validation Dice
    → Update compactness prior C₀ from current predictions

  Inner loop  (every epoch):
    → Forward: YOLO → SAM2 → U-Net → Router → Level-Set
    → Backward: gradient on EvidentialHead + U-Net + β only
    → SAM2 encoder: FROZEN throughout

Training data flow
-------------------
                              [B,1,128,128] tile
                                    │
              ┌─────────────────────┤ optional YOLO box prompt
              │                     ▼
              │          SAM2Wrapper.predict()
              │         ┌────────────────────┐
              │         │  frozen SAM2 enc   │ → features [B,256,h,w]
              │         │  EvidentialHead    │ → α [B,2,H,W]  ← trainable
              │         │  UncertaintyDecomp │ → U [B,1,H,W]
              │         │  SAM2 predictor    │ → probs_sam2 [B,1,H,W]
              │         └────────────────────┘
              │                     │
              └──────────► U-Net(tile) → logits → probs_unet [B,1,H,W]
                                                      │
                                         SoftRouter(probs_sam2, probs_unet, U)
                                                      │ blended [B,1,H,W]
                                                      ▼
                                         LevelSetEvolver.evolve()
                                                      │
                                              final_mask [B,1,H,W]

Loss function
--------------
  L_total = L_evid(α, gt)             ← evidential calibration (Stage 2)
           + L_unet(unet_logits, gt)  ← Dice loss on U-Net (Stage 3)
           + w_route * L_uw(...)      ← uncertainty-weighted curriculum

Classes
-------
  UGVFPipeline      — full pipeline module  (train + predict + evaluate)
  PipelineConfig    — all hyperparameters in one place

Functions
---------
  build_pipeline()  — factory function: builds pipeline from config
  load_pipeline()   — load pipeline from checkpoint directory

Usage
-----
    from src.pipeline import build_pipeline, PipelineConfig

    config   = PipelineConfig(data_root="data", device="cuda")
    pipeline = build_pipeline(config)

    # Train (inner + outer loops)
    results  = pipeline.train()

    # Single-image prediction
    mask, uncertainty = pipeline.predict(image_tensor)

    # Full evaluation
    metrics  = pipeline.evaluate()
"""

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is on sys.path
# NOTE (T3.2/Ch4): package conversion src/pipeline.py -> src/pipeline/__init__.py;
# parents[2] now reaches the project root (was parents[1] as a top-level module).
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None

from src.stage1_yolo.inference     import YOLODetector
from src.stage2_sam2.sam2_wrapper  import SAM2Wrapper
from src.stage3_unet.model         import UNet, load_carde_weights
from src.routing                   import (SoftRouter, UncertaintyWeightedLoss,
                                             prompt_mask, apply_prompt_gate)
from src.stage4_levelset.evolution import LevelSetEvolver, EvolverConfig
from src.utils.data_loader         import (
    get_tile_loaders, get_holdout_loader, get_whole_image_loader,
    inference_2ch_from_merged,
)
from src.utils.metrics             import (
    DiceLoss, BCEDiceLoss, EvidentialLoss, MetricTracker,
    compute_all_metrics, dice_score, expected_calibration_error,
    compute_dataset_compactness,
)

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """All UGVF-SEM hyperparameters in one place."""

    # Paths
    data_root:        str   = "data"
    models_dir:       str   = "models"
    save_dir:         str   = "experiments/checkpoints/pipeline"
    log_dir:          str   = "experiments/logs/pipeline"
    results_dir:      str   = "experiments/results/pipeline"

    # Device
    device:           str   = "auto"

    # Data
    batch_size:       int   = 32
    num_workers:      int   = 4
    seed:             int   = 42

    # SAM2
    sam2_checkpoint:  str   = "models/sam2/sam2.1_hiera_large.pt"
    sam2_config:      str   = "models/sam2/sam2.1_hiera_large.yaml"
    sam2_mock:        bool  = False    # True in CI / testing
    sam2_top_k:        int   = 0        # multi-prompt boxes per image (0 = all)

    # YOLO
    yolo_weights:     str   = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt"
    use_yolo:         bool  = True
    yolo_conf:        float = 0.25

    # U-Net
    unet_in_channels: int   = 1        # 1 for merged, 2 for 2-channel (SE2 + InLens)
    unet_features:    list  = field(default_factory=lambda: [64,128,256,512])
    unet_dropout:     float = 0.0
    unet_weights:     str   = ""       # path to trained U-Net weights (e.g. experiments/checkpoints/unet/best_model.pt)
    carde_weights:    str   = ""       # pre-trained CARDE baseline path

    # EvidentialHead
    head_hidden:      list  = field(default_factory=lambda: [128, 64])
    evidence_act:     str   = "softplus"
    evidential_head_weights: str = ""   # e.g. experiments/checkpoints/evidential_stage2_v2/best_head.pt
    u_temperature:   float = 1.0      # U calibration (fit on held-out tiles; 1.0 = off)
    rgb_mode:        str = "minmax"   # SAM2 RGB: legacy|minmax|zscore|dual (P5: minmax wins +0.06)
    calibration_mode: str = "legacy" # U decomposer: legacy|absolute (P4; absolute opt-in)

    # Training — inner loop
    max_epochs:       int   = 200
    lr_head:          float = 1e-5     # EvidentialHead lr (lower — fine-tune)
    lr_unet:          float = 2e-4     # U-Net lr (matches CARDE)
    lr_beta:          float = 1e-3     # SoftRouter β lr
    weight_decay:     float = 1e-5
    es_patience:      int   = 14       # early stopping patience
    lr_patience:      int   = 7        # LR scheduler patience

    # Training — outer loop (bilevel)
    n_cycles:         int   = 3        # bilevel cycles
    epochs_per_cycle: int   = 50       # inner epochs per cycle

    # Loss weights
    w_evid:           float = 0.3      # evidential loss weight
    w_unet:           float = 0.5      # U-Net dice loss weight
    w_route:          float = 0.2      # uncertainty-weighted loss weight
    evid_t_warmup:    int   = 20       # KL annealing warmup epochs

    # Level-set
    levelset_C0:      float = 1.5454   # compactness prior (measured value)
    levelset_T_max:   int   = 50       # iterations per image
    levelset_dt:      float = 0.1
    levelset_beta_u:  float = 1.0

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "PipelineConfig":
        with open(path) as f:
            d = json.load(f)
        cfg = cls()
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PredictOutput:
    """Output of UGVFPipeline.predict()."""
    mask:           torch.Tensor   # [1,1,H,W]  binary final mask
    probs_sam2:     torch.Tensor   # [1,1,H,W]  SAM2 probability
    probs_unet:     torch.Tensor   # [1,1,H,W]  U-Net probability
    blended:        torch.Tensor   # [1,1,H,W]  routing blend
    u_composite:    torch.Tensor   # [1,1,H,W]  uncertainty
    routing_weight: torch.Tensor   # [1,1,H,W]  w(x)
    phi_final:      torch.Tensor   # [1,1,H,W]  level-set function

    def summary(self) -> str:
        return (
            f"PredictOutput | "
            f"carbide={self.mask.mean():.4f} | "
            f"u=[{self.u_composite.min():.3f},{self.u_composite.max():.3f}]"
        )


@dataclass
class TrainOutput:
    """Output of UGVFPipeline.train()."""
    best_dice:        float
    best_epoch:       int
    test_metrics:     Dict
    train_history:    List[Dict]
    val_history:      List[Dict]
    checkpoint_path:  str
    total_time_s:     float


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline class
# ─────────────────────────────────────────────────────────────────────────────

class UGVFPipeline(nn.Module):
    """
    UGVF-SEM: Uncertainty-Guided Variational Foundation Segmentation.

    Four-stage cascade with bilevel optimisation:
      Stage 1  YOLO         — ROI proposal (optional)
      Stage 2  SAM2Wrapper  — evidential foundation segmentation
      Stage 3  U-Net        — uncertainty-guided refinement
      Routing  SoftRouter   — differentiable blend
      Stage 4  LevelSet     — variational geometric refinement

    Trainable parameters:
      EvidentialHead  (Stage 2) — ~369K params
      U-Net           (Stage 3) — ~23.2M params
      SoftRouter.β    (Routing) — 1 param
      Total                     — ~23.6M params

    Frozen:
      SAM2 ViT-H encoder (~895M params) — never updated

    Parameters
    ----------
    config : PipelineConfig  (use build_pipeline() factory instead)
    """

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__()
        self.config = config
        self.device = config.resolve_device()

        # ── Stage 2: SAM2 + EvidentialHead ───────────────────────────────────
        self.sam2 = SAM2Wrapper(
            checkpoint   = config.sam2_checkpoint,
            config_file  = config.sam2_config,
            device       = str(self.device),
            head_hidden  = config.head_hidden,
            evidence_act = config.evidence_act,
            u_temperature = config.u_temperature,
            mock_mode    = config.sam2_mock,
            rgb_mode     = getattr(config, "rgb_mode", "minmax"),
            calibration_mode = getattr(config, "calibration_mode", "legacy"),
        )

        # Trained evidential head (explicit path; empty = fresh init).
        # NOTE: when set, pipeline training fine-tunes from these weights.
        _head_w = (config.evidential_head_weights or "").strip()
        if _head_w:
            if Path(_head_w).exists():
                self.sam2.load_head(_head_w)
                log.info("Loaded trained EvidentialHead from %s ✓", _head_w)
            else:
                log.warning("EvidentialHead weights not found: %s — using fresh init.",
                            _head_w)

        # ── Stage 1: YOLO detector (optional) ────────────────────────────────
        self.detector: Optional[YOLODetector] = None
        if config.use_yolo:
            try:
                self.detector = YOLODetector(
                    weights     = config.yolo_weights,
                    conf_thresh = config.yolo_conf,
                    device      = str(self.device),
                )
            except (FileNotFoundError, ImportError) as e:
                log.warning("YOLO not available (%s) — using grid prompts.", e)

        # ── Stage 3: U-Net ────────────────────────────────────────────────────
        self.unet = UNet(
            in_channels        = config.unet_in_channels,
            out_channels       = 1,
            features           = config.unet_features,
            bottleneck_dropout = config.unet_dropout,
        ).to(self.device)

        # Load trained or pre-trained weights if provided
        weights_to_load = config.unet_weights or config.carde_weights
        if weights_to_load and Path(weights_to_load).exists():
            self.unet = load_carde_weights(
                self.unet, weights_to_load, device=str(self.device)
            )
            log.info("Loaded trained/pre-trained U-Net weights from %s ✓", weights_to_load)

        # ── Routing ───────────────────────────────────────────────────────────
        self.router = SoftRouter().to(self.device)

        # ── Stage 4: Level-set evolver ────────────────────────────────────────
        ls_config = EvolverConfig(
            C0      = config.levelset_C0,
            T_max   = config.levelset_T_max,
            dt      = config.levelset_dt,
            beta_u  = config.levelset_beta_u,
        )
        self.evolver = LevelSetEvolver(config=ls_config, device=self.device)

        # ── Loss functions ────────────────────────────────────────────────────
        self.criterion_evid = EvidentialLoss(n_classes=2,
                                             t_warmup=config.evid_t_warmup)
        self.criterion_unet = DiceLoss(apply_sigmoid=True)
        self.criterion_uw   = UncertaintyWeightedLoss(gamma=1.0,
                                                      pos_weight=22.3)

        log.info("UGVFPipeline initialised on %s", self.device)
        log.info("  Trainable params: %s", f"{self._count_trainable():,}")

    # ── Parameter utilities ───────────────────────────────────────────────────

    def _count_trainable(self) -> int:
        return (
            self.sam2.count_trainable()
            + sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.router.parameters() if p.requires_grad)
        )

    def _get_optimiser(self) -> torch.optim.Optimizer:
        """
        Separate learning rates for each trainable component:
          - EvidentialHead: lower lr  (fine-tuning a small head)
          - U-Net:          CARDE lr  (2e-4)
          - Router β:       high lr   (single parameter)
        """
        return Adam([
            {"params": list(self.sam2.trainable_parameters()),
             "lr": self.config.lr_head},
            {"params": list(self.unet.parameters()),
             "lr": self.config.lr_unet},
            {"params": list(self.router.parameters()),
             "lr": self.config.lr_beta},
        ], weight_decay=self.config.weight_decay)

    # ── Forward pass (single batch) ───────────────────────────────────────────

    def forward_batch(
        self,
        images:   torch.Tensor,
        gt_masks: Optional[torch.Tensor] = None,
        epoch:    int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass over one batch of tiles.

        Parameters
        ----------
        images   : [B, 1, H, W]  float32 SEM tiles
        gt_masks : [B, 1, H, W]  binary ground-truth  (None at inference)
        epoch    : current epoch  (for KL annealing in evidential loss)

        Returns
        -------
        (blended_probs, loss)
          blended_probs : [B, 1, H, W]  ∈ [0, 1]
          loss          : scalar or None
        """
        images  = images.to(self.device)
        B       = images.shape[0]

        # ── Stage 1: YOLO ROI detection ───────────────────────────────────────
        yolo_dets: list = []
        if self.detector is not None:
            try:
                yolo_dets = list(self.detector.detect_batch(images))
            except Exception:
                yolo_dets = []   # graceful fallback (all bypass below)
        while len(yolo_dets) < B:
            yolo_dets.append(None)
        yolo_boxes = [d.best_box if d is not None else None for d in yolo_dets]

        # ── Stage 2: SAM2 per image (SAM2 processes one image at a time) ──────
        sam2_probs   = []
        u_composites = []
        alphas       = []

        for i in range(B):
            det_i = yolo_dets[i]
            boxes_i = None
            if det_i is not None and det_i.has_detections:
                order_i = det_i.scores.argsort(descending=True)
                boxes_i = det_i.boxes[order_i]
            sam2_img = images[i]
            if sam2_img.shape[0] > 1:
                sam2_img = sam2_img.mean(dim=0, keepdim=True)
            top_k = self.config.sam2_top_k if self.config.sam2_top_k > 0 else None
            r   = self.sam2.predict_multi_box(sam2_img, boxes_i,
                                              top_k=top_k)   # [1,1,H,W] outputs
            sam2_probs.append(r.probs)
            u_composites.append(r.u_composite)
            alphas.append(r.alpha)

        sam2_probs   = torch.cat(sam2_probs,   dim=0)    # [B,1,H,W]
        u_composite  = torch.cat(u_composites, dim=0)    # [B,1,H,W]
        alpha        = torch.cat(alphas,        dim=0)   # [B,2,H,W]

        # ── Stage 3: U-Net ────────────────────────────────────────────────────
        # Adapt image channels if U-Net was trained with a different channel count
        unet_in = images
        if self.unet.in_channels == 2 and images.shape[1] == 1:
            # Canonical z-score+stack (matches _load_tif training preprocessing)
            unet_in = inference_2ch_from_merged(images)
        elif self.unet.in_channels == 1 and images.shape[1] > 1:
            unet_in = images.mean(dim=1, keepdim=True)

        unet_logits = self.unet(unet_in)                 # [B,1,H,W]
        unet_probs  = torch.sigmoid(unet_logits)

        # ── Routing (prompt-level gate: rows without a box go U-Net direct) ───
        routing = self.router(sam2_probs, unet_probs, u_composite)
        _pm = prompt_mask(yolo_boxes, B, sam2_probs.device)
        blended, gated_w = apply_prompt_gate(routing.blended, unet_probs,
                                             routing.weights, _pm)
                                                             # [B,1,H,W]

        # ── Loss (training only) ──────────────────────────────────────────────
        loss = None
        if gt_masks is not None:
            gt = gt_masks.to(self.device)

            # One-hot GT for evidential loss  [B,2,H,W]
            y_oh = torch.cat([1.0 - gt, gt], dim=1)

            # Evidential loss (EvidentialHead calibration)
            l_evid, _ = self.criterion_evid(alpha, y_oh, epoch=epoch)

            # U-Net Dice loss
            l_unet    = self.criterion_unet(unet_logits, gt)

            # Uncertainty-weighted curriculum loss
            l_uw      = self.criterion_uw(unet_logits, gt, gated_w)

            loss = (
                self.config.w_evid  * l_evid +
                self.config.w_unet  * l_unet +
                self.config.w_route * l_uw
            )

        return blended, loss

    # ── Training: inner loop (one epoch) ─────────────────────────────────────

    def _train_epoch(
        self,
        loader:    torch.utils.data.DataLoader,
        optimiser: torch.optim.Optimizer,
        epoch:     int,
    ) -> Dict[str, float]:
        self.sam2.evidential_head.train()
        self.unet.train()
        self.router.train()

        total_loss = total_dice = n = 0

        for images, masks, _ in loader:
            blended, loss = self.forward_batch(images, masks, epoch=epoch)

            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(self.sam2.trainable_parameters()) +
                list(self.unet.parameters()) +
                list(self.router.parameters()),
                max_norm=1.0,
            )
            optimiser.step()

            with torch.no_grad():
                d = dice_score(blended.cpu().numpy(),
                               masks.numpy(), threshold=0.5)
            total_loss += loss.item()
            total_dice += d
            n += 1

        return {"loss": total_loss / max(n, 1),
                "dice": total_dice / max(n, 1)}

    # ── Validation: inner loop ────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(
        self,
        loader: torch.utils.data.DataLoader,
        epoch:  int,
    ) -> Dict[str, float]:
        self.sam2.evidential_head.eval()
        self.unet.eval()
        self.router.eval()

        total_loss = total_dice = total_ece = n = 0

        for images, masks, _ in loader:
            blended, loss = self.forward_batch(images, masks, epoch=epoch)
            d   = dice_score(blended.cpu().numpy(), masks.numpy())
            ece = expected_calibration_error(blended.cpu().numpy(),
                                             masks.numpy())
            total_loss += loss.item() if loss is not None else 0
            total_dice += d
            total_ece  += ece
            n += 1

        return {
            "loss": total_loss / max(n, 1),
            "dice": total_dice / max(n, 1),
            "ece":  total_ece  / max(n, 1),
        }

    # ── Outer loop: update variational params ────────────────────────────────

    def _outer_update(self, val_metrics: Dict[str, float]) -> None:
        """
        Bilevel outer loop: update λ and β from validation feedback.

        Strategy:
          - If val ECE > 0.08: reduce lambda3 (relax compactness prior)
          - If val Dice < 0.90: increase lambda1 (more smoothing)
          - If router fallback > 30%: increase beta (sharper routing)
        """
        dice = val_metrics.get("dice", 0)
        ece  = val_metrics.get("ece",  0)
        beta = float(self.router.beta.item())

        cfg = self.config

        if ece > 0.08:
            new_l3 = max(0.01, cfg.levelset_C0 * 0.9)
            self.evolver.update_config(lambda3=new_l3)
            log.info("  Outer: ECE high (%.3f) → λ₃ → %.3f", ece, new_l3)

        if dice < 0.90:
            new_l1 = min(0.05, self.evolver.config.lambda1 * 1.2)
            self.evolver.update_config(lambda1=new_l1)
            log.info("  Outer: Dice low (%.3f) → λ₁ → %.4f", dice, new_l1)

        if beta > 5.0:
            log.info("  Outer: β=%.2f — routing is very sharp", beta)

    # ── Checkpoint management ─────────────────────────────────────────────────

    def _save_checkpoint(
        self,
        path:      str,
        epoch:     int,
        val_dice:  float,
        val_ece:   float,
    ) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch"               : epoch,
            "val_dice"            : val_dice,
            "val_ece"             : val_ece,
            "unet_state_dict"     : self.unet.state_dict(),
            "router_state_dict"   : self.router.state_dict(),
            "evid_head_state_dict": self.sam2.evidential_head.state_dict(),
            "config"              : self.config.to_dict(),
            "levelset_config"     : self.evolver.config.to_dict(),
        }, path)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.unet.load_state_dict(ckpt["unet_state_dict"])
        self.router.load_state_dict(ckpt["router_state_dict"])
        self.sam2.evidential_head.load_state_dict(
            ckpt["evid_head_state_dict"]
        )
        if "levelset_config" in ckpt:
            self.evolver.update_config(**ckpt["levelset_config"])
        log.info("Pipeline checkpoint loaded: epoch=%d  dice=%.4f  ece=%.4f",
                 ckpt.get("epoch", -1),
                 ckpt.get("val_dice", 0),
                 ckpt.get("val_ece", 0))

    # ── Main train() entry point ──────────────────────────────────────────────

    def train(self) -> TrainOutput:
        """
        Full bilevel training loop.

        Runs N_cycles × epochs_per_cycle inner epochs, with an outer
        update of variational parameters after each cycle.

        Returns TrainOutput with best checkpoint path and full history.
        """
        save_path = Path(self.config.save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        log_path  = Path(self.config.log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        self.config.save(str(save_path / "config.json"))

        log.info("=" * 58)
        log.info("UGVF-SEM  Training  (%d cycles × %d epochs)",
                 self.config.n_cycles, self.config.epochs_per_cycle)
        log.info("=" * 58)

        # ── Data loaders ──────────────────────────────────────────────────────
        train_loader, val_loader, test_loader = get_tile_loaders(
            data_root   = self.config.data_root,
            batch_size  = self.config.batch_size,
            seed        = self.config.seed,
            num_workers = self.config.num_workers,
            pin_memory  = (self.device.type == "cuda"),
        )

        # ── Optimiser and scheduler ───────────────────────────────────────────
        optimiser = self._get_optimiser()
        scheduler = ReduceLROnPlateau(
            optimiser, mode="max", factor=0.5,
            patience=self.config.lr_patience, min_lr=1e-7,
        )

        writer = None
        if SummaryWriter is not None:
            writer = SummaryWriter(log_dir=str(log_path))
        else:
            log.warning(
                "TensorBoard is not installed; training logs will be disabled."
            )

        best_dice  = 0.0
        best_epoch = 0
        es_counter = 0
        ckpt_path  = str(save_path / "best_pipeline.pt")

        train_history: List[Dict] = []
        val_history:   List[Dict] = []
        t0 = time.time()
        global_epoch = 0

        # ── Bilevel loop ──────────────────────────────────────────────────────
        for cycle in range(self.config.n_cycles):
            log.info("\n── Cycle %d/%d ─────────────────────────────────",
                     cycle + 1, self.config.n_cycles)

            for local_ep in range(self.config.epochs_per_cycle):
                global_epoch += 1

                t_metrics = self._train_epoch(train_loader, optimiser,
                                              epoch=global_epoch)
                v_metrics = self._val_epoch(val_loader, epoch=global_epoch)
                scheduler.step(v_metrics["dice"])

                train_history.append({**t_metrics, "epoch": global_epoch})
                val_history.append(  {**v_metrics, "epoch": global_epoch})

                if writer is not None:
                    writer.add_scalars("loss", {"train": t_metrics["loss"],
                                                "val":   v_metrics["loss"]},
                                       global_epoch)
                    writer.add_scalars("dice", {"train": t_metrics["dice"],
                                                "val":   v_metrics["dice"]},
                                       global_epoch)
                    writer.add_scalar("ece/val",  v_metrics["ece"],  global_epoch)
                    writer.add_scalar("beta",
                                      float(self.router.beta.item()), global_epoch)

                log.info(
                    "  ep%4d | train dice=%.4f loss=%.4f | "
                    "val dice=%.4f ece=%.4f | β=%.3f",
                    global_epoch,
                    t_metrics["dice"], t_metrics["loss"],
                    v_metrics["dice"], v_metrics["ece"],
                    float(self.router.beta.item()),
                )

                # Checkpoint
                if v_metrics["dice"] > best_dice:
                    best_dice  = v_metrics["dice"]
                    best_epoch = global_epoch
                    es_counter = 0
                    self._save_checkpoint(
                        ckpt_path, global_epoch,
                        v_metrics["dice"], v_metrics["ece"],
                    )
                    log.info("  ✓ New best val Dice: %.4f", best_dice)
                else:
                    es_counter += 1
                    if es_counter >= self.config.es_patience:
                        log.info("  Early stopping at epoch %d", global_epoch)
                        break

            # ── Outer loop update ─────────────────────────────────────────────
            last_val = val_history[-1]
            self._outer_update(last_val)

        # ── Final evaluation ──────────────────────────────────────────────────
        log.info("\n── Final evaluation on test set ──────────────────────")
        self.load_checkpoint(ckpt_path)
        test_metrics = self._run_full_evaluation(test_loader)

        log.info("Test results:")
        for k, v in test_metrics.items():
            if isinstance(v, float) and v == v:
                log.info("  %-16s %.4f", k, v)

        summary = {
            "best_dice"   : best_dice,
            "best_epoch"  : best_epoch,
            "test_metrics": test_metrics,
            "total_epochs": global_epoch,
        }
        with open(save_path / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        writer.close()
        total_time = time.time() - t0
        log.info("\nTraining complete in %.1f s  (%.1f min)",
                 total_time, total_time / 60)

        return TrainOutput(
            best_dice       = best_dice,
            best_epoch      = best_epoch,
            test_metrics    = test_metrics,
            train_history   = train_history,
            val_history     = val_history,
            checkpoint_path = ckpt_path,
            total_time_s    = total_time,
        )

    # ── Evaluation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_full_evaluation(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> Dict[str, float]:
        """Evaluate on a DataLoader and return all metrics."""
        self.sam2.evidential_head.eval()
        self.unet.eval()
        self.router.eval()

        tracker = MetricTracker()

        for images, masks, _ in loader:
            blended, _ = self.forward_batch(images)
            tracker.update(
                blended.cpu().numpy(),
                masks.numpy(),
                threshold=0.5,
            )

        return tracker.compute()

    def evaluate(
        self,
        split: str = "test",
    ) -> Dict[str, float]:
        """
        Run evaluation on tiles (test) or hold-out (holdout).

        Parameters
        ----------
        split : 'test' (tile test set) or 'holdout' (unseen steel type)

        Returns
        -------
        dict of all metric values
        """
        if split == "holdout":
            loader = get_holdout_loader(
                self.config.data_root, num_workers=0
            )
        else:
            _, _, loader = get_tile_loaders(
                self.config.data_root,
                batch_size  = self.config.batch_size,
                num_workers = self.config.num_workers,
            )
        return self._run_full_evaluation(loader)

    # ── Single-image prediction ───────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self,
        image:         torch.Tensor,
        run_levelset:  bool = True,
    ) -> PredictOutput:
        """
        Full UGVF-SEM inference on a single SEM image.

        Parameters
        ----------
        image         : [1, H, W] or [1, 1, H, W]  float32 in [0, 1]
        run_levelset  : if True, run Stage 4 geometric refinement
                        (set False for faster inference without level-set)

        Returns
        -------
        PredictOutput — all intermediate and final maps

        Example
        -------
        >>> output = pipeline.predict(image_tensor)
        >>> mask   = output.mask   # [1,1,H,W]  binary carbide map
        >>> u      = output.u_composite  # uncertainty for quality check
        """
        self.sam2.evidential_head.eval()
        self.unet.eval()
        self.router.eval()

        if image.ndim == 3:
            image = image.unsqueeze(0)   # [1,1,H,W]

        if image.ndim == 4 and image.shape[0] > 1:
            outputs = [self.predict(image[i], run_levelset=run_levelset)
                       for i in range(image.shape[0])]
            return PredictOutput(
                mask           = torch.cat([o.mask for o in outputs], dim=0),
                probs_sam2     = torch.cat([o.probs_sam2 for o in outputs], dim=0),
                probs_unet     = torch.cat([o.probs_unet for o in outputs], dim=0),
                blended        = torch.cat([o.blended for o in outputs], dim=0),
                u_composite    = torch.cat([o.u_composite for o in outputs], dim=0),
                routing_weight = torch.cat([o.routing_weight for o in outputs], dim=0),
                phi_final      = torch.cat([o.phi_final for o in outputs], dim=0),
            )

        image = image.to(self.device)

        # Stage 1: YOLO (training-scale tiled detection on large images)
        boxes = None
        if self.detector is not None:
            try:
                det = self.detector.detect_auto(image)
                if det.has_detections:
                    order = det.scores.argsort(descending=True)
                    boxes = det.boxes[order]
            except Exception:
                boxes = None
        box = boxes[0] if boxes is not None else None   # gate uses presence

        # Stage 2: SAM2 (multi-prompt union; None -> grid fallback inside)
        sam2_img = image if image.shape[1] == 1 else image.mean(dim=1, keepdim=True)
        top_k = self.config.sam2_top_k if self.config.sam2_top_k > 0 else None
        r = self.sam2.predict_multi_box(sam2_img, boxes, top_k=top_k)

        # Stage 3: U-Net
        unet_in = image
        if self.unet.in_channels == 2 and image.shape[1] == 1:
            # Canonical z-score+stack (matches _load_tif training preprocessing)
            unet_in = inference_2ch_from_merged(image)
        elif self.unet.in_channels == 1 and image.shape[1] > 1:
            unet_in = image.mean(dim=1, keepdim=True)

        unet_logits = self.unet(unet_in)
        unet_probs  = torch.sigmoid(unet_logits)

        # Routing (prompt-level gate: no box -> U-Net direct, then level-set)
        routing = self.router(r.probs, unet_probs, r.u_composite)
        _pm = prompt_mask(box, 1, r.probs.device)
        if float(_pm.item()) < 0.5:
            log.info("Prompt gate: box=None -> U-Net direct (blend bypassed)")
        blended, gated_w = apply_prompt_gate(routing.blended, unet_probs,
                                             routing.weights, _pm)

        # Stage 4: Level-set
        if run_levelset:
            ls_img = image if image.shape[1] == 1 else image.mean(dim=1, keepdim=True)
            out  = self.evolver.evolve(blended, ls_img, r.u_composite)
            mask = out.mask
            phi  = out.phi_final
        else:
            mask = (blended >= 0.5).float()
            phi  = torch.zeros_like(blended)

        return PredictOutput(
            mask           = mask,
            probs_sam2     = r.probs,
            probs_unet     = unet_probs,
            blended        = blended,
            u_composite    = r.u_composite,
            routing_weight = gated_w,
            phi_final      = phi,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Factory functions
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(config: PipelineConfig) -> UGVFPipeline:
    """
    Build a UGVFPipeline from a PipelineConfig.

    This is the recommended way to create the pipeline.

    Example
    -------
    >>> config   = PipelineConfig(data_root="data", device="cuda")
    >>> pipeline = build_pipeline(config)
    >>> results  = pipeline.train()
    """
    return UGVFPipeline(config)


def load_pipeline(
    checkpoint_dir: str,
    device:         str = "auto",
) -> UGVFPipeline:
    """
    Load a trained pipeline from a checkpoint directory.

    Expects the directory to contain:
      best_pipeline.pt   — model weights
      config.json        — PipelineConfig

    Parameters
    ----------
    checkpoint_dir : directory created by pipeline.train()
    device         : torch device string

    Returns
    -------
    UGVFPipeline  with loaded weights, ready for inference
    """
    ckpt_dir = Path(checkpoint_dir)
    cfg_path  = ckpt_dir / "config.json"
    ckpt_path = ckpt_dir / "best_pipeline.pt"

    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {ckpt_dir}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"best_pipeline.pt not found in {ckpt_dir}")

    config = PipelineConfig.load(str(cfg_path))
    if device != "auto":
        config.device = device

    pipeline = UGVFPipeline(config)
    pipeline.load_checkpoint(str(ckpt_path))
    return pipeline


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    import tempfile, shutil

    print("=" * 58)
    print("UGVF-SEM  Pipeline Smoke Test")
    print("=" * 58)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    tmpdir = Path(tempfile.mkdtemp())

    cfg = PipelineConfig(
        data_root        = "data",
        device           = device,
        sam2_mock        = True,      # no real SAM2 needed
        use_yolo         = False,     # no YOLO weights in smoke test
        save_dir         = str(tmpdir / "checkpoints"),
        log_dir          = str(tmpdir / "logs"),
        results_dir      = str(tmpdir / "results"),
        batch_size       = 2,
        max_epochs       = 2,
        epochs_per_cycle = 2,
        n_cycles         = 1,
        levelset_T_max   = 5,
    )

    pipeline = build_pipeline(cfg)
    print(f"\n  Trainable params: {pipeline._count_trainable():,}")

    # ── forward_batch (no data loader needed) ─────────────────────────────────
    print("\n-- forward_batch  [B=2, 128x128] ---------------------")
    imgs = torch.rand(2, 1, 128, 128)
    gt   = (torch.rand(2, 1, 128, 128) > 0.95).float()

    blended, loss = pipeline.forward_batch(imgs, gt, epoch=1)
    assert blended.shape == (2, 1, 128, 128)
    assert loss is not None and loss.item() > 0
    assert blended.min() >= 0 and blended.max() <= 1
    print(f"  blended : {tuple(blended.shape)}  [{blended.min():.3f},{blended.max():.3f}]  [OK]")
    print(f"  loss    : {loss.item():.4f}  [OK]")

    # Backward pass
    loss.backward()
    print(f"  backward: OK [OK]")

    # ── predict() — single image ───────────────────────────────────────────────
    print("\n-- predict()  single image --------------------------")
    img    = torch.rand(1, 1, 128, 128)
    output = pipeline.predict(img, run_levelset=True)

    assert output.mask.shape          == (1, 1, 128, 128)
    assert output.probs_sam2.shape    == (1, 1, 128, 128)
    assert output.probs_unet.shape    == (1, 1, 128, 128)
    assert output.blended.shape       == (1, 1, 128, 128)
    assert output.u_composite.shape   == (1, 1, 128, 128)
    assert output.routing_weight.shape== (1, 1, 128, 128)
    assert set(output.mask.unique().tolist()).issubset({0.0, 1.0})
    print(f"  mask           : {tuple(output.mask.shape)}  [OK]")
    print(f"  probs_sam2     : {tuple(output.probs_sam2.shape)}  [OK]")
    print(f"  u_composite    : {tuple(output.u_composite.shape)}  [OK]")
    print(f"  routing_weight : {tuple(output.routing_weight.shape)}  [OK]")
    print(f"  {output.summary()}")

    # ── predict() without level-set ───────────────────────────────────────────
    print("\n-- predict()  no level-set --------------------------")
    output_nols = pipeline.predict(img, run_levelset=False)
    assert output_nols.mask.shape == (1, 1, 128, 128)
    print(f"  mask (no LS) : {tuple(output_nols.mask.shape)}  [OK]")

    # ── checkpoint save/load round-trip ───────────────────────────────────────
    print("\n-- Checkpoint round-trip ----------------------------")
    ckpt = str(tmpdir / "test_ckpt.pt")
    pipeline._save_checkpoint(ckpt, epoch=1, val_dice=0.92, val_ece=0.04)
    pipeline2 = build_pipeline(cfg)
    pipeline2.load_checkpoint(ckpt)
    out2 = pipeline2.predict(img, run_levelset=False)
    assert out2.mask.shape == (1, 1, 128, 128)
    print(f"  Saved and reloaded -- output shape {tuple(out2.mask.shape)}  [OK]")

    # ── Config save/load ──────────────────────────────────────────────────────
    print("\n-- Config serialisation -----------------------------")
    cfg_path = str(tmpdir / "cfg.json")
    cfg.save(cfg_path)
    cfg2 = PipelineConfig.load(cfg_path)
    assert cfg2.batch_size == cfg.batch_size
    assert cfg2.sam2_mock  == True
    print(f"  batch_size={cfg2.batch_size}  sam2_mock={cfg2.sam2_mock}  [OK]")

    # ── build_pipeline / load_pipeline factories ──────────────────────────────
    print("\n-- load_pipeline() factory --------------------------")
    # Save config and checkpoint to the expected locations
    ckpt_dir = tmpdir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    cfg.save(str(ckpt_dir / "config.json"))
    pipeline._save_checkpoint(str(ckpt_dir / "best_pipeline.pt"),
                               epoch=1, val_dice=0.92, val_ece=0.04)
    p3 = load_pipeline(str(ckpt_dir), device=device)
    assert p3 is not None
    print(f"  load_pipeline OK  trainable={p3._count_trainable():,}  [OK]")

    shutil.rmtree(tmpdir)

    print("\n" + "=" * 58)
    print("ALL TESTS PASSED [OK]")
    print("=" * 58)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    _smoke_test()
