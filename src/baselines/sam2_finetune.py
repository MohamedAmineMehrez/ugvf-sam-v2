"""
src/baselines/sam2_finetune.py
==============================
SAM2 partial fine-tuning baseline following SegSEM (Chen et al. 2025) §III-B.

Protocol:
  - FREEZE mask decoder; fine-tune image encoder + prompt encoder only
  - Prompt: one randomly sampled point inside GT mask per training instance
  - Optimizer: AdamW, lr=1e-5
  - Early stopping well under 1,000 iterations (with 10 images: ~100-300)
  - Loss: best-effort SegSEM custom loss

DEVIATION D17: Full encoder fine-tuning on 10 images risks catastrophic
overfitting. If this happens, fall back to LoRA adapters (rank 4) on the
image encoder and log as deviation.

DEVIATION D18: EPE (Expected Pixel Error) term requires per-pixel flow
estimation not available at tile level — implement 3 of 4 loss terms:
L = L_segIoU + λ_IoU·R_IoU − λ_count·P_count. Log as deviation.

DEVIATION D19: With only 10 training images, early stopping is expected
to trigger much sooner than 1k iterations. Typical: 50-200 iterations.

Usage
-----
    from src.baselines.sam2_finetune import SAM2FineTuner
    tuner = SAM2FineTuner(device="cuda")
    tuner.finetune(train_loader, val_loader)
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


@dataclass
class SegSEMLossConfig:
    """Hyperparameters for the SegSEM custom loss."""
    lambda_iou: float = 1.0
    lambda_count: float = 0.1
    lambda_epe: float = 0.0  # DEVIATION D18: set to 0 (not implemented)


class SegSEMLoss(nn.Module):
    """
    Best-effort SegSEM loss (Chen et al. 2025).

    L = L_segIoU + λ_IoU · R_IoU − λ_count · P_count

    DEVIATION D18: EPE term omitted (requires optical flow-like per-pixel
    correspondence not available at tile level).

    Components:
      L_segIoU : 1 - IoU of predicted mask vs GT (differentiable approx)
      R_IoU   : reward for high IoU — encourages confident correct predictions
      P_count : penalty for wrong connected-component count
    """

    def __init__(self, cfg: SegSEMLossConfig = None):
        super().__init__()
        self.cfg = cfg or SegSEMLossConfig()

    def forward(
        self,
        pred_probs: torch.Tensor,
        gt: torch.Tensor,
        pred_iou: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Parameters
        ----------
        pred_probs : [B, 1, H, W] predicted probabilities
        gt         : [B, 1, H, W] binary GT mask
        pred_iou   : [B] predicted IoU confidence (optional)

        Returns
        -------
        (total_loss, info_dict)
        """
        # L_segIoU: 1 - differentiable IoU
        smooth = 1e-6
        intersection = (pred_probs * gt).sum(dim=(-2, -1))
        union = pred_probs.sum(dim=(-2, -1)) + gt.sum(dim=(-2, -1)) - intersection
        iou = (intersection + smooth) / (union + smooth)
        l_segiou = (1.0 - iou).mean()

        # R_IoU: reward for high IoU (subtract from loss to incentivize)
        if pred_iou is not None:
            r_iou = pred_iou.mean()
        else:
            r_iou = iou.mean()
        r_iou_term = self.cfg.lambda_iou * r_iou

        # P_count: penalty for wrong number of connected components
        # Approximate: penalize variance in predicted foreground area
        pred_area = pred_probs.mean(dim=(-2, -1))
        gt_area = gt.mean(dim=(-2, -1))
        p_count = F.mse_loss(pred_area, gt_area)

        total = l_segiou - r_iou_term + self.cfg.lambda_count * p_count

        info = {
            "l_segiou": float(l_segiou.item()),
            "r_iou": float(r_iou_term.item()),
            "p_count": float(p_count.item()),
            "mean_iou": float(iou.mean().item()),
            "total": float(total.item()),
        }
        return total, info


def sample_point_in_mask(
    mask: torch.Tensor,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[int, int]:
    """
    Sample a random point inside a binary mask.

    Parameters
    ----------
    mask : [H, W] binary tensor
    rng  : random state for reproducibility

    Returns
    -------
    (row, col) — coordinates of a foreground pixel
    """
    if rng is None:
        rng = np.random.RandomState()

    fg_indices = torch.nonzero(mask.flatten(), as_tuple=False)
    if len(fg_indices) == 0:
        # Fallback: center of the mask
        H, W = mask.shape
        return H // 2, W // 2

    idx = rng.randint(0, len(fg_indices))
    flat_idx = fg_indices[idx].item()
    row, col = divmod(flat_idx, mask.shape[-1])
    return row, col
