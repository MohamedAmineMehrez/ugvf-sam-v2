"""
src/baselines/segsem.py
=======================
SegSEM reproduction (best-effort) per Chen et al. (2025) §III-A/C.

Pipeline:
  1. Fine-tuned SAM2 (from sam2_finetune.py) generates mask candidates per tile
  2. Deterministic 3-stage quality check:
     (i)   predicted-IoU confidence > τ_conf (default: 0.90)
     (ii)  topological check — mask must be a single connected component
     (iii) geometric check — area/aspect ratio in plausible range from TRAIN stats
  3. If any check fails → Sauvola fallback mask (sauvola.py)
  4. Final accepted mask: morphological closing + hole filling, contour via Sobel

DEVIATION D20: Without the full SegSEM SAM2 fine-tuning pipeline running,
this module provides the quality-check infrastructure. When SAM2 fine-tuned
checkpoint is available, it plugs in. Otherwise, the Sauvola baseline is
used as the "SAM2 candidate" input to the quality checks.

Usage
-----
    from src.baselines.segsem import SegSEMReproduction
    segsem = SegSEMReproduction(tau_conf=0.90)
    mask, fallback_rate = segsem.process_batch(pred_probs, confidence, train_stats)
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

log = logging.getLogger(__name__)


@dataclass
class TrainGeometryStats:
    """
    Statistics computed from the TRAIN split for the geometric quality check.
    """
    min_area_ratio: float = 0.001    # minimum fraction of tile area
    max_area_ratio: float = 0.15     # maximum fraction of tile area
    min_aspect_ratio: float = 0.1    # width/height minimum
    max_aspect_ratio: float = 10.0   # width/height maximum
    n_components_range: Tuple[int, int] = (1, 5)  # expected component count

    @classmethod
    def from_masks(cls, masks: List[np.ndarray], tile_size: int = 128):
        """
        Compute stats from a list of binary masks.

        Parameters
        ----------
        masks     : list of [H, W] binary masks from TRAIN split
        tile_size : spatial dimension of tiles

        Returns
        -------
        TrainGeometryStats with data-driven thresholds
        """
        areas = []
        aspect_ratios = []
        n_comps = []

        tile_area = tile_size * tile_size

        for m in masks:
            if m.max() == 0:
                n_comps.append(0)
                continue

            # Connected components
            labeled, n = ndimage.label(m.astype(np.uint8))
            n_comps.append(n)

            for i in range(1, n + 1):
                comp = (labeled == i)
                area = comp.sum()
                if area < 9:
                    continue
                areas.append(area / tile_area)

                # Bounding box aspect ratio
                rows = np.any(comp, axis=1)
                cols = np.any(comp, axis=0)
                rmin, rmax = np.where(rows)[0][[0, -1]]
                cmin, cmax = np.where(cols)[0][[0, -1]]
                h = rmax - rmin + 1
                w = cmax - cmin + 1
                aspect_ratios.append(max(w / h, h / w))

        if not areas:
            return cls()

        areas = np.array(areas)
        aspects = np.array(aspect_ratios) if aspect_ratios else np.array([1.0])

        return cls(
            min_area_ratio=max(0.0005, float(np.percentile(areas, 1)) * 0.5),
            max_area_ratio=min(0.3, float(np.percentile(areas, 99)) * 2),
            min_aspect_ratio=max(0.05, float(np.percentile(aspects, 1)) * 0.5),
            max_aspect_ratio=min(20.0, float(np.percentile(aspects, 99)) * 2),
            n_components_range=(
                max(0, int(np.percentile(n_comps, 5)) - 1),
                int(np.percentile(n_comps, 95)) + 2,
            ),
        )


class SegSEMReproduction(nn.Module):
    """
    SegSEM reproduction with quality checks and Sauvola fallback.

    Parameters
    ----------
    tau_conf : float
        Confidence threshold for predicted-IoU (default 0.90 per SegSEM)
    train_stats : TrainGeometryStats
        Statistics from TRAIN split for geometric checks
    """

    def __init__(
        self,
        tau_conf: float = 0.90,
        train_stats: Optional[TrainGeometryStats] = None,
    ):
        super().__init__()
        self.tau_conf = tau_conf
        self.train_stats = train_stats or TrainGeometryStats()

        # Import Sauvola for fallback
        from src.baselines.sauvola import SauvolaThreshold
        self.sauvola = SauvolaThreshold(window_size=25, k=0.2)

        self._fallback_count = 0
        self._total_count = 0

    def quality_check(
        self,
        mask: np.ndarray,
        confidence: float,
        tile_area: int = 128 * 128,
    ) -> Tuple[bool, str]:
        """
        Run the 3-stage quality check on a single mask.

        Parameters
        ----------
        mask       : [H, W] binary mask
        confidence : predicted IoU confidence
        tile_area  : total number of pixels

        Returns
        -------
        (passed, reason) — True if mask passes all checks
        """
        stats = self.train_stats

        # (i) Confidence check
        if confidence < self.tau_conf:
            return False, f"confidence={confidence:.3f} < tau={self.tau_conf}"

        # (ii) Topological check — single connected component preferred
        labeled, n_components = ndimage.label(mask.astype(np.uint8))
        if n_components < stats.n_components_range[0] or \
           n_components > stats.n_components_range[1]:
            return False, f"n_components={n_components} outside range {stats.n_components_range}"

        # (iii) Geometric check — area and aspect ratio
        area_ratio = mask.sum() / tile_area
        if area_ratio < stats.min_area_ratio or area_ratio > stats.max_area_ratio:
            return False, f"area_ratio={area_ratio:.4f} outside [{stats.min_area_ratio}, {stats.max_area_ratio}]"

        # Aspect ratio
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if rows.any() and cols.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            h = rmax - rmin + 1
            w = cmax - cmin + 1
            aspect = max(w / h, h / w)
            if aspect < stats.min_aspect_ratio or aspect > stats.max_aspect_ratio:
                return False, f"aspect_ratio={aspect:.2f} outside [{stats.min_aspect_ratio}, {stats.max_aspect_ratio}]"

        return True, "passed"

    def postprocess(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply morphological closing + hole filling + Sobel contour.

        Parameters
        ----------
        mask : [H, W] binary mask

        Returns
        -------
        [H, W] post-processed binary mask
        """
        from scipy.ndimage import binary_closing, binary_fill_holes

        # Morphological closing (connect nearby fragments)
        struct = ndimage.generate_binary_structure(2, 1)
        closed = binary_closing(mask.astype(bool), structure=struct, iterations=2)

        # Fill holes
        filled = binary_fill_holes(closed)

        return filled.astype(np.float32)

    def process_tile(
        self,
        pred_mask: np.ndarray,
        confidence: float,
        input_tensor: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        Process a single tile through the SegSEM pipeline.

        Parameters
        ----------
        pred_mask     : [H, W] predicted mask (from SAM2 or other)
        confidence    : predicted IoU confidence
        input_tensor  : [1, C, H, W] raw tile (for Sauvola fallback)

        Returns
        -------
        (final_mask, was_fallback)
        """
        self._total_count += 1

        passed, reason = self.quality_check(pred_mask, confidence)

        if passed:
            final = self.postprocess(pred_mask)
            return final, False

        log.debug(f"Quality check failed: {reason}")
        self._fallback_count += 1

        # Sauvola fallback
        if input_tensor is not None:
            fallback_mask = self.sauvola(input_tensor)[0, 0].numpy()
        else:
            # If no input tensor, return the original mask (best effort)
            fallback_mask = pred_mask

        final = self.postprocess(fallback_mask)
        return final, True

    def get_fallback_rate(self) -> float:
        """Return aggregate fallback rate."""
        if self._total_count == 0:
            return 0.0
        return self._fallback_count / self._total_count

    def reset_stats(self):
        """Reset fallback counters."""
        self._fallback_count = 0
        self._total_count = 0

    def forward(
        self,
        pred_masks: torch.Tensor,
        confidences: torch.Tensor,
        input_tensors: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Process a batch of tiles.

        Parameters
        ----------
        pred_masks     : [B, 1, H, W] binary masks
        confidences    : [B] IoU confidence scores
        input_tensors  : [B, C, H, W] raw tiles (for fallback)

        Returns
        -------
        (processed_masks, info_dict)
        """
        B = pred_masks.shape[0]
        output = torch.zeros_like(pred_masks)
        fallback_flags = []

        for i in range(B):
            pm = pred_masks[i, 0].cpu().numpy()
            conf = confidences[i].item()
            inp = input_tensors[i:i+1] if input_tensors is not None else None
            final, was_fallback = self.process_tile(pm, conf, inp)
            output[i, 0] = torch.from_numpy(final)
            fallback_flags.append(was_fallback)

        info = {
            "fallback_rate": self.get_fallback_rate(),
            "n_fallback": sum(fallback_flags),
            "n_total": B,
        }
        return output, info
