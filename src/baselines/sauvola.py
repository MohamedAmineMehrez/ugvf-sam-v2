"""
src/baselines/sauvola.py
========================
Sauvola adaptive thresholding baseline for SEM carbide segmentation.

Classical baseline per SegSEM (Chen et al. 2025) ref [18]:
  T(x,y) = mean(x,y) * (1 + k * (std(x,y)/R - 1))

No training required — pure inference on input tiles.
Parameter sweep (window_size, k) is done on the VAL split only.

Usage
-----
    from src.baselines.sauvola import SauvolaThreshold
    baseline = SauvolaThreshold(window_size=25, k=0.2)
    mask = baseline.predict(tile)  # [1, 128, 128] or [128, 128]
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class SauvolaThreshold(nn.Module):
    """
    Sauvola adaptive thresholding for binary segmentation.

    Parameters
    ----------
    window_size : int
        Half-size of the local window (actual window = 2*window_size+1).
        Default 25 → 51×51 window.
    k : float
        Sauvola parameter controlling threshold sensitivity.
        k=0 reduces to mean thresholding; k=0.2 is typical for SEM.
    R : float
        Dynamic range of standard deviation. Default 128 for [0,255] range.
    """

    def __init__(
        self,
        window_size: int = 25,
        k: float = 0.2,
        R: float = 128.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.k = k
        self.R = R

    def _sauvola_threshold(self, image: np.ndarray) -> np.ndarray:
        """
        Compute Sauvola threshold map for a single 2D image.

        Parameters
        ----------
        image : np.ndarray [H, W] float

        Returns
        -------
        np.ndarray [H, W] — binary mask (0/1)
        """
        from scipy.ndimage import uniform_filter

        # Scale to [0, 255] for the R parameter
        img = image.astype(np.float64)
        if img.max() <= 1.0:
            img = img * 255.0

        w = 2 * self.window_size + 1

        # Local mean and std
        local_mean = uniform_filter(img, size=w, mode="reflect")
        local_sq_mean = uniform_filter(img ** 2, size=w, mode="reflect")
        local_std = np.sqrt(np.maximum(local_sq_mean - local_mean ** 2, 0.0))

        # Sauvola threshold
        threshold = local_mean * (1.0 + self.k * (local_std / self.R - 1.0))

        return (image >= threshold).astype(np.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply Sauvola thresholding to a batch of tiles.

        Parameters
        ----------
        x : [B, C, H, W] — C channels (uses mean across channels)

        Returns
        -------
        [B, 1, H, W] — binary masks
        """
        if x.ndim == 4:
            B, C, H, W = x.shape
            # Average across channels for thresholding
            x_np = x.detach().cpu().float().mean(dim=1).numpy()
        elif x.ndim == 3:
            B, H, W = x.shape
            x_np = x.detach().cpu().float().numpy()
        else:
            x_np = x.detach().cpu().float().numpy()
            H, W = x_np.shape
            B = 1
            x_np = x_np.reshape(1, H, W)

        masks = np.zeros((B, 1, H, W), dtype=np.float32)
        for i in range(B):
            masks[i, 0] = self._sauvola_threshold(x_np[i])

        return torch.from_numpy(masks)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward()."""
        return self.forward(x)

    @staticmethod
    def sweep_parameters(
        val_loader,
        window_sizes: list = None,
        k_values: list = None,
    ) -> Tuple[int, float, dict]:
        """
        Sweep Sauvola parameters on the VAL split only.

        Returns (best_window_size, best_k, results_dict).
        """
        from src.utils.metrics import dice_score

        if window_sizes is None:
            window_sizes = [15, 25, 35, 51]
        if k_values is None:
            k_values = [0.1, 0.2, 0.3, 0.5]

        best_dice = 0.0
        best_ws = 25
        best_k = 0.2
        results = {}

        for ws in window_sizes:
            for k in k_values:
                model = SauvolaThreshold(window_size=ws, k=k)
                all_dice = []
                for images, masks, _ in val_loader:
                    pred = model(images)
                    d = dice_score(
                        pred.numpy(), masks.numpy(), threshold=None
                    )
                    all_dice.append(d)
                mean_dice = float(np.mean(all_dice))
                results[(ws, k)] = mean_dice
                log.info(f"Sauvola sweep: ws={ws}, k={k} → Dice={mean_dice:.4f}")

                if mean_dice > best_dice:
                    best_dice = mean_dice
                    best_ws = ws
                    best_k = k

        log.info(f"Sauvola sweep best: ws={best_ws}, k={best_k} → Dice={best_dice:.4f}")
        return best_ws, best_k, results
