"""
src/stage2_sam2/evidential_loss.py
==================================
Sensoy Evidential Deep Learning (EDL) Loss module for UGVF-SEM Stage 2.

Implements Bayes Risk loss under Dirichlet distribution, KL divergence penalty
toward uniform Dirichlet for incorrect evidence, and optional Dice loss for
class-imbalanced segmentation.

References:
  Sensoy et al. (2018). Evidential Deep Learning to Quantify
    Classification Uncertainty. NeurIPS.
  Kaiser et al. (2025). UncertainSAM. ICML.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SensoyEvidentialLoss(nn.Module):
    """
    Evidential Deep Learning (EDL) Loss following Sensoy et al. (NeurIPS 2018).

    Combines:
      1. Bayes Risk Loss (Mean Squared Error under Dirichlet distribution):
         L_mse = sum_k (y_k - p_hat_k)^2 + (p_hat_k * (1 - p_hat_k)) / (S + 1)
      2. KL Divergence Regularization toward uniform Dirichlet for incorrect classes:
         L_kl = KL( Dir(tilde_alpha) || Dir(1) )
         where tilde_alpha = y + (1 - y) * alpha
      3. Dice Loss on predicted probabilities p_hat for severe class imbalance.
    """

    def __init__(
        self,
        n_classes: int = 2,
        kl_weight: float = 0.2,
        dice_weight: float = 1.0,
        t_warmup: int = 20,
        loss_type: str = "mse",
    ):
        super().__init__()
        self.n_classes = n_classes
        self.kl_weight = kl_weight
        self.dice_weight = dice_weight
        self.t_warmup = t_warmup
        self.loss_type = loss_type

    def _kl_divergence(self, alpha_tilde: torch.Tensor) -> torch.Tensor:
        """Compute KL(Dir(alpha_tilde) || Dir(1))."""
        ones = torch.ones_like(alpha_tilde)
        S_tilde = alpha_tilde.sum(dim=1, keepdim=True)

        first_term = torch.lgamma(S_tilde).squeeze(1) - torch.lgamma(alpha_tilde).sum(dim=1)
        second_term = torch.lgamma(ones).sum(dim=1) - torch.lgamma(ones.sum(dim=1, keepdim=True)).squeeze(1)
        third_term = ((alpha_tilde - ones) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=1)

        kl = first_term + second_term + third_term
        return torch.clamp(kl.mean(), min=0.0)

    def forward(
        self,
        alpha: torch.Tensor,     # [B, K, H, W] Dirichlet concentration parameters (alpha_k > 1)
        y_onehot: torch.Tensor,  # [B, K, H, W] one-hot ground truth
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        S = alpha.sum(dim=1, keepdim=True)       # [B, 1, H, W] total evidence
        p_hat = alpha / S                         # [B, K, H, W] expected probabilities

        if self.loss_type == "mse":
            # Sensoy MSE Bayes Risk
            err = (y_onehot - p_hat) ** 2
            var = (p_hat * (1.0 - p_hat)) / (S + 1.0)
            loss_data = (err + var).sum(dim=1).mean()
        else:
            # Sensoy Log-likelihood / Digamma
            loss_data = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1).mean()

        # KL Regularization (punish evidence allocated to incorrect classes)
        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        alpha_tilde = torch.clamp(alpha_tilde, min=1.0)
        loss_kl = self._kl_divergence(alpha_tilde)

        lambda_kl = min(1.0, epoch / max(self.t_warmup, 1)) * self.kl_weight

        # Dice Loss on positive class (carbide)
        p_carbide = p_hat[:, 1:2, :, :]
        y_carbide = y_onehot[:, 1:2, :, :]
        intersection = (p_carbide * y_carbide).sum()
        dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (p_carbide.sum() + y_carbide.sum() + 1e-6)

        total_loss = loss_data + lambda_kl * loss_kl + self.dice_weight * dice_loss

        info = {
            "loss_data": float(loss_data.item()),
            "loss_kl": float(loss_kl.item()),
            "loss_dice": float(dice_loss.item()),
            "total_loss": float(total_loss.item()),
            "lambda_kl": float(lambda_kl),
            "mean_evidence_S": float(S.mean().item()),
            "min_evidence_S": float(S.min().item()),
            "max_evidence_S": float(S.max().item()),
        }
        return total_loss, info
