"""
src/baselines/__init__.py
=========================
Baseline segmentation models for UGVF-SEM Table 2 comparison.

Baselines
---------
  SauvolaThreshold  — classical adaptive thresholding (no training)
  AttentionUNet     — U-Net with attention gates (Oktay et al. 2018)
  DeepLabV3Plus     — DeepLabV3+ with ResNet-18 encoder
  SegSEMReproduction — fine-tuned SAM2 + quality checks + Sauvola fallback
"""

from src.baselines.sauvola import SauvolaThreshold
from src.baselines.attention_unet import AttentionUNet
from src.baselines.deeplabv3plus import DeepLabV3Plus

__all__ = [
    "SauvolaThreshold",
    "AttentionUNet",
    "DeepLabV3Plus",
]
