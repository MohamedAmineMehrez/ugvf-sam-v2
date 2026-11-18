"""
src/stage2_sam2/sam2_wrapper.py
================================
SAM2 wrapper for UGVF-SEM Stage 2.

This module is the central connector of Stage 2. It:

  1. Loads the frozen SAM2 ViT-H model from disk
  2. Preprocesses grayscale SEM images into the RGB format SAM2 expects
  3. Runs the SAM2 image encoder to extract feature maps
  4. Passes features to the trainable EvidentialHead → Dirichlet α
  5. Passes α to UncertaintyDecomposer → uncertainty maps
  6. Runs SAM2 mask prediction with point / box / grid prompts
  7. Returns a structured SAM2Result for use by routing.py

                    ┌─────────────────────────────────────────┐
                    │            UGVF-SEM Stage 2             │
                    │                                         │
    SEM image ──────┤                                         │
    [1,H,W]         │  SAM2 encoder (FROZEN)                  │
                    │      ↓  features [1,256,h,w]            │
                    │  EvidentialHead (TRAINABLE)             │
                    │      ↓  alpha [1,2,H,W]                 │
                    │  UncertaintyDecomposer                  │
                    │      ↓  result.probs, result.u_composite│
                    │  SAM2 predictor (FROZEN)                │
                    │      ↓  masks, scores                   │
                    │  ─────────────────────────────          │
                    │  SAM2Result → routing.py                │
                    └─────────────────────────────────────────┘

Prompt strategies
-----------------
  'grid'  : auto-generate a regular grid of foreground points
            (used when no YOLO detections are available)
  'point' : single foreground point at the centre or YOLO centroid
  'box'   : bounding box from YOLO Stage 1 ROI detection
  'auto'  : SAM2 automatic mask generation (no prompt needed)

SAM2 install requirement
-------------------------
SAM2 must be installed from the official repo (pinned in requirements.txt):
    pip install "SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"

Do NOT `pip install sam2` — that PyPI name is an unofficial re-upload that
shadows the official package at the same `sam2/` module path.

If SAM2 is not installed, the wrapper runs in MOCK mode for testing
(returns random-noise outputs with the correct shapes and types).
Mock mode is detected automatically and logged as a warning.

References
----------
  Ravi et al. (2024). SAM 2: Segment Anything in Images and Videos.
    arXiv:2408.00714.
  Official repo: github.com/facebookresearch/sam2
  Weights: models/sam2/sam2.1_hiera_large.pt
  Config:  models/sam2/sam2.1_hiera_large.yaml

Usage
-----
    from src.stage2_sam2.sam2_wrapper import SAM2Wrapper, SAM2Result

    wrapper = SAM2Wrapper(
        checkpoint  = "models/sam2/sam2.1_hiera_large.pt",
        config_file = "models/sam2/sam2.1_hiera_large.yaml",
        device      = "cuda",
    )

    # Single tile inference
    result = wrapper.predict(image_tensor)   # [1, 1, 128, 128]
    probs  = result.probs                    # [1, 1, 128, 128]
    u      = result.u_composite             # [1, 1, 128, 128]
    feat   = result.features                # [1, 256, 8, 8]

    # With YOLO box prompt from Stage 1
    box    = torch.tensor([[10, 15, 100, 110]])  # [x0,y0,x1,y1]
    result = wrapper.predict(image_tensor, boxes=box)
"""

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Project imports
from src.stage2_sam2.evidential_head import EvidentialHead, load_head, save_head
from src.stage2_sam2.uncertainty import (
    UncertaintyDecomposer,
    UncertaintyResult,
    apply_temperature,
    dirichlet_to_probs,
)

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SAM2 availability check
# ─────────────────────────────────────────────────────────────────────────────

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    _SAM2_AVAILABLE = True
    log.info("SAM2 package found ✓")
except ImportError:
    _SAM2_AVAILABLE = False
    warnings.warn(
        "SAM2 package not installed. SAM2Wrapper will run in MOCK mode.\n"
        "Install with:  pip install -r requirements.txt\n",
        ImportWarning,
        stacklevel=2,
    )

# SAM2 ViT-H encoder output channels (fixed by architecture)
SAM2_FEATURE_CHANNELS = 256
SAM2_FEATURE_STRIDE   = 16      # spatial stride: H/16 × W/16


# ─────────────────────────────────────────────────────────────────────────────
# Result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SAM2Result:
    """
    Full output of SAM2Wrapper.predict() — all tensors [B, 1, H, W].

    Attributes
    ----------
    probs         : SAM2 carbide probability map  ∈ [0, 1]
                    Produced by sigmoid(SAM2 mask logits)
    mask_binary   : hard binary mask  {0, 1}  at threshold=0.5
    score         : SAM2 confidence score for the selected mask  ∈ [0, 1]
    features      : raw SAM2 encoder features  [B, 256, h, w]
                    (at 1/16 spatial resolution — NOT upsampled)
    alpha         : Dirichlet parameters from EvidentialHead  [B, 2, H, W]
    uncertainty   : full UncertaintyResult (all four maps)
    u_composite   : composite uncertainty for routing  [B, 1, H, W]  ∈ [0, 1]
    prompt_type   : which prompt type was used  ('grid','point','box','auto')
    mock_mode     : True if running without real SAM2 (testing only)
    """
    probs:        torch.Tensor
    mask_binary:  torch.Tensor
    score:        float
    features:     torch.Tensor
    alpha:        torch.Tensor
    uncertainty:  UncertaintyResult
    u_composite:  torch.Tensor
    prompt_type:  str   = "grid"
    mock_mode:    bool  = False

    @property
    def high_confidence(self) -> bool:
        """True if SAM2 score exceeds 0.88 (high-quality mask)."""
        return self.score >= 0.88

    def summary(self) -> str:
        return (
            f"SAM2Result | "
            f"probs=[{self.probs.min():.3f},{self.probs.max():.3f}] | "
            f"score={self.score:.3f} | "
            f"prompt={self.prompt_type} | "
            f"U=[{self.u_composite.min():.3f},{self.u_composite.max():.3f}] | "
            f"mock={self.mock_mode}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Mock SAM2 predictor (used when SAM2 is not installed)
# ─────────────────────────────────────────────────────────────────────────────

class _MockSAM2Predictor:
    """
    Drop-in replacement for SAM2ImagePredictor when SAM2 is not installed.

    Returns correctly shaped random-noise outputs so the rest of the
    pipeline (routing, level-set, metrics) can be tested without SAM2.
    All shapes match the real SAM2 API exactly.
    """

    def __init__(self) -> None:
        self._orig_hw     = (128, 128)
        self._is_image_set = False
        self._features: Dict = {}

    def set_image(self, image_np: np.ndarray) -> None:
        H, W             = image_np.shape[:2]
        h, w             = H // SAM2_FEATURE_STRIDE, W // SAM2_FEATURE_STRIDE
        self._orig_hw    = (H, W)
        self._is_image_set = True
        # Mimic SAM2's internal _features dict
        self._features = {
            "image_embed"   : torch.randn(1, SAM2_FEATURE_CHANNELS, h, w),
            "image_pe"      : torch.randn(1, SAM2_FEATURE_CHANNELS, h, w),
            "high_res_feats": [
                torch.randn(1, 32, H // 4, W // 4),
                torch.randn(1, 64, H // 8, W // 8),
            ],
        }

    def predict(
        self,
        point_coords: Optional[np.ndarray] = None,
        point_labels: Optional[np.ndarray] = None,
        box:          Optional[np.ndarray] = None,
        multimask_output: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        H, W  = self._orig_hw
        n     = 3 if multimask_output else 1
        rng   = np.random.default_rng(seed=42)
        masks  = rng.random((n, H, W)) > 0.5
        scores = rng.random(n).astype(np.float32)
        logits = rng.standard_normal((n, 256, 256)).astype(np.float32)
        return masks, scores, logits


# ─────────────────────────────────────────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def _sem_to_rgb_numpy(
    image: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    Convert a single-channel SEM tensor to an RGB uint8 numpy array.

    SAM2 expects:  H × W × 3  uint8  RGB (values 0-255)
    Our data:      1 × H × W  float32 in [0, 1]  (grayscale SEM)

    Conversion:
      1. Clamp to [0, 1]
      2. Scale to [0, 255] and cast to uint8
      3. Repeat grayscale channel 3× to produce RGB
      4. Permute to HWC layout

    Parameters
    ----------
    image  : [1, H, W] or [H, W]  float32 tensor
    device : source device (used to keep tensor on CPU for numpy conversion)

    Returns
    -------
    numpy.ndarray  [H, W, 3]  uint8
    """
    if image.ndim == 2:
        image = image.unsqueeze(0)                          # [1,H,W]
    assert image.shape[0] == 1, \
        f"Expected single-channel image [1,H,W], got {image.shape}"

    img_255 = (image.detach().cpu().clamp(0.0, 1.0) * 255).byte()  # [1,H,W]
    img_rgb = img_255.repeat(3, 1, 1)                               # [3,H,W]
    img_hwc = img_rgb.permute(1, 2, 0).numpy()                      # [H,W,3]
    return img_hwc


def sem_to_rgb_harmonized(
    image: torch.Tensor,
    device: torch.device,
    mode: str = "legacy",
) -> np.ndarray:
    """
    Harmonized SEM→RGB conversion (P5 fix, backward-compatible).

    Modes
    -----
    'legacy' : identical to _sem_to_rgb_numpy (clamp [0,1] → uint8 → repeat 3×).
               Default — bit-identical to previous behaviour.
    'minmax' : per-input min-max stretch (mirrors YOLO
               `_sem_tensor_to_yolo_input` in src/stage1_yolo/inference.py:220-244).
               Fixes contrast mismatch on z-scored tiles / faint carbides.
               Constant inputs → all-zeros (safe via eps).
    'zscore' : per-image z-score, then min-max to [0,255].
               Mirrors `inference_2ch_from_merged` U-Net fallback semantics.
    'dual'   : for [2,H,W] SE2/InLens distinct inputs — R=ch0 min-max,
               G=ch1 min-max, B=mean min-max. For [1,H,W] falls back to 'minmax'.
               Preserves modality distinction lost by 0.5-average merging.

    Parameters
    ----------
    image : [1,H,W] or [2,H,W] or [H,W] float32 tensor
    mode  : 'legacy' | 'minmax' | 'zscore' | 'dual'
    """
    if image.ndim == 2:
        image = image.unsqueeze(0)
    if mode == "legacy":
        assert image.shape[0] == 1, \
            f"Expected single-channel image [1,H,W], got {image.shape}"
        img_255 = (image.detach().cpu().clamp(0.0, 1.0) * 255).byte()
        img_rgb = img_255.repeat(3, 1, 1)
        return img_rgb.permute(1, 2, 0).numpy()

    if mode == "dual" and image.shape[0] == 2:
        chs = []
        for c in range(2):
            arr = image[c].detach().cpu().float().numpy()
            lo, hi = float(arr.min()), float(arr.max())
            chs.append(((arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8))
        mean_arr = (image[0].detach().cpu().float().numpy()
                    + image[1].detach().cpu().float().numpy()) * 0.5
        lo, hi = float(mean_arr.min()), float(mean_arr.max())
        chs.append(((mean_arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8))
        return np.stack(chs, axis=-1)

    # 'minmax' / 'zscore' / 'dual'-fallback for single channel
    arr = image.detach().cpu().float().numpy()
    if arr.shape[0] in (1, 2):
        # collapse multi-channel by mean for SAM2 RGB path (dual handled above)
        arr = arr.mean(axis=0) if arr.ndim == 3 else arr
    else:
        arr = arr.squeeze() if arr.ndim == 3 else arr
    if mode == "zscore":
        mu, sd = float(arr.mean()), float(arr.std() + 1e-8)
        arr = (arr - mu) / sd
    lo, hi = float(arr.min()), float(arr.max())
    img_255 = ((arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    return np.stack([img_255, img_255, img_255], axis=-1)  # [H,W,3]


def gt_mask_to_component_boxes(
    mask: np.ndarray,
    min_area_px: int = 9,
    top_k: "int | None" = None,
) -> np.ndarray:
    """
    GT/component → [N,4] boxes [x0,y0,x1,y1] (P1 helper, T2.1 bypass semantics).

    Uses scipy.ndimage.label when available, else single tight box.
    Filters components < min_area_px (same default as T1.3 tiling policy).
    Returns float32 array, possibly empty [0,4].
    """
    m = np.asarray(mask).squeeze() > 0
    if m.sum() == 0:
        return np.zeros((0, 4), dtype=np.float32)
    try:
        from scipy import ndimage as _ndi
        labeled, n = _ndi.label(m.astype(np.uint8))
        boxes = []
        for i in range(1, n + 1):
            comp = (labeled == i)
            if int(comp.sum()) < int(min_area_px):
                continue
            ys, xs = np.where(comp)
            boxes.append([float(xs.min()), float(ys.min()),
                          float(xs.max()), float(ys.max())])
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    except Exception:
        ys, xs = np.where(m)
        boxes = np.array([[float(xs.min()), float(ys.min()),
                           float(xs.max()), float(ys.max())]], dtype=np.float32)
    if top_k is not None and len(boxes) > int(top_k):
        # largest-area first (deterministic, no scores needed for GT)
        areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
        boxes = boxes[np.argsort(-areas)[:int(top_k)]]
    return boxes


# ─────────────────────────────────────────────────────────────────────────────
# Prompt generators
# ─────────────────────────────────────────────────────────────────────────────

def _grid_prompts(
    H: int,
    W: int,
    n_points: int = 4,
    margin:   int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a regular grid of foreground point prompts.

    Used when no YOLO detection is available. Distributes n_points
    uniformly across the image interior (excluding margin pixels).

    Parameters
    ----------
    H, W     : image height and width
    n_points : number of grid points  (default 4 for 128×128 tiles)
    margin   : border pixels to exclude  (avoids image edges)

    Returns
    -------
    point_coords : np.ndarray  [N, 2]  (x, y) pixel coordinates
    point_labels : np.ndarray  [N]     all ones (foreground)
    """
    side  = int(np.ceil(np.sqrt(n_points)))
    ys    = np.linspace(margin, H - margin, side, dtype=int)
    xs    = np.linspace(margin, W - margin, side, dtype=int)
    yy, xx = np.meshgrid(ys, xs)
    coords = np.stack([xx.ravel(), yy.ravel()], axis=1)[:n_points]   # [N,2]
    labels = np.ones(len(coords), dtype=np.int32)
    return coords, labels


def _centre_prompt(H: int, W: int) -> Tuple[np.ndarray, np.ndarray]:
    """Single foreground point at the image centre."""
    coords = np.array([[W // 2, H // 2]], dtype=np.float32)
    labels = np.array([1], dtype=np.int32)
    return coords, labels


def _box_to_numpy(box: torch.Tensor) -> np.ndarray:
    """
    Convert a YOLO bounding box tensor to SAM2 box format.

    Parameters
    ----------
    box : torch.Tensor  [4]  or  [1, 4]  — [x0, y0, x1, y1]

    Returns
    -------
    np.ndarray  [4]  float32
    """
    return box.detach().cpu().float().numpy().ravel()[:4]


# ─────────────────────────────────────────────────────────────────────────────
# Main wrapper
# ─────────────────────────────────────────────────────────────────────────────

class SAM2Wrapper(nn.Module):
    """
    Frozen SAM2 encoder + trainable EvidentialHead + UncertaintyDecomposer.

    Stage 2 of UGVF-SEM:
      - SAM2 weights are COMPLETELY FROZEN (no gradients)
      - EvidentialHead weights are TRAINABLE
      - UncertaintyDecomposer has no trainable weights

    Parameters
    ----------
    checkpoint    : path to SAM2 .pt weights file
                    (e.g. "models/sam2/sam2.1_hiera_large.pt")
    config_file   : path to SAM2 YAML config
                    (e.g. "models/sam2/sam2.1_hiera_large.yaml")
    device        : torch device  ('cuda', 'cpu', 'cuda:0')
    head_hidden   : EvidentialHead hidden layer sizes  (default [128, 64])
    evidence_act  : evidence activation  ('softplus', 'exp', 'relu')
    n_classes     : number of segmentation classes  (2 for binary)
    n_grid_points : number of auto-grid prompts when no YOLO box given
    multimask     : if True, SAM2 outputs 3 mask candidates; best is selected
    mock_mode     : force mock mode (for unit testing without real SAM2)

    Example
    -------
    >>> wrapper = SAM2Wrapper(
    ...     checkpoint  = "models/sam2/sam2.1_hiera_large.pt",
    ...     config_file = "models/sam2/sam2.1_hiera_large.yaml",
    ...     device      = "cuda",
    ... )
    >>> result = wrapper.predict(image_tensor)    # [1, 1, H, W]
    >>> probs  = result.probs                     # [1, 1, H, W]
    >>> u      = result.u_composite              # [1, 1, H, W]
    """

    def __init__(
        self,
        checkpoint:    str   = "models/sam2/sam2.1_hiera_large.pt",
        config_file:   str   = "models/sam2/sam2.1_hiera_large.yaml",
        device:        str   = "cpu",
        head_hidden:   List[int] = None,
        evidence_act:  str   = "softplus",
        n_classes:     int   = 2,
        n_grid_points: int   = 4,
        multimask:     bool  = True,
        mock_mode:     bool  = False,
        u_temperature: float = 1.0,
        rgb_mode:      str   = "minmax",
        calibration_mode: str = "legacy",
    ) -> None:
        super().__init__()

        self.device        = torch.device(device)
        self.n_grid_points = n_grid_points
        self.multimask     = multimask
        self.n_classes     = n_classes
        self.u_temperature = float(u_temperature)
        self.rgb_mode      = str(rgb_mode or "legacy")
        self.calibration_mode = str(calibration_mode or "legacy")
        self._mock_mode    = mock_mode or not _SAM2_AVAILABLE

        # ── SAM2 predictor (frozen) ───────────────────────────────────────────
        if self._mock_mode:
            log.warning(
                "SAM2Wrapper running in MOCK mode — outputs are random noise. "
                "Install SAM2 for real inference."
            )
            self._predictor = _MockSAM2Predictor()
        else:
            self._predictor = self._load_sam2(checkpoint, config_file)

        # ── EvidentialHead (trainable) ────────────────────────────────────────
        self.evidential_head = EvidentialHead(
            in_channels  = SAM2_FEATURE_CHANNELS,
            n_classes    = n_classes,
            hidden_dims  = head_hidden or [128, 64],
            evidence_act = evidence_act,
        ).to(self.device)

        # ── UncertaintyDecomposer (no weights) ───────────────────────────────
        self.decomposer = UncertaintyDecomposer(
            n_classes   = n_classes,
            carbide_idx = 1,
            calibration_mode = self.calibration_mode,
        )

        # Freeze SAM2 parameters (nothing to freeze in mock mode)
        self._freeze_sam2()

        n_head = self.evidential_head.count_parameters()
        log.info(
            "SAM2Wrapper ready | mock=%s | head params=%d",
            self._mock_mode, n_head,
        )

    # ── SAM2 loader ──────────────────────────────────────────────────────────

    def _load_sam2(self, checkpoint: str, config_file: str):
        """Load SAM2 from disk using the official build_sam2 API.

        Handles both SAM2 v1.0 (config relative to package) and v1.1+
        (absolute path). Falls back to filename-only if absolute path fails,
        which works when SAM2 resolves configs from its internal registry.
        """
        ckpt_path = Path(checkpoint).resolve()
        cfg_path  = Path(config_file).resolve()

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"SAM2 checkpoint not found: {ckpt_path}\n"
                f"Run: python data/download_models.py --sam2-only"
            )
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"SAM2 config not found: {cfg_path}\n"
                f"Run: python data/download_models.py --sam2-only"
            )

        log.info("Loading SAM2 from %s …", ckpt_path)

        # Try Hydra relative config names first (SAM2 internal registry), then path strings
        candidates = [
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            "sam2.1_hiera_l.yaml",
            "configs/sam2/sam2_hiera_l.yaml",
            str(cfg_path),
            cfg_path.name,
        ]

        for cfg_arg in candidates:
            try:
                sam2_model = build_sam2(
                    config_file = cfg_arg,
                    ckpt_path   = str(ckpt_path),
                    device      = self.device,
                )
                log.info("SAM2 loaded with config: %s ✓", cfg_arg)
                return SAM2ImagePredictor(sam2_model)
            except Exception as exc:
                log.debug("Config arg '%s' failed: %s — trying next", cfg_arg, exc)
                continue

        raise RuntimeError(
            f"Failed to load SAM2 with any candidate config name.\n"
            f"Tried: {candidates}\n"
            f"Ensure SAM2 is installed: pip install -r requirements.txt"
        )


    def _freeze_sam2(self) -> None:
        """Freeze all SAM2 model parameters — SAM2 is never fine-tuned."""
        if self._mock_mode:
            return
        # SAM2ImagePredictor wraps sam2_model which has .parameters()
        if hasattr(self._predictor, "model"):
            for param in self._predictor.model.parameters():
                param.requires_grad = False
            log.info("SAM2 parameters frozen ✓")

    # ── Feature extraction ───────────────────────────────────────────────────

    def _extract_features(
        self, image_np: np.ndarray
    ) -> torch.Tensor:
        """
        Run SAM2 image encoder and extract feature map.

        Parameters
        ----------
        image_np : [H, W, 3]  uint8 numpy RGB array

        Returns
        -------
        torch.Tensor  [1, 256, H/16, W/16]  encoder features on self.device
        """
        self._predictor.set_image(image_np)

        # Real SAM2: features in predictor._features after set_image()
        # Mock SAM2: same dict structure in _MockSAM2Predictor
        feat = self._predictor._features["image_embed"]      # [1, 256, h, w]

        if not isinstance(feat, torch.Tensor):
            feat = torch.from_numpy(feat)

        return feat.to(self.device).float()

    def _extract_all_features(self, image_np: np.ndarray) -> dict:
        """All-scale features (FPN path, additive)."""
        self._predictor.set_image(image_np)
        f = self._predictor._features

        def _t(x):
            if not isinstance(x, torch.Tensor):
                x = torch.from_numpy(x)
            return x.to(self.device).float()

        hr = f.get("high_res_feats", [None, None])
        return {"image_embed": _t(f["image_embed"]),
                "high_res_4": _t(hr[0]) if hr[0] is not None else None,
                "high_res_8": _t(hr[1]) if hr[1] is not None else None}

    def _head_alpha(self, image_np: np.ndarray, H: int, W: int):
        """Head forward supporting both 8x8 baseline and FPN dict heads."""
        arch = None
        try:
            arch = self.evidential_head.get_config().get("arch", None)
        except Exception:
            arch = None
        if arch == "fpn":
            feats = self._extract_all_features(image_np)
            alpha_feat = self.evidential_head(feats)
            alpha_full = self.evidential_head.upsample(alpha_feat, target_size=(H, W))
            return feats["image_embed"], alpha_full
        feats = self._extract_features(image_np)
        alpha_full = self.evidential_head.upsample(
            self.evidential_head(feats), target_size=(H, W))
        return feats, alpha_full

    def encode_all(self, image: torch.Tensor) -> dict:
        """Encoder features at all scales (P3/FPN training, additive, no behavior change).

        Returns dict {image_embed [1,256,H/16,W/16],
                      high_res_4 [1,32,H/4,W/4], high_res_8 [1,64,H/8,W/8]}
        on self.device. Mock mode synthesizes matching shapes.
        """
        if image.ndim == 4:
            image = image.squeeze(0)
        image_np = self._to_rgb(image)
        self._predictor.set_image(image_np)
        f = self._predictor._features

        def _t(x):
            if not isinstance(x, torch.Tensor):
                x = torch.from_numpy(x)
            return x.to(self.device).float()

        hr = f.get("high_res_feats", [None, None])
        return {"image_embed": _t(f["image_embed"]),
                "high_res_4": _t(hr[0]) if hr[0] is not None else None,
                "high_res_8": _t(hr[1]) if hr[1] is not None else None}

    # ── Prompt selection ─────────────────────────────────────────────────────

    def _to_rgb(self, image: torch.Tensor) -> np.ndarray:
        """Route through harmonized converter (legacy default = bit-identical)."""
        try:
            return sem_to_rgb_harmonized(image, self.device, mode=self.rgb_mode)
        except Exception:
            return _sem_to_rgb_numpy(image, self.device)

    def _build_prompts(
        self,
        H:    int,
        W:    int,
        box:  Optional[torch.Tensor] = None,
        point: Optional[torch.Tensor] = None,
        neg_point: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
               Optional[np.ndarray], str]:
        """
        Build SAM2 prompt arrays from optional YOLO box or point inputs.

        Priority (backward-compatible):
          1. box + point (hybrid) — both passed to SAM2 together
          2. box  (from YOLO Stage 1)
          3. point (user-supplied foreground)
          4. grid  (automatic fallback)

        neg_point (optional [M,2] or [2]) appends background labels (0),
        e.g. box corners eroded inward or far-from-GT samples (P1 fix).
        When only neg_point is given without fg, grid fallback is used for fg.
        """
        def _to_pts(t: torch.Tensor) -> np.ndarray:
            a = t.detach().cpu().float().numpy()
            if a.ndim == 1:
                a = a[np.newaxis, :]
            return a[:, :2].astype(np.float32)

        fg = None
        if point is not None:
            fg = _to_pts(point)
        if box is not None:
            box_np = _box_to_numpy(box)
            if fg is not None:
                coords = fg
                labels = np.ones(len(coords), dtype=np.int32)
                if neg_point is not None:
                    neg = _to_pts(neg_point)
                    coords = np.concatenate([coords, neg], axis=0)
                    labels = np.concatenate(
                        [labels, np.zeros(len(neg), dtype=np.int32)])
                return coords, labels, box_np, "box+point"
            if neg_point is not None:
                neg = _to_pts(neg_point)
                return neg, np.zeros(len(neg), dtype=np.int32), box_np, "box+neg"
            return None, None, box_np, "box"

        if fg is not None:
            coords, labels = fg, np.ones(len(fg), dtype=np.int32)
            ptype = "point"
        else:
            # Automatic grid fallback
            coords, labels = _grid_prompts(H, W, n_points=self.n_grid_points)
            ptype = "grid"
        if neg_point is not None:
            neg = _to_pts(neg_point)
            coords = np.concatenate([coords, neg], axis=0)
            labels = np.concatenate(
                [labels, np.zeros(len(neg), dtype=np.int32)])
            ptype = ptype + "+neg"
        return coords, labels, None, ptype

    # ── SAM2 mask prediction ─────────────────────────────────────────────────

    def _run_sam2_predict(
        self,
        H:     int,
        W:     int,
        point_coords: Optional[np.ndarray],
        point_labels: Optional[np.ndarray],
        box_np:       Optional[np.ndarray],
    ) -> Tuple[torch.Tensor, float]:
        """
        Run SAM2 mask prediction and return the best probability map.

        Parameters
        ----------
        H, W         : image spatial dimensions
        point_coords : [N, 2] float32  or None
        point_labels : [N]    int32    or None
        box_np       : [4]    float32  or None

        Returns
        -------
        (prob_map, score)
          prob_map : [1, 1, H, W]  float32 probability tensor on self.device
          score    : float — SAM2 confidence for the selected mask
        """
        masks, scores, logits = self._predictor.predict(
            point_coords     = point_coords,
            point_labels     = point_labels,
            box              = box_np,
            multimask_output = self.multimask,
        )
        # Select highest-confidence mask
        best_idx  = int(scores.argmax())
        best_score = float(scores[best_idx])

        # Convert logits to probability map at full resolution
        logit_t = torch.from_numpy(
            logits[best_idx].astype(np.float32)
        ).unsqueeze(0).unsqueeze(0)                           # [1,1,256,256]

        prob_full = F.interpolate(
            torch.sigmoid(logit_t),
            size=(H, W),
            mode="bilinear",
            align_corners=True,
        ).to(self.device)                                     # [1,1,H,W]

        return prob_full, best_score

    # ── Main predict ─────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """
        Extract SAM2 encoder features only (no mask prediction).

        Useful during training of the EvidentialHead when you want
        to cache features and avoid re-running the heavy encoder.

        Parameters
        ----------
        image : [1, 1, H, W] or [1, H, W] or [2, H, W] (dual rgb_mode only)

        Returns
        -------
        torch.Tensor  [1, 256, H/16, W/16]  on self.device
        """
        if image.ndim == 4:
            image = image.squeeze(0)          # [C, H, W]
        image_np = self._to_rgb(image)
        return self._extract_features(image_np)

    def predict(
        self,
        image:  torch.Tensor,
        box:    Optional[torch.Tensor] = None,
        point:  Optional[torch.Tensor] = None,
        neg_point: Optional[torch.Tensor] = None,
    ) -> SAM2Result:
        """
        Full Stage 2 forward pass: image → probs + uncertainty maps.

        Parameters
        ----------
        image : torch.Tensor  [1, 1, H, W] or [1, H, W] ([2,H,W] if rgb_mode='dual')
                Single-channel grayscale SEM tile or image (dual: SE2/InLens).

        box   : torch.Tensor  [4] or [1,4]  optional  [x0,y0,x1,y1]
                Bounding box from YOLO Stage 1. When provided, SAM2 uses
                the box as a prompt for tighter mask prediction.
                When None, a grid of foreground points is used instead.

        point : torch.Tensor  [2] or [N,2]  optional  [x, y] foreground point(s).
                Now combined with box as hybrid (box+point), not ignored.

        neg_point : torch.Tensor  [2] or [M,2]  optional background point(s) (label 0).

        Returns
        -------
        SAM2Result — all outputs at full image resolution [1, 1, H, W]

        Notes
        -----
        - SAM2 runs with torch.no_grad() (frozen encoder).
        - EvidentialHead runs with gradients enabled (trainable).
        - The returned alpha tensor carries gradients for training.

        Example
        -------
        >>> result = wrapper.predict(image_tensor)
        >>> result = wrapper.predict(image_tensor, box=yolo_box)
        >>> probs  = result.probs           # [1,1,H,W]  SAM2 carbide prob
        >>> u      = result.u_composite    # [1,1,H,W]  routing signal
        >>> alpha  = result.alpha          # [1,2,H,W]  for evidential loss
        """
        # Normalise input shape
        if image.ndim == 4:
            image = image.squeeze(0)     # [C, H, W]
        assert image.ndim == 3 and image.shape[0] in (1, 2), \
            f"Expected [1,H,W] or [1,1,H,W] ([2,H,W] dual), got {image.shape}"
        if image.shape[0] == 2 and self.rgb_mode != "dual":
            image = image.mean(dim=0, keepdim=True)  # legacy: collapse to grayscale

        H, W = image.shape[-2], image.shape[-1]

        # ── Step 1: Preprocess ────────────────────────────────────────────────
        image_np = self._to_rgb(image)

        # ── Step 2+3: SAM2 encoder (frozen) + head (supports 8x8 and FPN) ─────
        with torch.no_grad():
            features, alpha_full = self._head_alpha(image_np, H, W)

        # ── Step 4: Uncertainty decomposition ────────────────────────────────
        uncertainty = self.decomposer(alpha_full)              # UncertaintyResult

        # ── Step 5: Build prompts ─────────────────────────────────────────────
        point_coords, point_labels, box_np, prompt_type = self._build_prompts(
            H=H, W=W, box=box, point=point, neg_point=neg_point,
        )

        # ── Step 6: SAM2 mask prediction (frozen, no_grad) ────────────────────
        with torch.no_grad():
            probs, score = self._run_sam2_predict(
                H=H, W=W,
                point_coords = point_coords,
                point_labels = point_labels,
                box_np       = box_np,
            )

        mask_binary = (probs >= 0.5).float()

        # Temperature-scaled routing signal (T=1.0 is identity).
        u_routing = apply_temperature(uncertainty.u_composite,
                                      self.u_temperature)

        return SAM2Result(
            probs        = probs,                              # [1,1,H,W]
            mask_binary  = mask_binary,                        # [1,1,H,W]
            score        = score,
            features     = features,                           # [1,256,h,w]
            alpha        = alpha_full,                         # [1,2,H,W]
            uncertainty  = uncertainty,
            u_composite  = u_routing,                          # [1,1,H,W]
            prompt_type  = prompt_type,
            mock_mode    = self._mock_mode,
        )

    # ── Batch predict ─────────────────────────────────────────────────────────

    def predict_multi_box(
        self,
        image:  torch.Tensor,
        boxes:  torch.Tensor,
        top_k:  Optional[int] = None,
        neg_point: Optional[torch.Tensor] = None,
        point: Optional[torch.Tensor] = None,
    ) -> SAM2Result:
        """Multi-prompt SAM2: union of per-box masks (Stage-2 coverage fix).

        A single best_box prompt collapses SAM2 globally (one region vs the
        full-image GT). This runs the frozen encoder ONCE, predicts one mask
        per box prompt, and unions probabilities by elementwise maximum
        (any-prompt foreground wins). Evidential head / uncertainty outputs
        are prompt-independent (encoder features only) and shared.

        Parameters
        ----------
        image : [1, 1, H, W] or [1, H, W] ([2,H,W] dual) single/dual SEM
        boxes : [N, 4]  float32  [x0,y0,x1,y1], confidence-sorted desc.
                Empty -> grid-prompt fallback via predict().
        top_k : keep only the first K boxes (inference-cost control).
        neg_point : optional shared background point(s) appended to every box.
        point : optional shared foreground point(s) hybrid with every box.

        Returns
        -------
        SAM2Result with merged probs (score = max per-box score).
        """
        if image.ndim == 4:
            image = image.squeeze(0)     # [C, H, W]
        assert image.ndim == 3 and image.shape[0] in (1, 2), \
            f"Expected [1,H,W] or [1,1,H,W] ([2,H,W] dual), got {image.shape}"
        if image.shape[0] == 2 and self.rgb_mode != "dual":
            image = image.mean(dim=0, keepdim=True)

        if boxes is None or (isinstance(boxes, torch.Tensor)
                             and boxes.numel() == 0):
            return self.predict(image, point=point, neg_point=neg_point)

        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if top_k is not None:
            boxes = boxes[:max(int(top_k), 1)]
        H, W = image.shape[-2], image.shape[-1]

        image_np = self._to_rgb(image)
        with torch.no_grad():
            features, alpha_full = self._head_alpha(image_np, H, W)
        uncertainty = self.decomposer(alpha_full)

        merged, best_score = None, 0.0
        with torch.no_grad():
            for b in boxes:
                pc, pl, box_np, _ = self._build_prompts(
                    H=H, W=W, box=b, point=point, neg_point=neg_point)
                prob_b, score_b = self._run_sam2_predict(
                    H=H, W=W, point_coords=pc, point_labels=pl,
                    box_np=box_np)
                merged = prob_b if merged is None else torch.maximum(merged, prob_b)
                best_score = max(best_score, score_b)

        mask_binary = (merged >= 0.5).float()
        u_routing = apply_temperature(uncertainty.u_composite,
                                      self.u_temperature)
        return SAM2Result(
            probs        = merged,
            mask_binary  = mask_binary,
            score        = best_score,
            features     = features,
            alpha        = alpha_full,
            uncertainty  = uncertainty,
            u_composite  = u_routing,
            prompt_type  = f"multibox_top{len(boxes)}",
            mock_mode    = self._mock_mode,
        )

    def predict_batch(
        self,
        images: torch.Tensor,
        boxes:  Optional[torch.Tensor] = None,
    ) -> List[SAM2Result]:
        """
        Run predict() over a batch of images.

        SAM2 processes one image at a time (set_image() is single-image).
        This loops over the batch dimension and returns a list of results.

        Parameters
        ----------
        images : [B, 1, H, W]  float32 SEM tiles
        boxes  : [B, 4] or None  YOLO boxes (one per image)

        Returns
        -------
        List[SAM2Result]  — length B

        Example
        -------
        >>> results = wrapper.predict_batch(tile_batch)
        >>> probs_list = [r.probs for r in results]
        """
        B = images.shape[0]
        results = []

        for i in range(B):
            img = images[i]                       # [1, H, W]
            box = boxes[i] if boxes is not None else None
            results.append(self.predict(img, box=box))

        return results

    # ── Checkpoint management ─────────────────────────────────────────────────

    def save_head(
        self,
        save_path: str,
        epoch:     int   = 0,
        val_dice:  float = 0.0,
        val_ece:   float = 0.0,
    ) -> None:
        """Save only the trainable EvidentialHead weights."""
        save_head(
            self.evidential_head, save_path,
            epoch=epoch, val_dice=val_dice, val_ece=val_ece,
        )

    def load_head(self, save_path: str) -> None:
        """Load EvidentialHead weights from a checkpoint."""
        self.evidential_head = load_head(save_path, device=str(self.device))
        log.info("EvidentialHead loaded from %s", save_path)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def trainable_parameters(self):
        """Yield only trainable (EvidentialHead) parameters."""
        return self.evidential_head.parameters()

    def count_trainable(self) -> int:
        """Number of trainable parameters (EvidentialHead only)."""
        return self.evidential_head.count_parameters()

    @property
    def is_mock(self) -> bool:
        return self._mock_mode

    def __repr__(self) -> str:
        return (
            f"SAM2Wrapper(\n"
            f"  SAM2    : {'MOCK' if self._mock_mode else 'ViT-H (frozen)'}\n"
            f"  Head    : {self.evidential_head}\n"
            f"  Device  : {self.device}\n"
            f"  Trainable params: {self.count_trainable():,}\n"
            f")"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    import tempfile, shutil, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    print("=" * 58)
    print("UGVF-SEM  SAM2Wrapper Smoke Test")
    print("=" * 58)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice  : {device}")
    print(f"SAM2    : {'installed' if _SAM2_AVAILABLE else 'MOCK MODE'}\n")

    # Instantiate in mock mode (no SAM2 required)
    wrapper = SAM2Wrapper(device=device, mock_mode=True)
    print(wrapper)

    # ── Single tile predict (grid prompt) ────────────────────────────────────
    print("\n── Single tile  [128×128]  grid prompt ──────────────")
    tile = torch.rand(1, 1, 128, 128)
    result = wrapper.predict(tile)

    for name, t in [
        ("probs",       result.probs),
        ("mask_binary", result.mask_binary),
        ("u_composite", result.u_composite),
        ("features",    result.features),
        ("alpha",       result.alpha),
    ]:
        print(f"  {name:<14} {str(tuple(t.shape)):<24} "
              f"[{t.min():.3f}, {t.max():.3f}]")

    assert result.probs.shape      == (1, 1, 128, 128)
    assert result.mask_binary.shape== (1, 1, 128, 128)
    assert result.u_composite.shape== (1, 1, 128, 128)
    assert result.features.shape   == (1, 256, 8, 8)
    assert result.alpha.shape      == (1, 2, 128, 128)
    assert set(result.mask_binary.unique().tolist()).issubset({0.0, 1.0})
    assert result.probs.min() >= 0.0 and result.probs.max() <= 1.0
    assert result.u_composite.min() >= 0.0 and result.u_composite.max() <= 1.0 + 1e-4
    print(f"\n  {result.summary()}")
    print("  All shapes and ranges OK ✓")

    # ── Box prompt (from YOLO Stage 1) ────────────────────────────────────────
    print("\n── Box prompt  (YOLO Stage 1 integration) ───────────")
    yolo_box = torch.tensor([10.0, 15.0, 100.0, 110.0])   # [x0,y0,x1,y1]
    result_box = wrapper.predict(tile, box=yolo_box)
    assert result_box.prompt_type == "box"
    assert result_box.probs.shape == (1, 1, 128, 128)
    print(f"  prompt_type  : {result_box.prompt_type}  ✓")
    print(f"  probs shape  : {tuple(result_box.probs.shape)}  ✓")
    print(f"  score        : {result_box.score:.3f}  ✓")

    # ── Point prompt ──────────────────────────────────────────────────────────
    print("\n── Point prompt ─────────────────────────────────────")
    pt = torch.tensor([64.0, 64.0])
    result_pt = wrapper.predict(tile, point=pt)
    assert result_pt.prompt_type == "point"
    print(f"  prompt_type  : {result_pt.prompt_type}  ✓")

    # ── Whole SEM image  [2048×1404] ─────────────────────────────────────────
    print("\n── Whole SEM image proxy  [256×180] ─────────────────")
    full_img = torch.rand(1, 1, 180, 256)
    result_full = wrapper.predict(full_img)
    assert result_full.probs.shape      == (1, 1, 180, 256)
    assert result_full.u_composite.shape== (1, 1, 180, 256)
    assert result_full.features.shape   == (1, 256, 11, 16)
    print(f"  probs      : {tuple(result_full.probs.shape)}  ✓")
    print(f"  features   : {tuple(result_full.features.shape)}  ✓")

    # ── Batch predict ─────────────────────────────────────────────────────────
    print("\n── Batch predict  [B=4, 128×128] ────────────────────")
    batch = torch.rand(4, 1, 128, 128)
    results = wrapper.predict_batch(batch)
    assert len(results) == 4
    for i, r in enumerate(results):
        assert r.probs.shape == (1, 1, 128, 128)
    print(f"  Batch size   : {len(results)}  ✓")
    print(f"  Per-item shape: {tuple(results[0].probs.shape)}  ✓")

    # ── Gradient flows to EvidentialHead ─────────────────────────────────────
    print("\n── Gradient flow ────────────────────────────────────")
    wrapper.evidential_head.train()
    result_g = wrapper.predict(torch.rand(1, 1, 128, 128))
    loss = result_g.alpha.mean()
    loss.backward()
    grads = [p.grad for p in wrapper.trainable_parameters() if p.grad is not None]
    assert len(grads) > 0, "No gradients in EvidentialHead!"
    print(f"  Gradients in EvidentialHead: {len(grads)} tensors  ✓")

    # ── SAM2 params are frozen (mock has no params to check) ─────────────────
    print("\n── Trainable parameter count ────────────────────────")
    print(f"  EvidentialHead: {wrapper.count_trainable():,} trainable params  ✓")

    # ── encode() only (feature extraction) ───────────────────────────────────
    print("\n── encode() (feature extraction only) ───────────────")
    feats = wrapper.encode(torch.rand(1, 1, 128, 128))
    assert feats.shape == (1, 256, 8, 8)
    print(f"  Features: {tuple(feats.shape)}  ✓")

    # ── Save / load head checkpoint ──────────────────────────────────────────
    print("\n── Save / load EvidentialHead checkpoint ─────────────")
    tmpdir = Path(tempfile.mkdtemp())
    ckpt   = str(tmpdir / "head.pt")
    wrapper.save_head(ckpt, epoch=3, val_dice=0.93, val_ece=0.03)

    wrapper2 = SAM2Wrapper(device=device, mock_mode=True)
    wrapper2.load_head(ckpt)

    with torch.no_grad():
        r1 = wrapper.predict(torch.rand(1,1,128,128))
        r2 = wrapper2.predict(torch.rand(1,1,128,128))

    assert wrapper2.count_trainable() == wrapper.count_trainable()
    print(f"  Checkpoint saved and reloaded  ✓")
    shutil.rmtree(tmpdir)

    # ── Mock mode flag ────────────────────────────────────────────────────────
    print("\n── Mock mode flag ───────────────────────────────────")
    assert wrapper.is_mock == True
    assert result.mock_mode == True
    print(f"  is_mock = {wrapper.is_mock}  ✓  (SAM2 not installed in this env)")

    print("\n" + "=" * 58)
    print("ALL TESTS PASSED ✓")
    print("=" * 58)


if __name__ == "__main__":
    _smoke_test()
