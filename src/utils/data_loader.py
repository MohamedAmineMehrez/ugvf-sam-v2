"""
src/utils/data_loader.py
========================
Data loading for UGVF-SEM.  Three dataset classes cover the full
lifecycle of the Rodare #4124 carbide SEM dataset:

  ┌─────────────────────────────────────────────────────────────────┐
  │  Dataset structure produced by CARDE preprocessing notebooks    │
  │                                                                 │
  │  cloud/                                                         │
  │  ├── preprocessed/                                              │
  │  │   ├── hold-out/    ← CarbideHoldOutDataset  (3 images)       │
  │  │   ├── images/      ← CarbideWholeImageDataset (10 images)    │
  │  │   └── labels/                                                │
  │  ├── processed_tiles/                                           │
  │  │   ├── images/      ← CarbideTileDataset (1920 tiles)         │
  │  │   └── labels/                                                │
  │  └── tb_logs/unet_model/   ← pre-trained CARDE baseline        │
  └─────────────────────────────────────────────────────────────────┘

Dataset details
---------------
  Whole images  : 2048 × 1404 px,  float32 TIF,  binary PNG labels
  Tiles         : 128  × 128  px,  float32 TIF,  binary PNG labels
  Channels      : already merged (0.5 × SE2 + 0.5 × InLens)
  Label values  : 0 = background / matrix,  1 = carbide

Classes
-------
  CarbideTileDataset      — tile-level (for U-Net training, Stage 3)
  CarbideWholeImageDataset — full-resolution (for SAM2, Stage 2)
  CarbideHoldOutDataset   — hold-out test set (evaluation only)

Helper functions
----------------
  get_tile_loaders()        — returns train / val / test DataLoaders
  get_whole_image_loader()  — returns a DataLoader over whole images
  get_holdout_loader()      — returns the hold-out evaluation loader
  get_dataset_stats()       — computes per-channel mean/std for logging
  collate_variable_size()   — custom collate for variable-size whole images

Augmentation strategy (training only)
--------------------------------------
  Geometric : RandomHorizontalFlip  p=0.5
              RandomVerticalFlip    p=0.3
              RandomRotation        ±30°
  Photometric: ColorJitter  brightness=0.3, contrast=0.2
               GaussianNoise σ ~ Uniform(0, 0.02)
               GaussianBlur  kernel 3×3, σ ~ Uniform(0.1, 1.0)
  Normalisation: already applied during CARDE preprocessing — values
                 are in [0, 1]; we do NOT apply ImageNet statistics
                 because this is single-channel SEM, not RGB.

Usage
-----
    from src.utils.data_loader import get_tile_loaders, get_holdout_loader

    train_loader, val_loader, test_loader = get_tile_loaders(
        data_root="data",
        batch_size=32,
        seed=42,
    )
    holdout_loader = get_holdout_loader(data_root="data")
"""

import json
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, random_split

try:
    import tifffile
    _TIFFFILE_AVAILABLE = True
except ImportError:
    _TIFFFILE_AVAILABLE = False
    warnings.warn(
        "tifffile not installed. 16-bit TIF support will fall back to PIL. "
        "Install with: pip install tifffile",
        ImportWarning,
        stacklevel=2,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# Paths relative to the data root (i.e. the "cloud/" folder inside data/)
_CLOUD_SUBDIR        = "cloud"
_TILE_IMAGES_SUBDIR  = "processed_tiles/images"
_TILE_LABELS_SUBDIR  = "processed_tiles/labels"
_WHOLE_IMAGES_SUBDIR = "preprocessed/images"
_WHOLE_LABELS_SUBDIR = "preprocessed/labels"
_HOLDOUT_SUBDIR      = "preprocessed/hold-out"

# Expected tile size produced by CARDE tiling notebook
TILE_SIZE   = 128    # pixels
# Expected number of tiles for 10 training images
EXPECTED_TILES = 1920

# Train / val / test split ratios for tile-level training
SPLIT_TRAIN = 0.80
SPLIT_VAL   = 0.10
SPLIT_TEST  = 0.10

# Image file extensions to look for
_IMAGE_EXTS = {".tif", ".tiff", ".pt"}
_LABEL_EXTS = {".png", ".tif", ".tiff", ".pt"}


# ─────────────────────────────────────────────────────────────────────────────
# I/O utilities
# ─────────────────────────────────────────────────────────────────────────────

def _load_tif(path: Path, in_channels: int = 1, z_score: bool = False) -> np.ndarray:
    """
    Load an image file and return a float32 numpy array.

    Supports TIFF/TIFF-like files via `tifffile`/PIL and PyTorch-saved
    tensors (`.pt`) produced by preprocessing scripts.
    
    If in_channels == 2:
      Returns [2, H, W] with independent per-channel z-score normalisation:
        c0 = (SE2 - mean(SE2)) / std(SE2)
        c1 = (InLens - mean(InLens)) / std(InLens)
    If in_channels == 1:
      Returns [H, W] single-channel float32 in [0, 1].
    """
    suffix = path.suffix.lower()

    # Torch-saved tensors (.pt)
    if suffix == ".pt":
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception:
            obj = torch.load(str(path), map_location="cpu")
        if isinstance(obj, torch.Tensor):
            arr = obj.detach().cpu().numpy().astype(np.float32)
        else:
            arr = np.array(obj, dtype=np.float32)

        # 2-channel handling
        if in_channels == 2:
            if arr.ndim == 3 and arr.shape[0] >= 2:
                #c0 = (arr[0] - arr[0].mean()) / (arr[0].std() + 1e-8)
                #c1 = (arr[1] - arr[1].mean()) / (arr[1].std() + 1e-8)
                return arr[:2].astype(np.float32)
            elif arr.ndim == 2:
                c = (arr - arr.mean()) / (arr.std() + 1e-8)
                return np.stack([c, c], axis=0).astype(np.float32)
        else:
            # Handle channel-first tensors [C, H, W]
            if arr.ndim == 3 and arr.shape[0] in (1, 2, 3, 4):
                arr = arr.mean(axis=0)
            # Handle channel-last [H, W, C]
            elif arr.ndim == 3 and arr.shape[-1] in (1, 2, 3, 4):
                arr = arr.mean(axis=-1)

    else:
        # TIFF/other image formats
        if _TIFFFILE_AVAILABLE and suffix in {".tif", ".tiff"}:
            arr = tifffile.imread(str(path)).astype(np.float32)
        else:
            arr = np.array(Image.open(path)).astype(np.float32)

        if in_channels == 2:
            if arr.ndim == 3 and arr.shape[0] >= 2:
                c0 = (arr[0] - arr[0].mean()) / (arr[0].std() + 1e-8)
                c1 = (arr[1] - arr[1].mean()) / (arr[1].std() + 1e-8)
                return np.stack([c0, c1], axis=0).astype(np.float32)
            elif arr.ndim == 3 and arr.shape[-1] >= 2:
                c0 = (arr[..., 0] - arr[..., 0].mean()) / (arr[..., 0].std() + 1e-8)
                c1 = (arr[..., 1] - arr[..., 1].mean()) / (arr[..., 1].std() + 1e-8)
                return np.stack([c0, c1], axis=0).astype(np.float32)
            else:
                c = (arr - arr.mean()) / (arr.std() + 1e-8)
                return np.stack([c, c], axis=0).astype(np.float32)

    # Normalise to [0, 1] if single channel and not z-scored
    if z_score:
        arr = (arr - arr.mean()) / (arr.std() + 1e-8)
    elif suffix != '.pt' and arr.max() > 1.0:
        if arr.max() <= 255.0:
            arr = arr / 255.0  
        else:
            arr = arr/65535.0  # for 16-bit images

    return arr.astype(np.float32)


def _load_label(path: Path) -> np.ndarray:
    """
    Load a binary label mask as a uint8 numpy array in {0, 1}.

    Labels are stored as PNG files. Any non-zero value is mapped to 1.
    """
    suffix = path.suffix.lower()
    if suffix == ".pt":
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception:
            obj = torch.load(str(path), map_location="cpu")
        if isinstance(obj, torch.Tensor):
            arr = obj.detach().cpu().numpy()
        else:
            arr = np.array(obj)

        # If tensor saved with channel dim [1, H, W]
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr.squeeze(0)

        arr = (arr > 0).astype(np.uint8)
        return arr

    arr = np.array(Image.open(path).convert("L"), dtype=np.uint8)
    arr = (arr > 0).astype(np.uint8)
    return arr


def inference_2ch_from_merged(image: torch.Tensor) -> torch.Tensor:
    """
    Build the 2-channel U-Net input for single-channel (merged) SEM images.

    Exact mirror of the `_load_tif(..., in_channels=2)` 2-D branch: per-image
    z-score with eps=1e-8, then duplicate the channel. Training `.pt` tiles are
    whole-image z-scored SE2/InLens (distinct modalities, unrecoverable from a
    merged file), so this is the codebase-canonical fallback — identical math
    to the loader branch, including ddof=0 (`unbiased=False`, matching numpy).

    Z-scoring is scale-invariant, so `[0, 1]` input is equivalent to raw input
    up to fp32 rounding.

    Accepts [1, H, W] or [B, 1, H, W] float; returns [B, 2, H, W].
    """
    x = image.float()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError(
            f"Expected single-channel [1,H,W] or [B,1,H,W], got {tuple(x.shape)}"
        )
    m = x.mean(dim=(-2, -1), keepdim=True)
    s = x.std(dim=(-2, -1), keepdim=True, unbiased=False)
    return ((x - m) / (s + 1e-8)).repeat(1, 2, 1, 1)


def _find_image_label_pairs(
    image_dir: Path,
    label_dir: Path,
) -> List[Tuple[Path, Path]]:
    """
    Match image files in *image_dir* to label files in *label_dir* by stem.

    Returns a sorted list of (image_path, label_path) tuples.
    Raises FileNotFoundError if either directory is missing.
    Warns if any image has no matching label.
    """
    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}\n"
            "Make sure you have run download_dataset.py and the dataset "
            "is extracted correctly."
        )
    if not label_dir.exists():
        raise FileNotFoundError(
            f"Label directory not found: {label_dir}\n"
            "Make sure the CARDE dataset is correctly extracted."
        )

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in _IMAGE_EXTS
    )
    if not images:
        raise FileNotFoundError(
            f"No TIF files found in {image_dir}. "
            "Expected files with extensions: {_IMAGE_EXTS}"
        )

    # Build stem → label path lookup
    label_by_stem: Dict[str, Path] = {}
    for lp in label_dir.iterdir():
        if lp.suffix.lower() in _LABEL_EXTS:
            label_by_stem[lp.stem] = lp

    pairs = []
    import re
    for img_path in images:
        stem = img_path.stem
        label_path = None

        # Exact stem match
        if stem in label_by_stem:
            label_path = label_by_stem[stem]
        else:
            # Common convention: image_XXXX ↔ label_XXXX
            if stem.startswith("image_"):
                alt = stem.replace("image_", "label_", 1)
                label_path = label_by_stem.get(alt)
            elif stem.startswith("label_"):
                alt = stem.replace("label_", "image_", 1)
                label_path = label_by_stem.get(alt)

        # Fallback: match by trailing numeric ID (e.g. 00012)
        if label_path is None:
            m = re.search(r"(\d+)$", stem)
            if m:
                num = m.group(1)
                for s, lp in label_by_stem.items():
                    if s.endswith(num):
                        label_path = lp
                        break

        if label_path is not None:
            pairs.append((img_path, label_path))
        else:
            warnings.warn(
                f"No matching label found for image: {img_path.name}  "
                f"(looked for stem '{stem}' in {label_dir})",
                UserWarning,
                stacklevel=3,
            )

    if not pairs:
        raise FileNotFoundError(
            f"No matching image-label pairs found.\n"
            f"  image_dir : {image_dir}\n"
            f"  label_dir : {label_dir}\n"
            "Check that image stems match label stems (e.g. 'JFL_001.tif' "
            "should have a corresponding 'JFL_001.png')."
        )

    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _add_gaussian_noise(
    image: torch.Tensor,
    sigma_max: float = 0.02,
    is_zscore: bool = False,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise with σ drawn uniformly from [0, sigma_max]."""
    sigma = random.uniform(0.0, sigma_max)
    if sigma > 0:
        noise = torch.randn_like(image) * sigma
        image = image + noise
        if not is_zscore:
            image = torch.clamp(image, 0.0, 1.0)
    return image


def _apply_augmentation(
    image: torch.Tensor,
    mask: torch.Tensor,
    brightness: float = 0.3,
    contrast:   float = 0.2,
    noise_sigma_max: float = 0.02,
    blur_sigma_max:  float = 1.0,
    is_zscore: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply paired augmentation to an (image, mask) pair.

    Geometric transforms are applied identically to image and mask.
    Photometric transforms are applied to the image only.
    Supports both 1-channel and multi-channel (e.g. 2-channel) inputs.
    """
    # ── Geometric (same for image and mask) ──────────────────────────────────

    # Random horizontal flip
    if random.random() < 0.5:
        image = TF.hflip(image)
        mask  = TF.hflip(mask)

    # Random vertical flip
    if random.random() < 0.3:
        image = TF.vflip(image)
        mask  = TF.vflip(mask)

    # Random rotation ±30°
    angle = random.uniform(-30.0, 30.0)
    image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
    mask  = TF.rotate(mask,  angle, interpolation=TF.InterpolationMode.NEAREST)

    # ── Photometric (image only) ──────────────────────────────────────────────
    if not is_zscore:
        bf = random.uniform(max(0.0, 1.0 - brightness), 1.0 + brightness)
        cf = random.uniform(max(0.0, 1.0 - contrast),   1.0 + contrast)

        if image.shape[0] == 1:
            image = TF.adjust_brightness(image, bf)
            image = TF.adjust_contrast(image,  cf)
        else:
        # Multi-channel handling (torchvision adjust_* requires 1 or 3 channels)
            ch_list = []
            for c in range(image.shape[0]):
                ch = image[c:c+1]
                ch = TF.adjust_brightness(ch, bf)
                ch = TF.adjust_contrast(ch, cf)
                ch_list.append(ch)
            image = torch.cat(ch_list, dim=0)

    
            image = torch.clamp(image, 0.0, 1.0)

    # Gaussian blur (SEM images sometimes have focus variations)
    if random.random() < 0.3:
        sigma = random.uniform(0.1, blur_sigma_max)
        image = TF.gaussian_blur(image, kernel_size=3, sigma=sigma)

    # Additive Gaussian noise (shot noise simulation)
    image = _add_gaussian_noise(image, sigma_max=noise_sigma_max, is_zscore=is_zscore)

    return image, mask


# ─────────────────────────────────────────────────────────────────────────────
# Dataset 1 — Tile-level (Stage 3: U-Net training)
# ─────────────────────────────────────────────────────────────────────────────

class CarbideTileDataset(Dataset):
    """
    PyTorch Dataset for 128×128 carbide segmentation tiles.

    Loads from  cloud/processed_tiles/{images,labels}/  produced by
    the CARDE tile_images.ipynb notebook.

    Parameters
    ----------
    data_root  : project data directory (contains the 'cloud/' subfolder)
    split      : 'train', 'val', 'test', or 'all'
    augment    : apply augmentation (only used when split='train')
    seed       : random seed for reproducible splits
    train_frac : fraction of tiles for training   (default 0.80)
    val_frac   : fraction of tiles for validation (default 0.10)
                 remaining fraction goes to test

    Returns (per __getitem__)
    -------------------------
    image : FloatTensor [1, 128, 128]  — normalised SEM tile
    mask  : FloatTensor [1, 128, 128]  — binary carbide mask {0.0, 1.0}
    meta  : dict with keys 'image_path', 'label_path', 'idx'
    """

    def __init__(
        self,
        data_root  : str,
        split      : str  = "train",
        augment    : bool = True,
        seed       : int  = 42,
        train_frac : float = SPLIT_TRAIN,
        val_frac   : float = SPLIT_VAL,
        in_channels: int  = 1,
        z_score    : bool = False,
        physics_aug: object = None,   # T3.4 opt-in: PhysicsAugment instance
                                      # or cfg dict (None = off = bit-identical)
    ) -> None:
        super().__init__()

        assert split in {"train", "val", "test", "all"}, \
            f"split must be one of 'train','val','test','all', got '{split}'"
        assert abs(train_frac + val_frac - (SPLIT_TRAIN + SPLIT_VAL)) < 1e-6 or \
               train_frac + val_frac <= 1.0, \
            "train_frac + val_frac must be <= 1.0"

        self.split       = split
        self.augment     = augment and (split == "train")
        self.in_channels = in_channels
        self.z_score     = z_score
        # T3.4 physics augmentation (train split only; None = disabled).
        if physics_aug is not None and split != "train":
            physics_aug = None
        if isinstance(physics_aug, dict):
            from src.utils.physics_augmentation import PhysicsAugment
            physics_aug = PhysicsAugment.from_config(physics_aug)
        self.physics_aug = physics_aug

        cloud_root  = Path(data_root) / _CLOUD_SUBDIR
        image_dir   = cloud_root / _TILE_IMAGES_SUBDIR
        label_dir   = cloud_root / _TILE_LABELS_SUBDIR

        all_pairs = _find_image_label_pairs(image_dir, label_dir)

        if len(all_pairs) < EXPECTED_TILES:
            warnings.warn(
                f"Expected {EXPECTED_TILES} tiles but found {len(all_pairs)}. "
                "Ensure tile_images.ipynb has been run or the dataset "
                "ZIP is fully extracted.",
                UserWarning,
                stacklevel=2,
            )

        # Deterministic split
        n       = len(all_pairs)
        n_train = int(n * train_frac)
        n_val   = int(n * val_frac)
        n_test  = n - n_train - n_val

        rng = random.Random(seed)
        indices = list(range(n))
        rng.shuffle(indices)

        self._split_indices = {
            "train": indices[:n_train],
            "val"  : indices[n_train : n_train + n_val],
            "test" : indices[n_train + n_val :],
            "all"  : indices,
        }

        selected = self._split_indices[split]
        self.pairs: List[Tuple[Path, Path]] = [all_pairs[i] for i in selected]

    # ── Public info ───────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.pairs)

    def get_split_sizes(self) -> Dict[str, int]:
        """Return the number of tiles in each split."""
        return {k: len(v) for k, v in self._split_indices.items()}

    # ── Core loading ──────────────────────────────────────────────────────────

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        img_path, lbl_path = self.pairs[idx]

        # Load
        image_np = _load_tif(img_path, in_channels=self.in_channels, z_score=self.z_score)
        label_np = _load_label(lbl_path)       # uint8    H×W  {0,1}

        # Add channel dim: [H, W] → [1, H, W] or use [2, H, W]
        if image_np.ndim == 2:
            image = torch.from_numpy(image_np).unsqueeze(0)  # [1, H, W]
        else:
            image = torch.from_numpy(image_np)               # [C, H, W]
        mask  = torch.from_numpy(label_np.astype(np.float32)).unsqueeze(0)

        # T3.4 physics synthesis (before standard augmentation; train only).
        # Stable per-tile id from the filename stem keeps the seeded
        # synthesis identical across budgets/subsets/workers.
        if self.physics_aug is not None:
            import re as _re
            _m = _re.search(r"(\d+)$", img_path.stem)
            _tid = int(_m.group(1)) if _m else idx
            image, mask = self.physics_aug(image, mask, _tid)

        # Augmentation (training split only)
        if self.augment:
            image, mask = _apply_augmentation(
                image, mask, is_zscore=(self.in_channels == 2 or self.z_score)
            )

        meta = {
            "image_path": str(img_path),
            "label_path": str(lbl_path),
            "idx"        : idx,
        }
        return image, mask, meta

    def __repr__(self) -> str:
        return (
            f"CarbideTileDataset(split='{self.split}', "
            f"in_channels={self.in_channels}, n_tiles={len(self)}, "
            f"augment={self.augment})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Dataset 2 — Whole-image (Stage 2: SAM2 + Stage 4: Level-set)
# ─────────────────────────────────────────────────────────────────────────────

class CarbideWholeImageDataset(Dataset):
    """
    PyTorch Dataset for full-resolution 2048×1404 SEM images.

    Loads from  cloud/preprocessed/{images,labels}/  — these are the
    10 training whole images produced by preprocess_images.ipynb.

    Used by:
      - Stage 2  (SAM2 evidential head training / inference)
      - Stage 4  (variational level-set initialisation)
      - Ablation study baselines that need full-resolution masks

    Note: no tiling is performed here.  Each item is a full 2048×1404
    image.  Because images are large, batch_size=1 is the default when
    building a DataLoader from this dataset.

    Parameters
    ----------
    data_root : project data directory (contains the 'cloud/' subfolder)
    augment   : apply geometric augmentation (default False — usually
                whole images are used for inference, not tile-based training)

    Returns (per __getitem__)
    -------------------------
    image : FloatTensor [1, 1404, 2048]  — normalised SEM image
    mask  : FloatTensor [1, 1404, 2048]  — binary carbide mask
    meta  : dict with keys 'image_path', 'label_path', 'stem', 'idx'
    """

    def __init__(
        self,
        data_root : str,
        augment   : bool = False,
    ) -> None:
        super().__init__()

        self.augment = augment

        cloud_root = Path(data_root) / _CLOUD_SUBDIR
        image_dir  = cloud_root / _WHOLE_IMAGES_SUBDIR
        label_dir  = cloud_root / _WHOLE_LABELS_SUBDIR

        self.pairs = _find_image_label_pairs(image_dir, label_dir)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        img_path, lbl_path = self.pairs[idx]

        image_np = _load_tif(img_path)
        label_np = _load_label(lbl_path)

        image = torch.from_numpy(image_np).unsqueeze(0)                   # [1, H, W]
        mask  = torch.from_numpy(label_np.astype(np.float32)).unsqueeze(0)

        if self.augment:
            image, mask = _apply_augmentation(image, mask)

        meta = {
            "image_path": str(img_path),
            "label_path": str(lbl_path),
            "stem"       : img_path.stem,
            "idx"        : idx,
        }
        return image, mask, meta

    def __repr__(self) -> str:
        return (
            f"CarbideWholeImageDataset(n_images={len(self)}, "
            f"augment={self.augment})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Dataset 3 — Hold-out test set (final evaluation only)
# ─────────────────────────────────────────────────────────────────────────────

class CarbideHoldOutDataset(Dataset):
    """
    PyTorch Dataset for the 3 hold-out SEM images.

    Loads from  cloud/preprocessed/hold-out/  — these images are
    from ANP-3 steel (a different steel type / acquisition session)
    and were NEVER used during any training step.

    Used exclusively for final evaluation and generalisation testing.
    No augmentation is ever applied.

    Parameters
    ----------
    data_root : project data directory (contains the 'cloud/' subfolder)

    Returns (per __getitem__)
    -------------------------
    image : FloatTensor [1, H, W]  — normalised SEM image
    mask  : FloatTensor [1, H, W]  — binary carbide mask
    meta  : dict with keys 'image_path', 'label_path', 'stem', 'idx'

    Notes
    -----
    The hold-out folder contains both images and labels in the same
    directory (unlike train split which has separate subdirs).
    If separate subdirs are detected, they are used automatically.
    """

    def __init__(self, data_root: str) -> None:
        super().__init__()

        cloud_root  = Path(data_root) / _CLOUD_SUBDIR
        holdout_dir = cloud_root / _HOLDOUT_SUBDIR

        if not holdout_dir.exists():
            raise FileNotFoundError(
                f"Hold-out directory not found: {holdout_dir}\n"
                "Make sure the dataset is correctly extracted."
            )

        # Layout option A: separate images/ and labels/ subdirs
        img_sub = holdout_dir / "images"
        lbl_sub = holdout_dir / "labels"

        if img_sub.exists() and lbl_sub.exists():
            self.pairs = _find_image_label_pairs(img_sub, lbl_sub)
        else:
            # Layout option B: images and labels in the same flat directory
            # Convention: image = *.tif, label = *_label.png or *_mask.png
            self.pairs = self._find_flat_pairs(holdout_dir)

        if not self.pairs:
            raise FileNotFoundError(
                f"No image-label pairs found in hold-out directory: {holdout_dir}"
            )

    @staticmethod
    def _find_flat_pairs(directory: Path) -> List[Tuple[Path, Path]]:
        """
        Handle flat hold-out directories where images and labels are
        co-located.  Tries to match by stem with common suffixes.
        """
        tifs = sorted(p for p in directory.iterdir()
                      if p.suffix.lower() in _IMAGE_EXTS)
        pngs = {p.stem: p for p in directory.iterdir()
                if p.suffix.lower() == ".png"}

        pairs = []
        for tif in tifs:
            # Try exact stem match, then stem + "_label", "_mask"
            for candidate in (tif.stem, tif.stem + "_label", tif.stem + "_mask"):
                if candidate in pngs:
                    pairs.append((tif, pngs[candidate]))
                    break
            else:
                warnings.warn(
                    f"No label found for hold-out image: {tif.name}",
                    UserWarning,
                    stacklevel=3,
                )
        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        img_path, lbl_path = self.pairs[idx]

        image_np = _load_tif(img_path)
        label_np = _load_label(lbl_path)

        image = torch.from_numpy(image_np).unsqueeze(0)
        mask  = torch.from_numpy(label_np.astype(np.float32)).unsqueeze(0)

        # No augmentation — evaluation set must be deterministic
        meta = {
            "image_path": str(img_path),
            "label_path": str(lbl_path),
            "stem"       : img_path.stem,
            "idx"        : idx,
        }
        return image, mask, meta

    def __repr__(self) -> str:
        return f"CarbideHoldOutDataset(n_images={len(self)})"


# ─────────────────────────────────────────────────────────────────────────────
# Collate function for variable-size whole images
# ─────────────────────────────────────────────────────────────────────────────

def collate_variable_size(
    batch: List[Tuple[torch.Tensor, torch.Tensor, Dict]]
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[Dict]]:
    """
    Custom collate for whole-image DataLoaders where images may differ
    in spatial size (JFL = 2048×1404, ANP variants may differ).

    Returns lists instead of stacked tensors to avoid size mismatches.
    Use with  DataLoader(..., collate_fn=collate_variable_size).
    """
    images, masks, metas = zip(*batch)
    return list(images), list(masks), list(metas)


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory functions
# ─────────────────────────────────────────────────────────────────────────────

def get_tile_loaders(
    data_root  : str,
    batch_size : int  = 32,
    seed       : int  = 42,
    num_workers: int  = 4,
    train_frac : float = SPLIT_TRAIN,
    val_frac   : float = SPLIT_VAL,
    pin_memory : bool = True,
    in_channels: int  = 1,
    z_score    : bool = False,
    physics_aug_cfg: Optional[dict] = None,   # T3.4 opt-in (train only)
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / validation / test DataLoaders over 128×128 tiles.

    Augmentation is applied only to the training loader.

    Parameters
    ----------
    data_root   : project data directory
    batch_size  : number of tiles per batch (default 32 — matches CARDE)
    seed        : random seed for reproducible splits
    num_workers : number of parallel data-loading workers
    train_frac  : fraction of tiles used for training
    val_frac    : fraction of tiles used for validation
    pin_memory  : pin tensors to CUDA-pinned memory (speeds up GPU transfer)
    in_channels : number of image channels (1 for grayscale, 2 for SE2+InLens)
    z_score     : apply independent z-score normalization per channel

    Returns
    -------
    (train_loader, val_loader, test_loader)

    Example
    -------
    >>> train_loader, val_loader, test_loader = get_tile_loaders("data", in_channels=2)
    >>> for images, masks, meta in train_loader:
    ...     # images: [32, 2, 128, 128]  masks: [32, 1, 128, 128]
    ...     pass
    """
    train_ds = CarbideTileDataset(
        data_root, split="train", augment=True,  seed=seed,
        train_frac=train_frac, val_frac=val_frac,
        in_channels=in_channels, z_score=z_score,
        physics_aug=physics_aug_cfg,
    )
    val_ds = CarbideTileDataset(
        data_root, split="val",   augment=False, seed=seed,
        train_frac=train_frac, val_frac=val_frac,
        in_channels=in_channels, z_score=z_score,
    )
    test_ds = CarbideTileDataset(
        data_root, split="test",  augment=False, seed=seed,
        train_frac=train_frac, val_frac=val_frac,
        in_channels=in_channels, z_score=z_score,
    )

    # Workers = 0 on Windows to avoid multiprocessing spawn issues
    import os
    _w = 0 if os.name == "nt" else num_workers

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = _w,
        pin_memory  = pin_memory,
        drop_last   = True,   # avoid partial batches disrupting BatchNorm
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = _w,
        pin_memory  = pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = _w,
        pin_memory  = pin_memory,
    )

    return train_loader, val_loader, test_loader


def get_whole_image_loader(
    data_root  : str,
    augment    : bool = False,
    num_workers: int  = 0,    # 0 = main process (safe for large images)
    pin_memory : bool = False,
) -> DataLoader:
    """
    Build a DataLoader over full-resolution whole images (batch_size=1).

    Used for SAM2 inference (Stage 2) and level-set initialisation (Stage 4).

    Parameters
    ----------
    data_root   : project data directory
    augment     : whether to apply augmentation (default False)
    num_workers : parallel workers (default 0 — large images are slow to fork)
    pin_memory  : pin memory (generally False for CPU-side preprocessing)

    Returns
    -------
    DataLoader yielding (List[Tensor], List[Tensor], List[dict]) per batch

    Example
    -------
    >>> loader = get_whole_image_loader("data")
    >>> for [image], [mask], [meta] in loader:
    ...     # image: [1, 1404, 2048]  (single image, batch_size=1)
    ...     pass
    """
    ds = CarbideWholeImageDataset(data_root=data_root, augment=augment)
    return DataLoader(
        ds,
        batch_size   = 1,
        shuffle      = False,
        num_workers  = num_workers,
        pin_memory   = pin_memory,
        collate_fn   = collate_variable_size,
    )


def get_holdout_loader(
    data_root  : str,
    num_workers: int  = 0,
    pin_memory : bool = False,
) -> DataLoader:
    """
    Build a DataLoader over the 3 hold-out test images.

    Never shuffled, never augmented.

    Parameters
    ----------
    data_root   : project data directory
    num_workers : parallel workers
    pin_memory  : pin memory

    Returns
    -------
    DataLoader yielding (List[Tensor], List[Tensor], List[dict]) per batch

    Example
    -------
    >>> loader = get_holdout_loader("data")
    >>> for [image], [mask], [meta] in loader:
    ...     # Evaluate model on unseen steel type (ANP-3)
    ...     pass
    """
    ds = CarbideHoldOutDataset(data_root=data_root)
    return DataLoader(
        ds,
        batch_size  = 1,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        collate_fn  = collate_variable_size,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Dataset statistics helper
# ─────────────────────────────────────────────────────────────────────────────

def get_dataset_stats(
    data_root: str,
    split: str = "train",
    seed: int  = 42,
) -> Dict[str, float]:
    """
    Compute pixel-level statistics over the training tile dataset.

    Reports mean intensity, std, carbide fraction (positive pixel ratio),
    and per-split tile counts.  Results are useful for logging and
    sanity-checking the data pipeline.

    Parameters
    ----------
    data_root : project data directory
    split     : which split to compute stats over (default 'train')
    seed      : random seed for split

    Returns
    -------
    dict with keys:
      'mean'           — mean pixel intensity
      'std'            — std of pixel intensities
      'carbide_frac'   — fraction of pixels labelled as carbide
      'n_tiles'        — number of tiles in the split
      'n_total_pixels' — total pixel count examined
      'split_sizes'    — dict of counts per split
    """
    ds = CarbideTileDataset(data_root=data_root, split=split,
                            augment=False, seed=seed)

    sum_px  = 0.0
    sum_sq  = 0.0
    n_carb  = 0
    n_total = 0

    print(f"Computing statistics over {len(ds)} tiles ({split} split)...")
    for i in range(len(ds)):
        image, mask, _ = ds[i]
        vals    = image.numpy().ravel()
        sum_px += float(vals.sum())
        sum_sq += float((vals ** 2).sum())
        n_carb  += int(mask.sum().item())
        n_total += len(vals)

    mean = sum_px / n_total
    std  = float(np.sqrt(sum_sq / n_total - mean ** 2))

    stats = {
        "mean"          : round(mean, 6),
        "std"           : round(std, 6),
        "carbide_frac"  : round(n_carb / n_total, 6),
        "n_tiles"       : len(ds),
        "n_total_pixels": n_total,
        "split_sizes"   : ds.get_split_sizes(),
    }
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test  (run as: python src/utils/data_loader.py)
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test(data_root: str = "data") -> None:
    """
    Verify all three datasets load without errors and print a summary.
    Run with: python src/utils/data_loader.py --data-root data
    """
    print("=" * 60)
    print("UGVF-SEM  Data Loader Smoke Test")
    print("=" * 60)

    # ── Tile dataset ─────────────────────────────────────────────────────────
    print("\n[1/3]  CarbideTileDataset")
    try:
        train_ds = CarbideTileDataset(data_root, split="train", augment=True)
        val_ds   = CarbideTileDataset(data_root, split="val",   augment=False)
        test_ds  = CarbideTileDataset(data_root, split="test",  augment=False)

        sizes = train_ds.get_split_sizes()
        print(f"  Split sizes  : {sizes}")
        print(f"  Train dataset: {train_ds}")

        img, mask, meta = train_ds[0]
        print(f"  image shape  : {tuple(img.shape)}  dtype={img.dtype}")
        print(f"  mask  shape  : {tuple(mask.shape)}  dtype={mask.dtype}")
        print(f"  image range  : [{img.min():.3f}, {img.max():.3f}]")
        print(f"  mask  unique : {mask.unique().tolist()}")
        print(f"  meta keys    : {list(meta.keys())}")
        print("  OK ✓")
    except FileNotFoundError as e:
        print(f"  SKIPPED — dataset not found: {e}")

    # ── Whole image dataset ───────────────────────────────────────────────────
    print("\n[2/3]  CarbideWholeImageDataset")
    try:
        whole_ds = CarbideWholeImageDataset(data_root)
        print(f"  {whole_ds}")
        img, mask, meta = whole_ds[0]
        print(f"  image shape : {tuple(img.shape)}")
        print(f"  mask  shape : {tuple(mask.shape)}")
        print(f"  stem        : {meta['stem']}")
        print("  OK ✓")
    except FileNotFoundError as e:
        print(f"  SKIPPED — dataset not found: {e}")

    # ── Hold-out dataset ──────────────────────────────────────────────────────
    print("\n[3/3]  CarbideHoldOutDataset")
    try:
        hold_ds = CarbideHoldOutDataset(data_root)
        print(f"  {hold_ds}")
        img, mask, meta = hold_ds[0]
        print(f"  image shape : {tuple(img.shape)}")
        print(f"  mask  shape : {tuple(mask.shape)}")
        print(f"  stem        : {meta['stem']}")
        print("  OK ✓")
    except FileNotFoundError as e:
        print(f"  SKIPPED — dataset not found: {e}")

    # ── DataLoader factory ────────────────────────────────────────────────────
    print("\n[BONUS]  DataLoader factories")
    try:
        train_loader, val_loader, test_loader = get_tile_loaders(
            data_root, batch_size=4, num_workers=0, pin_memory=False
        )
        batch_img, batch_mask, batch_meta = next(iter(train_loader))
        print(f"  Tile batch image : {tuple(batch_img.shape)}")
        print(f"  Tile batch mask  : {tuple(batch_mask.shape)}")
        print("  DataLoader factory OK ✓")
    except (FileNotFoundError, StopIteration) as e:
        print(f"  SKIPPED: {e}")

    print("\n" + "=" * 60)
    print("Smoke test complete.")
    print("=" * 60)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Smoke-test the UGVF-SEM data loader."
    )
    parser.add_argument(
        "--data-root", default="data",
        help="Path to the project data directory (default: data)"
    )
    args = parser.parse_args()
    _smoke_test(data_root=args.data_root)
