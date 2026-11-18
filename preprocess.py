"""
data/preprocess.py
==================
Preprocessing pipeline for the Rodare #4124 carbide SEM dataset.

This script prepares the raw dataset into the exact folder structure
expected by data_loader.py:

cloud/
├── preprocessed/
│   ├── images/           ← 10 training whole images (merged SE2+InLens)
│   ├── labels/           ← corresponding binary masks
│   └── hold-out/         ← 3 unseen test images + masks
└── processed_tiles/
    ├── images/           ← 128×128 tiles (~1920 tiles)
    └── labels/           ← corresponding mask tiles

Features:
    - Automatic metadata bar removal (bottom bar in SEM images)
    - Merging of SE2 and InLens channels (0.5×SE2 + 0.5×InLens)
    - Train / Hold-out split (JFL = train, ANP-10 = hold-out)
    - Tiling into 128×128 patches with overlap option
    - Normalization to [0, 1]
    - Reproducible splitting
"""

import shutil
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tifffile
from tqdm import tqdm


# ===================================================================
# Configuration
# ===================================================================

DATA_ROOT = Path("data")
RAW_DIR = DATA_ROOT / "raw"
CLOUD_DIR = DATA_ROOT / "cloud"

PREPROCESSED_DIR = CLOUD_DIR / "preprocessed"
TILES_DIR = CLOUD_DIR / "processed_tiles"

TILE_SIZE = 128
TILE_OVERLAP = 0          # Set >0 for overlapping tiles (e.g. 32)
NORMALIZE = True

# Create directories
for d in [PREPROCESSED_DIR / "images",
          PREPROCESSED_DIR / "labels",
          PREPROCESSED_DIR / "hold-out",
          TILES_DIR / "images",
          TILES_DIR / "labels"]:
    d.mkdir(parents=True, exist_ok=True)


# ===================================================================
# Helper Functions
# ===================================================================

def remove_metadata_bar(image: np.ndarray, bar_height: int = 50) -> np.ndarray:
    """Remove typical metadata bar at the bottom of SEM images."""
    if image.shape[0] > bar_height * 2:
        return image[:-bar_height]
    return image


def merge_channels(se2: np.ndarray, inlens: np.ndarray) -> np.ndarray:
    """Merge SE2 and InLens channels as done in CARDE pipeline."""
    se2 = se2.astype(np.float32)
    inlens = inlens.astype(np.float32)
    
    # Normalize each channel independently
    se2 = (se2 - se2.min()) / (se2.max() - se2.min() + 1e-8)
    inlens = (inlens - inlens.min()) / (inlens.max() - inlens.min() + 1e-8)
    
    merged = 0.5 * se2 + 0.5 * inlens
    return merged


def tile_image(image: np.ndarray, mask: np.ndarray, 
               tile_size: int = 128, overlap: int = 0) -> list:
    """Tile image and mask into smaller patches."""
    h, w = image.shape[:2]
    tiles = []
    
    step = tile_size - overlap
    
    for y in range(0, h, step):
        for x in range(0, w, step):
            y2 = min(y + tile_size, h)
            x2 = min(x + tile_size, w)
            
            # Skip tiles that are too small
            if (y2 - y < tile_size * 0.7) or (x2 - x < tile_size * 0.7):
                continue
                
            img_tile = image[y:y2, x:x2]
            mask_tile = mask[y:y2, x:x2]
            
            # Pad if necessary
            if img_tile.shape[0] != tile_size or img_tile.shape[1] != tile_size:
                pad_h = tile_size - img_tile.shape[0]
                pad_w = tile_size - img_tile.shape[1]
                img_tile = np.pad(img_tile, ((0, pad_h), (0, pad_w)), mode='reflect')
                mask_tile = np.pad(mask_tile, ((0, pad_h), (0, pad_w)), mode='constant')
            
            tiles.append((img_tile, mask_tile, f"{y}_{x}"))
    
    return tiles


# ===================================================================
# Main Preprocessing
# ===================================================================

def preprocess_dataset():
    print("🚀 Starting UGVF-SEM dataset preprocessing...\n")
    
    # Find raw images and masks
    se2_images = sorted(RAW_DIR.rglob("*SE2*.tif"))
    inlens_images = sorted(RAW_DIR.rglob("*InLens*.tif"))
    masks = sorted(RAW_DIR.rglob("*.png"))
    
    print(f"Found {len(se2_images)} SE2 images")
    print(f"Found {len(inlens_images)} InLens images")
    print(f"Found {len(masks)} masks\n")
    
    processed_count = 0
    holdout_count = 0
    
    # Process each pair
    for se2_path in tqdm(se2_images, desc="Processing images"):
        # Find corresponding InLens and mask
        base_name = se2_path.stem.replace("_SE2", "")
        inlens_path = next((p for p in inlens_images if base_name in p.stem), None)
        mask_path = next((p for p in masks if base_name in p.stem or base_name.replace("image", "mask") in p.stem), None)
        
        if not inlens_path or not mask_path:
            print(f"⚠️  Skipping {se2_path.name} - missing pair")
            continue
        
        # Load images
        se2 = tifffile.imread(se2_path)
        inlens = tifffile.imread(inlens_path)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Remove metadata bar
        se2 = remove_metadata_bar(se2)
        inlens = remove_metadata_bar(inlens)
        mask = remove_metadata_bar(mask)
        
        # Merge channels
        merged_image = merge_channels(se2, inlens)
        
        # Normalize mask
        mask = (mask > 0).astype(np.uint8) * 255
        
        # Decide train or hold-out
        is_holdout = "ANP-10" in str(se2_path)
        
        stem = base_name.replace("image_", "").replace("_SE2", "")
        
        if is_holdout:
            # Save to hold-out
            img_out = PREPROCESSED_DIR / "hold-out" / f"{stem}.tif"
            mask_out = PREPROCESSED_DIR / "hold-out" / f"{stem}_mask.png"
            tifffile.imwrite(img_out, merged_image.astype(np.float32))
            cv2.imwrite(str(mask_out), mask)
            holdout_count += 1
        else:
            # Save to training whole images
            img_out = PREPROCESSED_DIR / "images" / f"{stem}.tif"
            mask_out = PREPROCESSED_DIR / "labels" / f"{stem}.png"
            tifffile.imwrite(img_out, merged_image.astype(np.float32))
            cv2.imwrite(str(mask_out), mask)
            
            # Create tiles
            tiles = tile_image(merged_image, mask, TILE_SIZE, TILE_OVERLAP)
            for i, (img_tile, mask_tile, pos) in enumerate(tiles):
                tile_img_out = TILES_DIR / "images" / f"{stem}_{pos}.tif"
                tile_mask_out = TILES_DIR / "labels" / f"{stem}_{pos}.png"
                
                tifffile.imwrite(tile_img_out, img_tile.astype(np.float32))
                cv2.imwrite(str(tile_mask_out), mask_tile)
            
            processed_count += 1
    
    print("\n" + "="*60)
    print("✅ Preprocessing Completed!")
    print("="*60)
    print(f"Whole training images     : {processed_count}")
    print(f"Hold-out test images      : {holdout_count}")
    print(f"Generated tiles           : {len(list((TILES_DIR / 'images').glob('*.tif')))}")
    print(f"Output root               : {CLOUD_DIR.resolve()}")
    print("="*60)


if __name__ == "__main__":
    preprocess_dataset()