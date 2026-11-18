import cv2
import numpy as np
import tifffile
from pathlib import Path

# Paths for training images and hold-out images
img_dirs = [
    (Path('data/cloud/preprocessed/images'), Path('data/cloud/preprocessed/labels')),
    (Path('data/cloud/preprocessed/hold-out'), Path('data/cloud/preprocessed/hold-out'))
]

out_dir = Path('experiments/qa/mask_alignment')
out_dir.mkdir(parents=True, exist_ok=True)

processed_count = 0

for img_dir, mask_dir in img_dirs:
    if not img_dir.exists():
        continue
    
    for img_path in sorted(img_dir.glob('*.tif')):
        # Look for corresponding label png
        mask_path = mask_dir / f"{img_path.stem}_label.png"
        if not mask_path.exists():
            mask_path = mask_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            print(f"[!] Mask not found for {img_path.name}")
            continue

        # Load 16-bit / float SEM tif image
        img = tifffile.imread(str(img_path))
        if img.dtype != np.uint8:
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = ((img - img_min) / (img_max - img_min) * 255.0).astype(np.uint8)
            else:
                img = img.astype(np.uint8)

        # Load 8-bit mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            print(f'[!] Failed to load {img_path.name}')
            continue

        assert mask.shape == img.shape, f'SHAPE MISMATCH: {img_path.name} (img: {img.shape}, mask: {mask.shape})'
        uniques = np.unique(mask)
        print(f'[OK] {img_path.name}: shape={img.shape}, mask_values={uniques}')

        # Create 3-channel overlay
        if len(img.shape) == 2:
            overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            overlay = img.copy()

        # Draw green contours around carbides (mask > 0)
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)

        cv2.imwrite(str(out_dir / f'{img_path.stem}_overlay.png'), overlay)
        processed_count += 1

print(f'\n[DONE] Generated {processed_count} overlay images in {out_dir}. Inspect visually!')


