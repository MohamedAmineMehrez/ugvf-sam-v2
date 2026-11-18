from src.utils.data_loader import CarbideWholeImageDataset
import numpy as np

ds = CarbideWholeImageDataset('data')
total_carb = 0
total_px = 0

for img, mask, meta in ds:
    frac = mask.mean().item()
    total_carb += mask.sum().item()
    total_px += mask.numel()
    print(f"{meta['stem']}: {frac:.4f}")

print(f"\nOverall carbide fraction: {total_carb/total_px:.4f}")