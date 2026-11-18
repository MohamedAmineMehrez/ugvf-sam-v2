import sys, torch
sys.path.insert(0, '.')
from src.utils.data_loader import CarbideTileDataset

# Load same index from both
ds_1ch = CarbideTileDataset(data_root='data', split='train', in_channels=1, z_score=True, augment=False)
ds_2ch = CarbideTileDataset(data_root='data', split='train', in_channels=2, z_score=True, augment=False)

idx = 0
img_1ch = ds_1ch[idx][0]  # tuple: (image, mask, meta)
img_2ch = ds_2ch[idx][0]

print(f"1ch image: {img_1ch.shape}, mean={img_1ch.mean():.4f}")
print(f"2ch image: {img_2ch.shape}, ch0_mean={img_2ch[0].mean():.4f}, ch1_mean={img_2ch[1].mean():.4f}")

# 1ch was 0.5*SE2 + 0.5*InLens; mean of 2ch channels should match
merged = img_2ch.mean(dim=0, keepdim=True)
diff = torch.abs(img_1ch - merged).max()
print(f"\nMax diff between 1ch and mean(2ch): {diff:.6f}")
print(f"PASS" if diff < 0.05 else "FAIL — loaders are not equivalent")

# Check masks match
mask_1ch = ds_1ch[idx][1]
mask_2ch = ds_2ch[idx][1]
mask_diff = torch.abs(mask_1ch - mask_2ch).max()
print(f"Max mask diff: {mask_diff:.6f} ({'PASS' if mask_diff == 0 else 'FAIL'})")