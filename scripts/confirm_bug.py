import sys, torch, numpy as np
from pathlib import Path
import inspect
sys.path.insert(0, '.')
from src.utils.data_loader import _load_tif, CarbideTileDataset

pt_file = Path(r'data\cloud\processed_tiles\images\image_00000.pt')

print("=" * 60)
print("TEST 1: _load_tif with in_channels=1 (default)")
print("=" * 60)
arr_1ch = _load_tif(pt_file, in_channels=1)
print(f"  shape={arr_1ch.shape}, min={arr_1ch.min():.4f}, max={arr_1ch.max():.4f}")

print("\n" + "=" * 60)
print("TEST 2: _load_tif with in_channels=2")
print("=" * 60)
arr_2ch = _load_tif(pt_file, in_channels=2)
print(f"  shape={arr_2ch.shape}, min={arr_2ch.min():.4f}, max={arr_2ch.max():.4f}")
print(f"  ch0 mean={arr_2ch[0].mean():.4f}, std={arr_2ch[0].std():.4f}")
print(f"  ch1 mean={arr_2ch[1].mean():.4f}, std={arr_2ch[1].std():.4f}")

print("\n" + "=" * 60)
print("TEST 3: CarbideTileDataset with in_channels=2")
print("=" * 60)
ds = CarbideTileDataset(
    data_root='data',
    split='train',
    in_channels=2,
    z_score=True
)
sample = ds[0]
print(f"  Dataset returns type: {type(sample)}")

if isinstance(sample, dict):
    img = sample['image']
    mask = sample['mask']
elif isinstance(sample, (tuple, list)):
    img = sample[0]
    mask = sample[1]
else:
    raise TypeError(f"Unexpected type: {type(sample)}")

print(f"  image shape={img.shape}, dtype={img.dtype}")
print(f"  image min={img.min():.4f}, max={img.max():.4f}")
if img.shape[0] == 2:
    print(f"  ch0 mean={img[0].mean():.4f}, std={img[0].std():.4f}")
    print(f"  ch1 mean={img[1].mean():.4f}, std={img[1].std():.4f}")
print(f"  mask shape={mask.shape}, unique={torch.unique(mask).tolist()}, mean={mask.mean():.4f}")

print("\n" + "=" * 60)
print("TEST 4: Check if Dataset passes in_channels to _load_tif")
print("=" * 60)
source = inspect.getsource(CarbideTileDataset.__getitem__)
print(source)