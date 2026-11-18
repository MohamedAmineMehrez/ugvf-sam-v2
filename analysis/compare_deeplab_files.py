"""Decisive: are deeplab seed42 vs seed1 files functionally identical? (CPU ~1-2 min)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch, numpy as np

a = torch.load("experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt", map_location="cpu", weights_only=False)
b = torch.load("experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt", map_location="cpu", weights_only=False)
sa, sb = a.get("model_state_dict", a), b.get("model_state_dict", b)
print("keys equal:", set(sa.keys()) == set(sb.keys()), f"({len(sa)} tensors)")
ndiff, maxd = 0, 0.0
for k in sa:
    if not torch.is_tensor(sa[k]):
        continue
    d = (sa[k].float() - sb[k].float()).abs().max().item()
    maxd = max(maxd, d)
    if d > 0:
        ndiff += 1
print(f"tensors differing: {ndiff}, max abs diff: {maxd:.6f}")

from src.baselines.deeplabv3plus import DeepLabV3Plus
from src.utils.data_loader import get_tile_loaders
from src.utils.metrics import dice_score
_, _, loader = get_tile_loaders("data", batch_size=1, seed=42, in_channels=2, num_workers=0)
imgs = []
for img, m, _ in loader:
    imgs.append((img, m))
    if len(imgs) >= 4:
        break
for name, s in [("seed42", sa), ("seed1", sb)]:
    m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
    m.load_state_dict(s, strict=True)
    m.eval()
    with torch.no_grad():
        for i, (img, gt) in enumerate(imgs):
            p = torch.sigmoid(m(img)).numpy()
            g = gt.numpy()
            print(f"{name} tile{i} dice={(2*( (p>0.5)*g ).sum()/( ((p>0.5).sum()+g.sum()) +1e-8)):.4f} pmean={p.mean():.4f}")
print("DONE")
