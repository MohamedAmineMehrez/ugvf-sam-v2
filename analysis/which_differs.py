"""Which tensors differ, and are backbone params frozen? (CPU, instant)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.baselines.deeplabv3plus import DeepLabV3Plus

a = torch.load("experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt", map_location="cpu", weights_only=False)
b = torch.load("experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt", map_location="cpu", weights_only=False)
sa, sb = a["model_state_dict"], b["model_state_dict"]
diff = [(k, float((sa[k].float() - sb[k].float()).abs().max().item())) for k in sa if torch.is_tensor(sa[k])]
diff.sort(key=lambda t: -t[1])
print("total tensors:", len(diff))
print("top-10 differing:", [(k, round(v, 4)) for k, v in diff[:10]])
print("zero-diff count:", sum(1 for _, v in diff if v == 0.0))
print("zero-diff names:", [k for k, v in diff if v == 0.0][:20])

m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
n_params = sum(p.numel() for p in m.parameters())
n_frozen = sum(p.numel() for p in m.parameters() if not p.requires_grad)
bufs = sum(t.numel() for t in m.buffers())
print(f"model params: {n_params}, frozen params: {n_frozen}, buffers: {bufs}")
print("param names sample:", [n for n, _ in list(m.named_parameters())[:3]])
print("DONE")
