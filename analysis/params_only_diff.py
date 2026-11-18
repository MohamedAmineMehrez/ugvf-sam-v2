"""Params-only diff (exclude BN buffers/counters) + head-only diff. CPU instant."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.baselines.deeplabv3plus import DeepLabV3Plus

m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
pnames = {n for n, _ in m.named_parameters()}

a = torch.load("experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt", map_location="cpu", weights_only=False)
b = torch.load("experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt", map_location="cpu", weights_only=False)
sa, sb = a["model_state_dict"], b["model_state_dict"]
pdiff = [(k, float((sa[k].float() - sb[k].float()).abs().max().item())) for k in sa if k in pnames]
pdiff.sort(key=lambda t: -t[1])
print("param tensors:", len(pdiff))
print("differing params:", sum(1 for _, v in pdiff if v > 0))
print("max param diff:", round(pdiff[0][1], 6), "at", pdiff[0][0])
print("top-5:", [(k, round(v, 6)) for k, v in pdiff[:5]])
headd = [(k, v) for k, v in pdiff if "aspp" in k.lower() or "decoder" in k.lower() or "classifier" in k.lower() or "head" in k.lower()]
print("head-ish params:", len(headd), "max:", round(max(v for _, v in headd), 6) if headd else None)
print("DONE")
