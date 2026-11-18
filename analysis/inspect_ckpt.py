"""Inspect checkpoint structure (CPU, instant)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

for tag, ck in [("live42", "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt"),
                ("seed1", "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt")]:
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    print("=" * 60)
    print(tag, type(sd))
    if isinstance(sd, dict):
        keys = list(sd.keys())
        print("top keys:", keys[:10])
        inner = sd.get("model_state_dict", None)
        print("has model_state_dict:", inner is not None)
        src = inner if inner is not None else sd
        tk = [k for k in src.keys()][:3]
        print("sample tensor keys:", tk)
        t0 = src[tk[0]]
        print("first tensor:", tuple(t0.shape), float(t0.float().flatten()[0]), float(t0.float().flatten()[-1]))
print("DONE")
