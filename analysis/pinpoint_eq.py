"""Pinpoint where equality appears: file bytes -> state -> model -> fp. CPU instant."""
import sys, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.baselines.deeplabv3plus import DeepLabV3Plus

W = "decoder.refine.1.block.1.weight"

def fp_of_state(state):
    keys = sorted(k for k in state.keys() if torch.is_tensor(state[k]))
    blob = b"".join(state[k].float().flatten()[:20000].numpy().tobytes() for k in keys)
    return hashlib.sha1(blob).hexdigest()[:8]

for tag, ck in [("live42", "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt"),
                ("seed1", "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt")]:
    raw = Path(ck).read_bytes()
    print(tag, "file sha:", hashlib.sha1(raw).hexdigest()[:8])
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    st = sd.get("model_state_dict", sd)
    print(tag, "state fp:", fp_of_state(st), "W[0,0,0,0]:", round(float(st[W].flatten()[0]), 8))
    m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
    m.load_state_dict(st, strict=False)
    print(tag, "model W[0,0,0,0]:", round(float(m.state_dict()[W].flatten()[0]), 8))
print("DONE")
