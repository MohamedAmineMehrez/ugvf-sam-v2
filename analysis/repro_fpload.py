"""Reproduce in-process double-load fingerprint (CPU ~1 min)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
import hashlib
import torch
from evaluate_all import _detect_unet_arch
from src.baselines.deeplabv3plus import DeepLabV3Plus

dev = torch.device("cpu")
for tag, ck in [("live42", "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt"),
                ("seed1", "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt")]:
    sd = torch.load(ck, map_location=dev, weights_only=False)
    state = sd.get("model_state_dict", sd)
    arch = _detect_unet_arch(state)
    m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False)
    print(tag, "arch:", arch, "n_tensors:", len(state))
    missing, unexpected = m.load_state_dict(state, strict=False)
    print(tag, "missing:", len(missing), "unexpected:", len(unexpected))
    flat = torch.cat([p.detach().flatten()[:20000].cpu() for p in m.parameters()]).numpy().tobytes()
    print(tag, "fp:", hashlib.sha1(flat).hexdigest()[:8])
print("DONE")
