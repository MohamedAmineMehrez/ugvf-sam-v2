"""Eval LoRA checkpoint on 192 test tiles, GT-box protocol (USER-RUN GPU ~15-30min).
Usage:
  python analysis/eval_lora.py --device cuda
Paste printed means back.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
import logging
logging.basicConfig(level=logging.WARNING)
from src.utils.data_loader import get_tile_loaders

def main(device="cuda"):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from peft import LoraConfig, get_peft_model
    import torch.nn as nn
    ckpt = str((ROOT / "models/sam2/sam2.1_hiera_large.pt").resolve())
    sam2_model = build_sam2(config_file="configs/sam2.1/sam2.1_hiera_l.yaml", ckpt_path=ckpt, device=device)
    names = [n for n, m in sam2_model.image_encoder.named_modules() if isinstance(m, nn.Linear)]
    cands = sorted({n.split(".")[-1] for n in names if any(k in n.split(".")[-1] for k in ("qkv", "proj", "fc1", "fc2"))}) or ["qkv"]
    sam2_model.image_encoder = get_peft_model(sam2_model.image_encoder, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, bias="none", target_modules=cands))
    state = torch.load(str(ROOT / "experiments/baselines/checkpoints/sam2_lora_r4/best_model.pt"), map_location=device, weights_only=False)
    sam2_model.load_state_dict(state, strict=False)
    sam2_model.eval()
    predictor = SAM2ImagePredictor(sam2_model)
    _, _, loader = get_tile_loaders("data", batch_size=8, in_channels=1, num_workers=0, seed=42)
    from src.utils.metrics import dice_score
    ds = []
    with torch.no_grad():
        for images, masks, meta in loader:
            for i in range(images.shape[0]):
                img = images[i, 0].numpy()
                gt = masks[i].numpy().squeeze()
                H, W = gt.shape[-2:]
                if (gt > 0.5).sum() == 0:
                    continue
                rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
                rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)
                ys, xs = np.where(gt > 0.5)
                box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)
                predictor.reset_predictor()
                predictor.set_image(rgb)
                out = predictor.predict(box=box, multimask_output=True)
                best = int(np.argmax(np.asarray(out[1])))
                pred = np.asarray(out[0][best], dtype=np.float32)
                if pred.shape != (H, W):
                    import cv2
                    pred = cv2.resize(pred.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
                inter = (pred * (gt > 0.5)).sum()
                d = 2 * inter / (pred.sum() + (gt > 0.5).sum() + 1e-8)
                ds.append(d)
    import numpy as _np
    print(f"LoRA-r4 GT-box tile Dice mean={_np.mean(ds):.4f} std={_np.std(ds):.4f} n={len(ds)} (T4 FT was 0.6734)")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    main(ap.parse_args().device)
