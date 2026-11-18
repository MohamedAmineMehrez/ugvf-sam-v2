"""LoRA-r4 SAM2 encoder adaptation (USER-RUN GPU, 1-3h, SegSEM protocol).

Freezes everything except LoRA adapters (r=4) on image encoder + full
prompt encoder (tiny). Same data/loss/prompts as run7_sam2_finetune.py
(1 random interior point/instance, SegSEM IoU+count loss, AdamW).
Saves to experiments/baselines/checkpoints/sam2_lora_r4/ — never touches
sam2_finetuned/. Inference only via SAM2Wrapper afterwards.

Usage:
  .venv311\\Scripts\\python.exe analysis\\run7_lora.py --device cuda --max-steps 1000 --rank 4
Paste final lines + analysis/outputs/sam2_lora_r4_summary.json back.
"""
from __future__ import annotations
import argparse, json, sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("run7_lora")

from src.utils.data_loader import get_tile_loaders
from src.baselines.sam2_finetune import SegSEMLoss, SegSEMLossConfig, sample_point_in_mask
from torch.optim import AdamW


def load_sam2(device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    ckpt = str((ROOT / "models/sam2/sam2.1_hiera_large.pt").resolve())
    for cfg in ["configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_l.yaml",
                str((ROOT / "models/sam2/sam2.1_hiera_large.yaml").resolve())]:
        try:
            m = build_sam2(config_file=cfg, ckpt_path=ckpt, device=str(device))
            log.info("SAM2 loaded: %s", cfg)
            return SAM2ImagePredictor(m)
        except Exception:
            continue
    raise RuntimeError("Failed to load SAM2")


def patch_predictor(predictor):
    import sam2.sam2_image_predictor as mod
    orig_set_image = mod.SAM2ImagePredictor.set_image.__wrapped__
    orig_predict = mod.SAM2ImagePredictor._predict.__wrapped__

    def patched_set_image(self, image, **kw):
        with torch.enable_grad():
            return orig_set_image(self, image, **kw)

    def patched_predict(self, **kw):
        with torch.enable_grad():
            return orig_predict(self, **kw)

    predictor.set_image = types.MethodType(patched_set_image, predictor)
    predictor._predict = types.MethodType(patched_predict, predictor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=50)
    a = ap.parse_args()

    device = torch.device(a.device)
    predictor = load_sam2(device)
    patch_predictor(predictor)
    model = predictor.model

    for p in model.parameters():
        p.requires_grad = False
    for p in model.sam_mask_decoder.parameters():
        p.requires_grad = False

    # LoRA on image encoder only (decoder stays frozen per SegSEM III-B)
    from peft import LoraConfig, get_peft_model
    import torch.nn as nn
    names = [n for n, m in model.image_encoder.named_modules() if isinstance(m, nn.Linear)]
    # prefer attention + mlp linears; fall back to all linears with qkv/proj/fc
    cands = [n.split(".")[-1] for n in names]
    targets = sorted({t for t in cands if any(k in t for k in ("qkv", "proj", "fc1", "fc2", "q_proj", "k_proj", "v_proj", "o_proj"))})
    if not targets:
        targets = ["qkv"]
    log.info("LoRA targets: %s (%d linears total)", targets, len(names))
    cfg = LoraConfig(r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05,
                     bias="none", target_modules=targets)
    model.image_encoder = get_peft_model(model.image_encoder, cfg)
    model.image_encoder.train()
    for p in model.sam_prompt_encoder.parameters():
        p.requires_grad = True  # tiny, full FT per SegSEM (image+prompt encoders)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("Trainable (LoRA+prompt): %s / %s", f"{trainable:,}", f"{total:,}")

    train_loader, _, _ = get_tile_loaders("data", batch_size=1, in_channels=1, num_workers=0)
    loss_fn = SegSEMLoss(SegSEMLossConfig(lambda_iou=0.5, lambda_count=0.1))
    opt = AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    model.train()
    best, pat, hist = float("inf"), 0, []
    step = 0
    for step, (images, masks_gt, meta) in enumerate(train_loader):
        if step >= a.max_steps:
            break
        img = images[0, 0].numpy()
        gt = masks_gt[0, 0].numpy()
        rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)
        gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).float().to(device)
        row, col = sample_point_in_mask(torch.from_numpy(gt).float())
        pt_c = torch.tensor([[col, row]], dtype=torch.float32, device=device)
        pt_l = torch.tensor([1], dtype=torch.int32, device=device)
        predictor.reset_predictor()
        predictor.set_image(rgb)
        mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
            point_coords=pt_c.cpu().numpy(), point_labels=pt_l.cpu().numpy(),
            box=None, mask_logits=None, normalize_coords=True)
        masks_logits, scores, _ = predictor._predict(
            point_coords=unnorm_coords, point_labels=labels, boxes=unnorm_box,
            mask_input=mask_input, multimask_output=True, return_logits=True)
        probs = torch.sigmoid(masks_logits)
        pred = probs[0, torch.argmax(scores).item()].unsqueeze(0).unsqueeze(0)
        loss, info = loss_fn(pred, gt_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if loss.item() < best:
            best, pat = loss.item(), 0
        else:
            pat += 1
        if pat >= a.patience:
            log.info("Early stop step %d best=%.6f", step, best)
            break
        if step % 10 == 0:
            log.info("Step %d loss=%.6f IoU=%.4f", step, loss.item(), info["mean_iou"])
    log.info("Done %d steps best=%.6f", step + 1, best)
    out = ROOT / "experiments" / "baselines" / "checkpoints" / "sam2_lora_r4"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "best_model.pt")
    (ROOT / "analysis" / "outputs").mkdir(exist_ok=True)
    summ = {"baseline": "sam2_lora_r4", "status": "completed", "total_steps": step + 1,
            "best_loss": best, "trainable_params": trainable, "total_params": total,
            "rank": a.rank, "lr": a.lr, "loss_history": hist}
    (ROOT / "analysis" / "outputs" / "sam2_lora_r4_summary.json").write_text(json.dumps(summ, indent=2))
    print("SAM2-LoRA done: %d steps best=%.6f trainable=%s" % (step + 1, best, f"{trainable:,}"))


if __name__ == "__main__":
    main()
