"""RUN #7: SAM2 Fine-Tuned (Partial) — SegSEM protocol.

Monkey-patches @torch.no_grad off SAM2ImagePredictor methods, then uses the
predictor API normally with gradients enabled.
"""
import sys
import types
import argparse
import random
import torch
import numpy as np
import json
import logging
from pathlib import Path

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

from src.utils.data_loader import get_tile_loaders
from src.baselines.sam2_finetune import SegSEMLoss, SegSEMLossConfig, sample_point_in_mask
from torch.optim import AdamW


def load_sam2(device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ckpt = str(Path("models/sam2/sam2.1_hiera_large.pt").resolve())
    for cfg in [
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "sam2.1_hiera_l.yaml",
        str(Path("models/sam2/sam2.1_hiera_large.yaml").resolve()),
    ]:
        try:
            m = build_sam2(config_file=cfg, ckpt_path=ckpt, device=str(device))
            predictor = SAM2ImagePredictor(m)
            log.info("SAM2 loaded: %s", cfg)
            return predictor
        except Exception:
            continue
    raise RuntimeError("Failed to load SAM2")


def patch_predictor(predictor):
    """Remove @torch.no_grad from set_image and _predict so gradients flow."""
    import sam2.sam2_image_predictor as mod

    orig_set_image = mod.SAM2ImagePredictor.set_image.__wrapped__
    orig_predict = mod.SAM2ImagePredictor._predict.__wrapped__
    orig_prep = mod.SAM2ImagePredictor.predict

    def patched_set_image(self, image, **kw):
        with torch.enable_grad():
            return orig_set_image(self, image, **kw)

    def patched_predict(self, **kw):
        with torch.enable_grad():
            return orig_predict(self, **kw)

    predictor.set_image = types.MethodType(patched_set_image, predictor)
    predictor._predict = types.MethodType(patched_predict, predictor)


def main(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    rng = np.random.RandomState(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor = load_sam2(device)
    patch_predictor(predictor)
    model = predictor.model

    for p in model.sam_mask_decoder.parameters():
        p.requires_grad = False
    for p in model.image_encoder.parameters():
        p.requires_grad = True
    for p in model.sam_prompt_encoder.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info("Trainable: %s / %s", f"{trainable:,}", f"{total:,}")

    train_loader, _, _ = get_tile_loaders("data", batch_size=1, in_channels=1, num_workers=0)
    loss_fn = SegSEMLoss(SegSEMLossConfig(lambda_iou=0.5, lambda_count=0.1))
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-5, weight_decay=0.01,
    )

    model.train()
    best_loss = float("inf")
    patience_counter = 0
    train_losses = []

    for step, (images, masks_gt, meta) in enumerate(train_loader):
        if step >= 1000:
            break

        img = images[0, 0].numpy()
        gt = masks_gt[0, 0].numpy()

        rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)

        gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).float().to(device)
        row, col = sample_point_in_mask(torch.from_numpy(gt).float(), rng)
        pt_coords = torch.tensor([[col, row]], dtype=torch.float32, device=device)
        pt_labels = torch.tensor([1], dtype=torch.int32, device=device)

        predictor.reset_predictor()
        predictor.set_image(rgb)

        mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
            point_coords=pt_coords.cpu().numpy(),
            point_labels=pt_labels.cpu().numpy(),
            box=None,
            mask_logits=None,
            normalize_coords=True,
        )

        masks_logits, scores, logits_out = predictor._predict(
            point_coords=unnorm_coords,
            point_labels=labels,
            boxes=unnorm_box,
            mask_input=mask_input,
            multimask_output=True,
            return_logits=True,
        )

        probs = torch.sigmoid(masks_logits)
        best_idx = torch.argmax(scores).item()
        pred = probs[0, best_idx].unsqueeze(0).unsqueeze(0)

        loss, info = loss_fn(pred, gt_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 50:
            log.info("Early stop step %d, best=%.6f", step, best_loss)
            break

        if step % 10 == 0:
            log.info("Step %d: loss=%.6f IoU=%.4f", step, loss.item(), info["mean_iou"])

    log.info("Done: %d steps, best=%.6f", step + 1, best_loss)

    ckpt_dir = Path("experiments/baselines/checkpoints/sam2_finetuned")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / "best_model.pt")

    summary = {
        "baseline": "sam2_finetuned",
        "status": "completed",
        "seed": seed,
        "total_steps": step + 1,
        "best_loss": best_loss,
        "trainable_params": trainable,
        "total_params": total,
        "loss_history": train_losses,
    }
    with open("experiments/baselines/results/sam2_finetuned_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("SAM2 fine-tuned: %d steps, best=%.6f" % (step + 1, best_loss))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RUN #7 SAM2 partial FT (SegSEM), seed-controlled.")
    ap.add_argument("--seed", type=int, default=42)
    main(seed=ap.parse_args().seed)
