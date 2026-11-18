"""RUN #6: SAM2 Zero-Shot Evaluation with oracle box prompts from GT."""
import sys
import torch
import numpy as np
import json
import logging
from pathlib import Path

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO)

from src.utils.data_loader import get_tile_loaders
from src.utils.metrics import dice_score, iou_score, precision_score, recall_score
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = SAM2Wrapper(
        checkpoint="models/sam2/sam2.1_hiera_large.pt",
        config_file="models/sam2/sam2.1_hiera_large.yaml",
        device=str(device),
    )

    _, _, test_loader = get_tile_loaders("data", batch_size=1, in_channels=1, num_workers=0)

    all_dice, all_iou, all_prec, all_rec = [], [], [], []

    for images, masks, meta in test_loader:
        img = images[0]
        gt = masks[0, 0].numpy()

        ys, xs = np.where(gt > 0.5)
        if len(ys) == 0:
            continue

        box = torch.tensor([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])

        with torch.no_grad():
            result = wrapper.predict(img, box=box)

        pred = result.probs[0, 0].cpu().numpy()
        pred_bin = (pred > 0.5).astype(np.float32)

        all_dice.append(dice_score(pred_bin, gt, threshold=0.5))
        all_iou.append(iou_score(pred_bin, gt, threshold=0.5))
        all_prec.append(precision_score(pred_bin, gt, threshold=0.5))
        all_rec.append(recall_score(pred_bin, gt, threshold=0.5))

    summary = {
        "baseline": "sam2_zero_shot",
        "prompt": "oracle_box_from_gt",
        "dice": float(np.median(all_dice)),
        "iou": float(np.median(all_iou)),
        "precision": float(np.median(all_prec)),
        "recall": float(np.median(all_rec)),
        "n_tiles": len(all_dice),
    }
    out = Path("experiments/baselines/results/sam2_zero_shot_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"SAM2 zero-shot: Dice={summary['dice']:.4f} IoU={summary['iou']:.4f}")
    print(f"  Prec={summary['precision']:.4f} Rec={summary['recall']:.4f}")


if __name__ == "__main__":
    main()
