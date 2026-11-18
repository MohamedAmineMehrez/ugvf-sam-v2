"""P0 harness (USER-RUN, ~1-2h GPU/CPU): multi-seed ECE/AUROC/Dice.
Reads T4 checkpoints as-is, no retraining. Run and paste output back.
Usage:
  .venv311\\Scripts\\python.exe analysis\\eval_calibration_seeds.py --seeds 42,0,1 --num-tiles 192
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from src.utils.data_loader import get_tile_loaders
from src.utils.metrics import dice_score, iou_score, expected_calibration_error, auroc_uncertainty
from src.stage2_sam2.uncertainty import uncertainty_to_errors

def eval_unet(seed=42, limit=192):
    from src.stage3_unet.model import UNet
    ckpt = ROOT/"experiments"/"checkpoints"/"unet"/"best_model.pt"
    # supports both plain state_dict and dict-wrapped checkpoints
    sd = torch.load(str(ckpt), map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
    m = UNet(in_channels=2); m.load_state_dict(sd, strict=False); m.eval()
    _, _, loader = get_tile_loaders(str(ROOT/"data"), batch_size=32, in_channels=2, num_workers=0, seed=seed)
    ds, ps, es, au = [], [], [], []
    n=0
    with torch.no_grad():
        for img, gt in loader:
            if n>=limit: break
            p = torch.sigmoid(m(img)) if m(img).shape==img.shape[:1]+(1,)+img.shape[2:] else m(img)
            # generic: assume model returns [B,1,H,W] logits/probs
            try: prob = torch.sigmoid(m(img))
            except Exception: prob = m(img)
            prob = prob[:, :1]
            for i in range(prob.shape[0]):
                pr, g = prob[i:i+1], gt[i:i+1]
                ds.append(dice_score(pr.numpy(), g.numpy()))
                # ECE/AUROC need probs+errors flattened
                e = expected_calibration_error(pr.numpy().ravel(), g.numpy().ravel())
                es.append(e)
                err = uncertainty_to_errors(pr, g)
                # dummy U=|prob-0.5|*2 as placeholder when no head U available
                u = (abs(pr-0.5)*2).clamp(0,1)
                try: au.append(auroc_uncertainty(u.numpy().ravel(), err.numpy().ravel()))
                except Exception: pass
            n += img.shape[0]
    return {"seed":seed,"n":n,"dice_mean":float(np.mean(ds)),"dice_std":float(np.std(ds)),
            "ece_mean":float(np.mean(es)),"auroc_mean":float(np.mean(au)) if au else None}

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--seeds",default="42,0,1"); ap.add_argument("--num-tiles",type=int,default=192)
    a=ap.parse_args()
    out=[]
    for s in [int(x) for x in a.seeds.split(",")]:
        r=eval_unet(s,a.num_tiles); print(r); out.append(r)
    Path(ROOT/"analysis"/"outputs").mkdir(exist_ok=True)
    Path(ROOT/"analysis"/"outputs"/"p0_calibration_seeds.json").write_text(json.dumps(out,indent=2))
    print("saved analysis/outputs/p0_calibration_seeds.json — paste this file back")
