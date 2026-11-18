"""P1+P5 harness (USER-RUN GPU, ~30-60min): prompt × RGB ablation on 192 test tiles.
Uses real SAM2 weights (frozen) + v2 head as-is. No training.
Usage:
  .venv311\\Scripts\\python.exe analysis\\prompt_rgb_ablation.py --num-tiles 20 --top-k 50
Paste printed table back. Full 192-tile run only if 20-tile looks sane.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np, torch
from src.utils.data_loader import CarbideTileDataset
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper, gt_mask_to_component_boxes
from src.utils.metrics import dice_score

def run(num_tiles=20, top_k=50, device="cuda"):
    ds=CarbideTileDataset(str(ROOT/"data"),split="test",augment=False,seed=42)
    w=SAM2Wrapper(device=device, mock_mode=False)  # real weights
    try: w.load_head(str(ROOT/"experiments"/"checkpoints"/"evidential_stage2_v2"/"best_head.pt"))
    except Exception as e: print("head load warn:",e)
    w.eval()
    rows=[]
    for idx in range(min(num_tiles,len(ds))):
        item = ds[idx]  # CarbideTileDataset returns (image, mask, meta)
        if isinstance(item,(list,tuple)) and len(item)==3:
            img, gt, _meta = item
        elif isinstance(item,(list,tuple)):
            img, gt = item[0], item[1]
        else:
            continue
        if not torch.is_tensor(img): continue
        img1=img[:1] if img.shape[0]>=1 else img
        g=np.asarray(gt).squeeze()>0.5
        boxes=gt_mask_to_component_boxes(g, min_area_px=9)
        for rgb in ["legacy","minmax","zscore"]:
            w.rgb_mode=rgb
            t0=time.time()
            r0=w.predict(img1.to(device))
            d0=dice_score(r0.probs.detach().cpu().numpy(), np.asarray(gt).squeeze()[None,None])
            rm=w.predict_multi_box(img1.to(device), boxes=torch.as_tensor(boxes), top_k=top_k) if len(boxes) else r0
            dm=dice_score(rm.probs.detach().cpu().numpy(), np.asarray(gt).squeeze()[None,None])
            rows.append((idx,rgb,len(boxes),round(float(d0),4),round(float(dm),4),round(time.time()-t0,1)))
            print(rows[-1])
    print("DONE — columns: (tile,rgb,nboxes,dice_grid,dice_multibox,sec). Paste back.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--num-tiles",type=int,default=20); ap.add_argument("--top-k",type=int,default=50); ap.add_argument("--device",default="cuda")
    a=ap.parse_args(); run(a.num_tiles,a.top_k,a.device)
