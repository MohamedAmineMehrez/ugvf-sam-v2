"""Pick failure-gallery tiles (CPU <1 min). Prints bottom-5 Dice rows per baseline.
Usage: python analysis/pick_failures.py
Paste output back.
"""
from __future__ import annotations
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "experiments" / "baselines" / "results"
for b in ["unet", "attention_unet", "deeplabv3plus", "sam2_zero_shot", "sam2_finetuned", "yolo_seg", "segsem_repro", "sauvola"]:
    p = R / f"{b}_per_tile.csv"
    if not p.exists():
        print(b, "MISSING")
        continue
    rows = list(csv.DictReader(p.open()))
    scored = sorted(enumerate(rows), key=lambda t: float(t[1]["dice"]))
    worst = [(i, round(float(r["dice"]), 4), round(float(r["hausdorff_95"]), 1)) for i, r in scored[:5]]
    print(f"{b}: {worst}  (tile_idx, dice, hd95)")
print("Gallery files: experiments/baselines/qualitative/tile_XX_<baseline>.png — match XX to tile_idx above.")
