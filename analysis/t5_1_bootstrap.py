"""T5.1 core metrics with bootstrap 95% CIs from existing per-tile CSVs (CPU <2 min).
No GPU, no retraining. Handles inf HD95 (empty tiles) via median/IQR + %inf.
Usage: python analysis/t5_1_bootstrap.py
Writes analysis/outputs/t5_1_core_metrics.json and prints markdown table.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "experiments" / "baselines" / "results"
BASES = ["sauvola", "unet", "attention_unet", "deeplabv3plus",
         "sam2_zero_shot", "sam2_finetuned", "yolo_seg", "segsem_repro"]
METS = ["dice", "iou", "precision", "recall", "hausdorff_95", "compactness_error"]

import random
random.seed(42)

def load(b):
    with open(R / f"{b}_per_tile.csv") as f:
        return list(csv.DictReader(f))

out = {}
for b in BASES:
    rows = load(b)
    n = len(rows)
    res = {"n_tiles": n}
    for m in METS:
        vals = [float(r[m]) for r in rows]
        finite = [v for v in vals if v != float("inf") and v == v]
        res[m + "_mean"] = sum(finite) / max(len(finite), 1)
        s = sorted(finite)
        res[m + "_median"] = s[len(s) // 2] if s else float("nan")
        res[m + "_q25"] = s[len(s) // 4] if s else float("nan")
        res[m + "_q75"] = s[3 * len(s) // 4] if s else float("nan")
        if m == "hausdorff_95":
            res["hd95_pct_inf"] = sum(1 for v in vals if v == float("inf")) / n * 100
        # bootstrap 95% CI of mean (B=2000, finite only)
        B, means, N = 2000, [], len(finite)
        for _ in range(B):
            means.append(sum(finite[random.randrange(N)] for _ in range(N)) / N)
        means.sort()
        res[m + "_ci95"] = [means[int(0.025 * B)], means[int(0.975 * B)]]
    out[b] = res

(ROOT / "analysis" / "outputs").mkdir(exist_ok=True)
(ROOT / "analysis" / "outputs" / "t5_1_core_metrics.json").write_text(json.dumps(out, indent=2))
print("| Method | Dice mean [95% CI] | IoU | Prec | Rec | HD95 med [IQR] (%inf) | Cerr |")
for b in BASES:
    r = out[b]
    print(f"| {b} | {r['dice_mean']:.4f} [{r['dice_ci95'][0]:.4f},{r['dice_ci95'][1]:.4f}] | "
          f"{r['iou_mean']:.4f} | {r['precision_mean']:.4f} | {r['recall_mean']:.4f} | "
          f"{r['hausdorff_95_median']:.2f} [{r['hausdorff_95_q25']:.2f},{r['hausdorff_95_q75']:.2f}] ({r['hd95_pct_inf']:.1f}%) | "
          f"{r['compactness_error_mean']:.2f} |")
print("Wrote analysis/outputs/t5_1_core_metrics.json (single-seed tile bootstrap; multi-seed retrain still open).")
