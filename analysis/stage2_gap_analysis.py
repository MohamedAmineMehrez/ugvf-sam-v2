"""
analysis/stage2_gap_analysis.py
===============================
Read-only T4 + Stage-2 gap analysis (no retraining, no file modifications).

Reads (all pre-existing, never written):
  - experiments/baselines/table2_draft.csv
  - experiments/baselines/results/*_summary.json
  - experiments/results/T3.2_baseline_diagnostics.json
  - experiments/results/beta_search_summary.json (if present)
  - reports/T3.2_baseline_diagnostics.md (parsed manually, not modified)

Outputs to stdout only (caller may redirect). No checkpoints loaded,
no training, CPU-only.

Usage:
    python analysis/stage2_gap_analysis.py
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T4_CSV = ROOT / "experiments" / "baselines" / "table2_draft.csv"
RESULTS_DIR = ROOT / "experiments" / "baselines" / "results"
T32_JSON = ROOT / "experiments" / "results" / "T3.2_baseline_diagnostics.json"


def load_t4():
    rows = []
    with open(T4_CSV, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_summaries():
    out = {}
    for p in sorted(RESULTS_DIR.glob("*_summary.json")):
        try:
            out[p.stem.replace("_summary", "")] = json.loads(p.read_text())
        except Exception as e:
            out[p.stem] = {"_error": str(e)}
    return out


def main():
    print("=" * 72)
    print("T4 + Stage-2 gap analysis (read-only)")
    print("=" * 72)
    print(f"ROOT: {ROOT}")
    print(f"T4 CSV exists: {T4_CSV.exists()} -> {T4_CSV}")
    print(f"T3.2 JSON exists: {T32_JSON.exists()} -> {T32_JSON}")
    print()

    if not T4_CSV.exists():
        print("FATAL: T4 table missing. Cannot contextualise SAM2.")
        sys.exit(2)

    rows = load_t4()
    print(f"Loaded {len(rows)} T4 rows from table2_draft.csv (n_tiles column included)")
    print()
    print("--- T4 unified table (as stored, RUN #8 post-fix, n=192 tiles each) ---")
    hdr = ["Baseline", "Dice", "IoU", "Precision", "Recall", "HD95 (px)", "Compactness Error", "n_tiles"]
    print(" | ".join(hdr))
    for r in rows:
        print(" | ".join(str(r.get(h, "")) for h in hdr))
    print()

    # Identify best non-SAM2 baseline and SAM2 variants
    def f(x):
        try:
            return float(x)
        except Exception:
            return float("-inf")

    # Best by Dice among unet / attention_unet / deeplabv3plus
    candidates = [r for r in rows if r["Baseline"] in ("unet", "attention_unet", "deeplabv3plus")]
    best = max(candidates, key=lambda r: f(r["Dice"]))
    print(f"Best dense baseline by Dice: {best['Baseline']} Dice={best['Dice']} IoU={best['IoU']} HD95={best['HD95 (px)']}")

    for name in ("sam2_zero_shot", "sam2_finetuned", "segsem_repro", "yolo_seg", "sauvola"):
        r = next((x for x in rows if x["Baseline"] == name), None)
        if r is None:
            continue
        gap = f(best["Dice"]) - f(r["Dice"])
        print(f"  Gap {best['Baseline']} - {name}: Dice {best['Dice']} - {r['Dice']} = {gap:.4f} | "
              f"IoU gap {f(best['IoU'])-f(r['IoU']):.4f} | HD95 {best['HD95 (px)']} vs {r['HD95 (px)']}")

    print()
    print("--- Per-baseline JSON summaries (mean/median/std where available) ---")
    sums = load_summaries()

    def fmt(x, nd=4):
        try:
            return f"{float(x):.{nd}f}"
        except Exception:
            return str(x)

    for k in sorted(sums):
        s = sums[k]
        if "_error" in s:
            print(f"{k}: ERROR {s['_error']}")
            continue
        print(f"{k}: Dice mean={fmt(s.get('dice'))} median={fmt(s.get('dice_median'))} "
              f"std={fmt(s.get('dice_std'))} | IoU={fmt(s.get('iou'))} "
              f"P={fmt(s.get('precision'))} R={fmt(s.get('recall'))} "
              f"HD95={fmt(s.get('hausdorff_95'),2)} n={s.get('n_tiles','?')}")

    print()
    print("--- Stage-2 standalone context from T3.2 diagnostics JSON ---")
    if T32_JSON.exists():
        d = json.loads(T32_JSON.read_text())
        agg = d.get("aggregate", {})
        print(f"Full-image selected-config trace (beta=16, T=0.5, all-box, 3 holdout images):")
        print(f"  sam2_mean_dice={agg.get('sam2_mean_dice')} std={agg.get('sam2_std_dice')} "
              f"min={agg.get('sam2_min_dice')} max={agg.get('sam2_max_dice')}")
        print(f"  unet_mean_dice={agg.get('unet_mean_dice')} std={agg.get('unet_std_dice')}")
        print(f"  blended_mean_dice={agg.get('blended_mean_dice')} levelset_mean={agg.get('levelset_mean_dice')}")
        for pi in d.get("per_image", []):
            fm = pi.get("full_metrics", {})
            print(f"  {pi.get('image')}: sam2={pi.get('stage_sam2_dice'):.4f} "
                  f"unet={pi.get('stage_unet_dice'):.4f} blend={pi.get('stage_blended_dice'):.4f} "
                  f"LS={pi.get('stage_levelset_dice'):.4f} | ECE={fm.get('ece')} AUROC={fm.get('auroc')} "
                  f"HD={fm.get('hausdorff')}")
        # Explicit gap statement required by task
        try:
            gap_full = float(agg["unet_mean_dice"]) - float(agg["sam2_mean_dice"])
            print(f"  Current results show full-image SAM2 trails U-Net by {gap_full:.4f} Dice "
                  f"({agg['sam2_mean_dice']:.4f} vs {agg['unet_mean_dice']:.4f}).")
        except Exception:
            pass
    else:
        print("T3.2 JSON missing.")

    print()
    print("--- ECE / AUROC availability ---")
    print("T4 table2_draft.csv has NO ECE/AUROC columns (only Dice/IoU/Prec/Rec/HD95/compactness).")
    print("ECE/AUROC for Stage-2 must come from T3.2 diagnostics text (reports/T3.2_baseline_diagnostics.md):")
    print("  v1 head (evidential_stage2/best_head.pt, dice=0.0127@200): hard Dice 0.0000 on all 3 holdout, "
          "ECE 0.163-0.172, NLL ~0.29, AUC_all ~0.51-0.54, AUC_boundary(r1) ~0.502, Umean ~0.46-0.50.")
    print("  v2 head (evidential_stage2_v2/best_head.pt): Dice 0.3789/0.3722/0.2526, ECE 0.0198/0.0143/0.0159, "
          "NLL 0.1801/0.1669/0.1757, AUC_all 0.8298/0.8123/0.8446, AUC_boundary(r1) 0.5116/0.5112/0.5112, "
          "r3~0.544 r5~0.576 r9~0.628.")
    print("  U-Net T2.2: ECE 0.0038 (2ch) / 0.0036 (1ch); T3.2 full-image U-Net branch ECE ~0.06-0.07 in blend context.")
    print("  Implication: v2 U is regionally informative (overall AUC>0.8, r9>0.6) but boundary-1px AUC is chance "
          "(resolution ceiling, not head defect). T4 AUROC/ECE columns (Table 2 skeleton) are UNFILLED upstream.")
    print()
    print("DONE (no files modified).")


if __name__ == "__main__":
    main()
