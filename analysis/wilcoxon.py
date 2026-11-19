"""T5.3 Wilcoxon signed-rank on paired per-tile Dice — full pairwise matrix (CPU <1 min).

All C(8,2)=28 baseline pairs from the T4 sweep (seed-42 evals, n=192 tiles),
+ Holm-Bonferroni correction across the 28 families. Dice is the primary
metric (roadmap T5.3); report median delta, win rate, raw p, Holm-adjusted p.
Saves analysis/outputs/t5_3_wilcoxon.json (no GPU, no retraining).

Usage:
  .venv311\\Scripts\\python.exe analysis\\wilcoxon.py
"""
import csv
import json
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "outputs" / "t5_3_wilcoxon.json"

BASES = ["unet", "attention_unet", "deeplabv3plus", "sam2_zero_shot",
         "sam2_finetuned", "yolo_seg", "segsem_repro", "sauvola"]


def load(b, dirs):
    for d in dirs:
        p = d / f"{b}_per_tile.csv"
        if p.exists():
            with open(p) as f:
                return [float(r["dice"]) for r in csv.DictReader(f)]
    raise FileNotFoundError(f"{b}_per_tile.csv not found in {dirs}")


def holm(pvals):
    """Holm-Bonferroni step-down: returns adjusted p-values (input order)."""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    return adj


def wilcoxon_pair(x, y):
    from scipy.stats import wilcoxon
    diff = [a - b for a, b in zip(x, y)]
    nz = [d for d in diff if d != 0]
    if len(nz) == 0:
        return 1.0, len(nz)
    try:
        _, p = wilcoxon(nz, alternative="two-sided")
        return float(p), len(nz)
    except Exception:
        return float("nan"), f"err"


def main():
    ap = argparse.ArgumentParser(description="T5.3 Wilcoxon signed-rank matrix")
    ap.add_argument("--results-dir", default="experiments/baselines/results",
                    help="Comma-separated search path; first hit per baseline wins.")
    args = ap.parse_args()
    dirs = [Path(p) if Path(p).is_absolute() else ROOT / p
            for p in args.results_dir.split(",") if p.strip()]

    try:
        import scipy.stats  # noqa: F401
        have = True
    except ImportError:
        have = False

    d = {}
    skipped = []
    for b in BASES:
        path = next((x for x in (dd / f"{b}_per_tile.csv" for dd in dirs) if x.exists()), None)
        if path is None:
            print(f"WARNING: missing {b}_per_tile.csv — excluded from the pair matrix")
            skipped.append(b)
            continue
        d[b] = load(b, dirs)
    bases = [b for b in BASES if b in d]
    if len(bases) < 2:
        raise SystemExit("Need at least 2 baselines with per-tile CSVs")
    ns = {b: len(v) for b, v in d.items()}
    print(f"n tiles per baseline: {ns}")
    assert len(set(ns.values())) == 1, "mismatched per-tile CSVs"

    rows = []
    for i in range(len(bases)):
        for j in range(i + 1, len(bases)):
            a, b = bases[i], bases[j]
            xa, xb = d[a], d[b]
            delta = [u - v for u, v in zip(xa, xb)]
            wins = sum(1 for u in delta if u > 0)
            if have:
                p, nz = wilcoxon_pair(xa, xb)
            else:
                p, nz = None, None
            rows.append({
                "a": a, "b": b,
                "dice_a_mean": round(sum(xa) / len(xa), 4),
                "dice_b_mean": round(sum(xb) / len(xb), 4),
                "mean_delta": round(sum(delta) / len(delta), 4),
                "median_delta": round(sorted(delta)[len(delta) // 2], 4),
                "wins_a": wins, "n": len(delta),
                "nonzero_diffs": nz,
                "p_raw": None if p is None else (round(p, 10) if p == p else p),
                "sig": "" if p is None else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"),
            })

    if have:
        adj = holm([r["p_raw"] for r in rows])
        for r, ad in zip(rows, adj):
            r["p_holm"] = round(ad, 10)
            r["sig_holm"] = ("***" if ad < 0.001 else "**" if ad < 0.01
                             else "*" if ad < 0.05 else "ns")
    else:
        for r in rows:
            r["p_holm"] = None
            r["sig_holm"] = "ns (scipy missing)"

    rows_sorted = sorted(rows, key=lambda r: (r["p_holm"] if r["p_holm"] is not None else 1))
    print("| a | b | mean_a | mean_b | delta_a-b | wins_a | p_raw | p_holm | holm_sig |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows_sorted:
        pa = f"{r['p_raw']:.2e}" if r["p_raw"] is not None else "-"
        ph = f"{r['p_holm']:.2e}" if r["p_holm"] is not None else "-"
        print(f"| {r['a']} | {r['b']} | {r['dice_a_mean']} | {r['dice_b_mean']} | "
              f"{r['mean_delta']} | {r['wins_a']}/{r['n']} | {pa} | {ph} | {r['sig_holm']} |")

    nsig = sum(1 for r in rows if r["sig_holm"] == "***")
    print(f"\n{nsig}/{len(rows)} pairs *** at Holm-corrected p<0.001.")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "method": "Wilcoxon signed-rank (two-sided, scipy); zero-differences dropped; "
                  f"Holm-Bonferroni across {len(rows)} pairs",
        "source": "experiments/baselines/results/*_per_tile.csv (T4 sweep, seed 42, n=192)",
        "metric": "dice (primary)",
        "baselines": bases,
        "skipped_missing_csv": skipped,
        "n_tiles": ns[bases[0]],
        "pairs": rows,
    }, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
