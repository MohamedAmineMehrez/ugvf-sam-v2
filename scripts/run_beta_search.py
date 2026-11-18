"""scripts/run_beta_search.py (TEMP R3-reduced search driver)
Outer search reduced to beta (lambda pre-check failed: spread 0.014 <<
seed-noise floor 0.068). Grid: beta x {0.25..16}, lambdas at spec defaults.
Seeds: 0,1,2. Tie-break (pre-stated): among candidates within one seed-noise
std of the max, pick smallest beta (least sharpening = conservative).
Writes experiments/results/beta_search_summary.json. Inference + search
orchestration only (inner SGD runs on throwaway module copies).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.bilevel import (BilevelOptimizer, InnerLoopTrainer,
                                  OuterLoopSearch)

BETAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
LAM = (0.01, 0.001, 0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--inner-steps", type=int, default=30)
    ap.add_argument("--out", default="experiments/results/beta_search_summary.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    per_seed = {}
    for seed in seeds:
        grid = {"beta": list(BETAS), "lambda1": [LAM[0]],
                "lambda2": [LAM[1]], "lambda3": [LAM[2]]}
        outer = OuterLoopSearch(
            param_grid=grid, tile_cache_dir="experiments/cache/stage2_outputs",
            device="cuda", seed=seed, u_temperature=0.5)
        opt = BilevelOptimizer(inner=InnerLoopTrainer(None, None, None, {}),
                               outer=outer)
        summary = opt.run(dry_run=False, seed=seed,
                          inner_steps=args.inner_steps)
        per_seed[seed] = {"summary": summary, "results": outer.results}
        print(f"[BSEARCH] seed={seed} best_beta={summary['best_candidate']['beta']} "
              f"val={summary['best_val_dice']:.4f} n={summary['n_evaluated']}",
              flush=True)

    # seed-noise floor per beta + tie-break (pre-stated rule)
    by_beta = {b: [] for b in BETAS}
    for seed in seeds:
        for r in per_seed[seed]["results"]:
            by_beta[r["candidate"]["beta"]].append(r["val_dice"])
    means = {b: float(np.mean(v)) for b, v in by_beta.items()}
    stds = {b: float(np.std(v)) for b, v in by_beta.items()}
    noise = float(np.mean(list(stds.values())))
    best_mean = max(means.values())
    band = [b for b in BETAS if best_mean - means[b] <= noise]
    pick = min(band)
    print(f"[BSEARCH] per-beta mean val: "
          + " ".join(f"{b}={means[b]:.4f}(sd={stds[b]:.4f})" for b in BETAS),
          flush=True)
    print(f"[BSEARCH] noise floor={noise:.4f} band={band} TIE-BREAK pick={pick}",
          flush=True)
    out = {"seeds": seeds, "per_seed": per_seed,
           "grid_beta": BETAS, "lambdas": LAM,
           "inner_steps": args.inner_steps,
           "per_beta_mean": means, "per_beta_std": stds,
           "noise_floor": noise, "tie_break_band": band, "selected_beta": pick}
    p = PROJECT_ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[BSEARCH] saved {p}", flush=True)


if __name__ == "__main__":
    main()
