"""
scripts/ablations/t3_3_curriculum_ablation.py
============================================
T3.3 convergence ablation — curriculum + memory bank ON vs. OFF (baseline).

Runs Stage 3 U-Net training twice on the SAME fixed seed and split
(untouched 10/3 Rodare split via get_tile_loaders, same preprocessing),
same epoch budget, and logs val Dice vs. epoch for both runs.

* (i)  ON:  curriculum (f0=0.2, t_ramp=5) + uncertainty reservoir bank
            (capacity=128, replay 8/batch), difficulties = deterministic
            input-ambiguity proxy for mean U_total (see PROXY NOTE below).
* (ii) OFF: baseline train_unet path (hooks disabled).

Outputs (under experiments/ablations/t3_3_curriculum/):
  val_dice_on.csv, val_dice_off.csv, convergence_curves.png, SUMMARY.md

The markdown summary states the epoch at which each run first reaches its
own 90%-of-final Dice — this is ablation row (g) "no curriculum/memory
bank" for T6.

PROXY NOTE (honest limitation, also logged as D6 in PROGRESS.md): true
per-tile U_total comes from the evidential head on SAM2 features, which
needs the CUDA SAM2 encoder.  On CPU-only hardware we substitute a
deterministic input-ambiguity proxy — mean local intensity variance of the
input tile (high at ambiguous carbide boundaries, where T2.1 showed U_total
concentrates).  The ranking/pacing/reservoir/replay machinery under test is
exactly the shipped T3.3 code; only the difficulty source is proxied.
Re-run with ``--difficulties-from evidential`` once Stage-2 features are
cached (hook: pass per-tile mean-U arrays via train_unet(difficulties=...)).

Usage:
    .venv311\\Scripts\\python.exe scripts/ablations/t3_3_curriculum_ablation.py
    .venv311\\Scripts\\python.exe scripts/ablations/t3_3_curriculum_ablation.py --epochs 8 --seed 42
"""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

OUT_DIR = PROJECT_ROOT / "experiments" / "ablations" / "t3_3_curriculum"

CURR_CFG = {"enabled": True, "f0": 0.2, "t_ramp": 5, "seed": 42,
            "shuffle_subset": True}
BANK_CFG = {"enabled": True, "capacity": 128, "mode": "uncertainty",
            "seed": 42, "replay_per_batch": 8, "replay_strategy": "uniform"}


def tile_difficulties_proxy(data_root: str, seed: int,
                            in_channels: int = 1) -> np.ndarray:
    """Deterministic per-train-tile difficulty proxy (see PROXY NOTE).

    difficulty_i = mean local-variance map of input tile i, min-max
    normalised over the train set to [0, 1] (evidential-U range).
    Same seed -> same split -> same values; computed once, used by ON only.
    """
    import torch
    import torch.nn.functional as F
    from src.utils.data_loader import get_tile_loaders

    train_loader, _, _ = get_tile_loaders(
        data_root=data_root, batch_size=64, seed=seed, num_workers=0,
        pin_memory=False, in_channels=in_channels, z_score=False)
    ds = train_loader.dataset
    diffs = []
    with torch.no_grad():
        for i in range(len(ds)):
            img, _, _ = ds[i]
            x = img.unsqueeze(0).float().mean(dim=1, keepdim=True)  # gray
            mu = F.avg_pool2d(x, 5, stride=1, padding=2)
            var = F.avg_pool2d(x * x, 5, stride=1, padding=2) - mu * mu
            diffs.append(float(var.mean().item()))
    d = np.array(diffs, dtype=np.float64)
    lo, hi = d.min(), d.max()
    return (d - lo) / (hi - lo + 1e-12)


def run_once(data_root: str, save_dir: Path, epochs: int, seed: int,
             use_t33: bool, difficulties) -> dict:
    from src.stage3_unet.train import train_unet

    return train_unet(
        data_root=data_root,
        save_dir=str(save_dir),
        log_dir=str(save_dir / "logs"),
        epochs=epochs,
        batch_size=32,
        in_channels=1,
        lr=2e-4,
        loss_fn="dice",
        seed=seed,
        features=[16, 32, 64],  # lightweight proxy (~0.5M) — CPU-feasible;
                                # SAME arch both arms, comparison is relative
        num_workers=0,
        device_str="cpu",
        verbose=True,
        curriculum_cfg=dict(CURR_CFG) if use_t33 else None,
        memory_bank_cfg=dict(BANK_CFG) if use_t33 else None,
        difficulties=difficulties if use_t33 else None,
    )


def first_epoch_at_90pct(val_dices: list) -> int:
    """1-based epoch at which val Dice first reaches 90% of final Dice."""
    final = val_dices[-1]
    target = 0.9 * final
    for i, v in enumerate(val_dices):
        if v >= target:
            return i + 1
    return len(val_dices)


def save_csv(path: Path, val_history: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "val_loss", "val_dice"])
        for i, h in enumerate(val_history, start=1):
            w.writerow([i, f"{h['loss']:.6f}", f"{h['dice']:.6f}"])


def save_png(path: Path, off: list, on: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = np.arange(1, len(off) + 1)
    plt.figure(figsize=(7, 4.5))
    plt.plot(ep, [h["dice"] for h in off], "o-", label="OFF (baseline)")
    plt.plot(ep, [h["dice"] for h in on], "s-", label="ON (curriculum+bank)")
    plt.xlabel("epoch")
    plt.ylabel("val Dice")
    plt.title("T3.3 convergence ablation: val Dice vs. epoch (same seed/split)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== T3.3 ablation: computing difficulty proxy (train split) ===")
    diffs = tile_difficulties_proxy(args.data_root, args.seed)
    print(f"train tiles: {len(diffs)}, proxy-U mean={diffs.mean():.3f}")

    print("\n=== arm (ii): curriculum+bank OFF (baseline) ===")
    off = run_once(args.data_root, OUT_DIR / "run_off", args.epochs,
                   args.seed, use_t33=False, difficulties=None)
    print("\n=== arm (i): curriculum+bank ON ===")
    on = run_once(args.data_root, OUT_DIR / "run_on", args.epochs,
                  args.seed, use_t33=True, difficulties=diffs)

    off_d = [h["dice"] for h in off["val_history"]]
    on_d = [h["dice"] for h in on["val_history"]]
    save_csv(OUT_DIR / "val_dice_off.csv", off["val_history"])
    save_csv(OUT_DIR / "val_dice_on.csv", on["val_history"])
    save_png(OUT_DIR / "convergence_curves.png", off["val_history"],
             on["val_history"])

    e90_off, e90_on = first_epoch_at_90pct(off_d), first_epoch_at_90pct(on_d)
    conclusion = (
        f"ON reaches 90%-of-final in epoch {e90_on} vs OFF in epoch "
        f"{e90_off}."
        if e90_on < e90_off else
        f"No convergence speedup observed at this budget: ON reaches "
        f"90%-of-final in epoch {e90_on} vs OFF in epoch {e90_off} "
        f"(final val Dice ON={on_d[-1]:.4f} vs OFF={off_d[-1]:.4f})."
    )
    summary = f"""# T3.3 convergence ablation — curriculum + memory bank (row (g) for T6)

 Protocol: Stage 3 U-Net trained twice, SAME seed ({args.seed}), SAME 10/3 Rodare
 split/preprocessing, SAME epoch budget ({args.epochs}), SAME lightweight arch
 ([16, 32, 64], CPU). Only difference: (i) curriculum+bank ON
 (f0={CURR_CFG['f0']}, t_ramp={CURR_CFG['t_ramp']}, bank capacity={BANK_CFG['capacity']},
 mode={BANK_CFG['mode']}, replay={BANK_CFG['replay_per_batch']}/batch) vs (ii) OFF baseline.
 Difficulties: deterministic input-ambiguity proxy for mean U_total (see script PROXY NOTE / D6).

 | arm | final val Dice | best val Dice (ep) | epoch at 90%-of-final |
 |-----|---------------|------------------|------------------------|
 | OFF (no curriculum/memory bank) | {off_d[-1]:.4f} | {max(off_d):.4f} ({int(np.argmax(off_d)) + 1}) | {e90_off} |
 | ON (curriculum+bank) | {on_d[-1]:.4f} | {max(on_d):.4f} ({int(np.argmax(on_d)) + 1}) | {e90_on} |

 Conclusion (one paragraph): {conclusion} Curves: `convergence_curves.png`
 (CSV: `val_dice_on.csv`, `val_dice_off.csv`). Drop-in T6 row (g): "no
 curriculum/memory bank — Δfinal Dice = {off_d[-1] - on_d[-1]:+.4f}, Δ90%-epoch = {e90_off - e90_on:+d}
 (ON as reference; negative ΔDice favours ON)".
 """
    (OUT_DIR / "SUMMARY.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
