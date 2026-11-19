"""
analysis/t7_4_failure_gallery.py
================================
T7.4 — Failure gallery composite for the paper (roadmap T7.4: 4-6 failure
cases with discussion; honest selection = worst-Dice tiles, no cherry-picking).

Tile selection (measured, from experiments/baselines/results/unet_per_tile.csv
+ GT stats; NOT hand-picked successes):
  104  small carbide pair (area 67 px, 2 comp)  — dense branches fail (csv)
  95   tiny carbide (11 px)                     — all dense <= 0.241 (csv)
  123  tiny carbide (11 px)                     — partial detection only
  2    small carbide (47 px)                    — architecture-dependent
  182  multi-component (258 px, 4 comp)         — fragmentation vs success
  172  empty-GT false positive                  — hallucinated structure

Panels per tile: SEM+GT | U-Net (seed 42) | DeepLabV3+ (seed 42) | evidential U.
All checkpoints are the versioned seed-42 weights used by Table 2
(unet_seed42 fp 66d8a53d, deeplabv3plus_seed42 fp 5fba7a7b). Attention U-Net
seed-42 weights are lost pre-versioning (documented in T5_1/T5_2), so its
column is omitted; its csv numbers stand in the tables.
Evidential U: frozen SAM2 + evidential_stage2_v2 head, exactly the T5.2
protocol (rgb_mode=minmax, channel 0 = SE2, U = u_composite).

Outputs:
  experiments/figures/failure_gallery.png   (composite, 300 dpi)
  analysis/outputs/t7_4_failure_gallery.json (per-tile dices + U stats)

Run:  .venv311\\Scripts\\python.exe analysis/t7_4_failure_gallery.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import label

TILES = [104, 95, 123, 2, 182, 172]
LABELS = {
    104: "tile 104 - small pair (67 px, 2 carbides)",
    95: "tile 95 - tiny carbide (11 px)",
    123: "tile 123 - tiny carbide (11 px)",
    2: "tile 2 - small carbide (47 px)",
    182: "tile 182 - multi-comp. (258 px, 4 carb.)",
    172: "tile 172 - empty GT (false positive)",
}
CKPTS = {
    "U-Net (seed 42)": "experiments/checkpoints/unet_seed42/best_model.pt",
    "DeepLabV3+ (seed 42)": "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt",
}
OUT_PNG = ROOT / "experiments/figures/failure_gallery.png"
OUT_JSON = ROOT / "analysis/outputs/t7_4_failure_gallery.json"
SAM2_HEAD = "experiments/checkpoints/evidential_stage2_v2/best_head.pt"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    from src.utils.data_loader import get_tile_loaders
    from src.utils.metrics import dice_score
    from scripts.baselines.evaluate_all import _load_unet_predictions
    from torch.utils.data import DataLoader, TensorDataset

    _, _, test_loader = get_tile_loaders(
        "data", batch_size=1, seed=42, in_channels=2, num_workers=0)
    want = set(TILES)
    tiles = {}
    for j, (img, mask, meta) in enumerate(test_loader):
        if j in want:
            tiles[j] = (img[0], mask[0, 0])
        if len(tiles) == len(want) and j >= max(want):
            break
    assert set(tiles) == want, f"missing tiles: {want - set(tiles)}"
    order = list(TILES)

    class _D(TensorDataset):
        def __getitem__(self, i):
            return self.tensors[0][i], self.tensors[1][i], {"idx": i}

    imgs = torch.stack([tiles[j][0] for j in order])
    masks = torch.stack([tiles[j][1] for j in order]).unsqueeze(1)
    loader = DataLoader(_D(imgs, masks), batch_size=32)

    preds = {}
    for name, ckpt in CKPTS.items():
        chunks = _load_unet_predictions(ckpt, loader, device)
        preds[name] = np.concatenate(chunks, axis=0)[:, 0]
        print(f"{name}: ok ({ckpt})")

    # consistency check: seed-42 U-Net dices must reproduce the per-tile csv
    csv_candidates = [
        ROOT / "experiments/baselines/results_seed42/unet_per_tile.csv",
        ROOT / "experiments/baselines/results/unet_per_tile.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    csv_dice = None
    if csv_path is not None:
        csv_dice = [float(r["dice"]) for r in
                    csv.DictReader(open(csv_path, encoding="utf-8"))]
        print(f"  cross-checking against {csv_path.relative_to(ROOT)}")
    else:
        print("  [skip] no unet_per_tile.csv found — provenance assert not applicable")
    for i, j in enumerate(order):
        p = (preds["U-Net (seed 42)"][i] > 0.5).astype(np.float32)
        gt = tiles[j][1].numpy()
        d = dice_score(p, gt, threshold=0.5)
        if csv_dice is None:
            continue
        ok = abs(d - csv_dice[j]) < 1e-6
        print(f"  check tile {j}: figure {d:.4f} vs csv {csv_dice[j]:.4f} "
              f"{'OK' if ok else 'MISMATCH'}")
        assert ok, "seed-42 checkpoint does not reproduce the per-tile csv"

    # Evidential U (T5.2 protocol, verbatim)
    from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
    w = SAM2Wrapper(device=device, mock_mode=False)  # rgb_mode=minmax (P5)
    w.load_head(str(ROOT / SAM2_HEAD))
    w.eval()
    us = []
    for j in order:
        img = tiles[j][0]
        img1 = img[:1]  # ch0 = SE2
        with torch.no_grad():
            r = w.predict(img1.to(device))
        us.append(r.u_composite[0, 0].cpu().numpy())
    us = np.stack(us)
    print("sam2_evidential U: ok (6 tiles)")

    # figure
    n = len(order)
    fig, axes = plt.subplots(
        n, 4, figsize=(11.6, 2.9 * n), layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 1, 1.18]})
    col_titles = ["SEM + GT", "U-Net 23.2M (seed 42)",
                  "DeepLabV3+ 16.6M (seed 42)", "evidential U (SAM2 head v2)"]
    report = {"tiles": [], "protocol": "loader seed 42; versioned seed-42 ckpts "
              "(unet 66d8a53d, deeplabv3plus 5fba7a7b); U: SAM2 evidential v2, "
              "ch0, rgb_mode=minmax"}
    for r, j in enumerate(order):
        img, gt_t = tiles[j]
        sem = img[0].numpy()
        gt = gt_t.numpy()
        gt_bin = (gt > 0.5).astype(np.float32)
        _, ncomp = label(gt_bin > 0.5)
        row = {"tile": j, "gt_area": int(gt_bin.sum()),
               "gt_components": int(ncomp), "dice": {}, "u": {}}
        ax = axes[r, 0]
        ax.imshow(sem, cmap="gray")
        ax.contour(gt_bin, colors="lime", linewidths=0.9)
        if r == 0:
            ax.set_title(f"{col_titles[0]}\n{LABELS[j]}", fontsize=9)
        else:
            ax.set_title(LABELS[j], fontsize=9)
        for c, (mname, arr) in enumerate(preds.items(), start=1):
            p = (arr[r] > 0.5).astype(np.float32)
            d = dice_score(p, gt, threshold=0.5)
            ax = axes[r, c]
            ax.imshow(sem, cmap="gray")
            ax.contour(gt_bin, colors="lime", linewidths=0.7)
            ax.contour(p, colors="red", linewidths=0.9)
            t = f"{col_titles[c]}\nDice {d:.3f}" if r == 0 else f"Dice {d:.3f}"
            ax.set_title(t, fontsize=9)
            row["dice"][mname] = round(float(d), 4)
        u = us[r]
        ax = axes[r, 3]
        im = ax.imshow(u, cmap="inferno", vmin=0.0, vmax=1.0)
        ax.contour(gt_bin, colors="lime", linewidths=0.7)
        t = (f"{col_titles[3]}\nU mean {u.mean():.3f}, max {u.max():.3f}"
             if r == 0 else f"U mean {u.mean():.3f}, max {u.max():.3f}")
        ax.set_title(t, fontsize=9)
        row["u"] = {"mean": round(float(u.mean()), 4), "max": round(float(u.max()), 4),
                    "mean_on_gt": round(float(u[gt_bin > 0.5].mean()), 4) if gt_bin.sum() else None,
                    "mean_off_gt": round(float(u[gt_bin == 0].mean()), 4)}
        report["tiles"].append(row)
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    cb = fig.colorbar(im, ax=axes[:, 3].tolist(), shrink=0.75, pad=0.015)
    cb.set_label("u_composite", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(
        "Measured failure cases: worst-Dice test tiles of the deployed branch "
        "(seed-42 checkpoints; GT green, prediction red)", fontsize=11)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {OUT_PNG}")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
