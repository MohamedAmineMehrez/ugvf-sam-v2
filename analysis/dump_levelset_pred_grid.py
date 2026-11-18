"""
analysis/dump_levelset_pred_grid.py
====================================
CPU prediction grids for Part B of reports/UGVF_SEM_task_report.md.
Mirrors scripts/ablations/t3_4_physics_aug.py::levelset_eval exactly
(same loader/seed/UNet architecture/EvolverConfig), executed on CPU for a
small tile subset only. Uses ONLY existing checkpoints (run_<arm>/
best_model.pt). No new training, no invented data.

Per T3.4 arm, one grid over the selected test tiles, one row per tile:
  [SEM+GT | Stage-3 raw | LS @ l=0 | LS @ 1e-4 | LS @ 1e-2 | error map @ l=0]
plus a featured cross-arm grid: Level-Set arm (b3_off) vs PINN-style arm
(b3_augpde) side by side on the same tiles.

Note the smoothed-dice convention of src.utils.metrics.dice_score
(smooth=1e-6): empty-vs-empty masks return Dice 1.0 (carbide-free tiles);
the JSON output also stores raw mask areas so the report can be explicit.

Outputs:
  analysis/outputs/figures_eval_report/pgrid_<arm>.png            (7 grids)
  analysis/outputs/figures_eval_report/pgrid_featured_ls_vs_pde.png
  analysis/outputs/ls_pred_grid_eval.json   (per-tile Dice + XOR + areas)

Run:
    .venv311\\Scripts\\python.exe analysis/dump_levelset_pred_grid.py
"""

import argparse
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T34 = ROOT / "experiments" / "ablations" / "t3_4_physics_aug"
FIG_DIR = ROOT / "analysis" / "outputs" / "figures_eval_report"
OUT_JSON = ROOT / "analysis" / "outputs" / "ls_pred_grid_eval.json"

SEED = 42
ARMS = ["b3_off", "b3_aug", "b3_augpde", "b5_off", "b5_aug", "b10_off", "b10_aug"]
LAMS = (("l0", 0.0), ("l1e4", 1e-4), ("l1e2", 1e-2))  # = levelset_eval.json levels
LS_C0, LS_DT, LS_TMAX = 1.5454, 0.05, 30  # identical to t3_4_physics_aug.py
FEATURED_TILES = [0, 50, 104]

# fixed display style (consistent across every grid)
GT_COLOR, PRED_COLOR = "lime", "red"
FN_COLOR, FP_COLOR = (0.16, 0.35, 0.86), (0.86, 0.15, 0.15)
TP_G = 0.82


def seed_everything(seed):
    import os
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))


def load_tiles(tile_ids):
    from src.utils.data_loader import get_tile_loaders
    _, _, test_loader = get_tile_loaders(
        data_root="data", batch_size=1, seed=SEED, num_workers=0,
        pin_memory=False, in_channels=2, z_score=True)
    tiles = {}
    for j, (img, mask, _meta) in enumerate(test_loader):
        if j in tile_ids:
            tiles[j] = (img, mask)
        if len(tiles) >= len(tile_ids):
            break
    if set(tiles) != tile_ids:
        raise RuntimeError(f"requested tiles missing in test set: "
                           f"{sorted(tile_ids - set(tiles))}")
    return tiles


def predict_images(arm, tiles):
    """sigmoid probabilities for the selected tiles (Stage-3 raw output)."""
    import torch
    from src.stage3_unet.model import UNet
    ckpt = T34 / f"run_{arm}" / "best_model.pt"
    if not ckpt.exists():
        raise RuntimeError(f"missing checkpoint {ckpt}")
    model = UNet(in_channels=2, out_channels=1, features=[64, 128, 256, 512])
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    out = {}
    with torch.no_grad():
        for tid, (img, _mask) in tiles.items():
            out[tid] = torch.sigmoid(model(img))[0, 0].numpy()   # [H,W]
    return out


def evolve_masks(prob_batch, image_batch):
    """Level-set refine at the three recorded lambda levels (D15 protocol)."""
    import torch
    from src.stage4_levelset.evolution import EvolverConfig, LevelSetEvolver
    device = torch.device("cpu")
    img1 = image_batch.mean(dim=1, keepdim=True)      # single-channel input
    out = {}
    for tag, lam in LAMS:
        cfg = EvolverConfig(C0=LS_C0, dt=LS_DT, T_max=LS_TMAX,
                            conv_tol=1e-7, pde_lambda=lam)
        cfg.validate()
        evo = LevelSetEvolver(config=cfg, device=device)
        with torch.no_grad():
            r = evo.evolve(prob_map=prob_batch, image=img1)
        out[tag] = r.mask[:, 0].numpy()               # [B,H,W]
        del evo
    return out


def dice_np(pred, gt):
    from src.utils.metrics import dice_score
    return float(dice_score((pred > 0.5).astype(np.float32),
                            (gt > 0.5).astype(np.float32), threshold=0.5))


def xor_np(a, b):
    return int(((a > 0.5) ^ (b > 0.5)).sum())


def render_sem(ax, sem):
    p1, p99 = np.percentile(sem, (1, 99))
    span = max(p99 - p1, 1e-6)
    ax.imshow(np.clip((sem - p1) / span, 0, 1), cmap="gray")


def error_map(gt, pred):
    gt = gt > 0.5
    pred = pred > 0.5
    h, w = gt.shape
    rgb = np.ones((h, w, 3))
    rgb[gt & pred] = TP_G          # true positives: light gray
    rgb[gt & ~pred] = FN_COLOR     # missed GT: blue
    rgb[~gt & pred] = FP_COLOR     # false positives: red
    return rgb


def row_sem_gt(title, sem, gt):
    def draw(ax):
        render_sem(ax, sem)
        ax.contour(gt, colors=GT_COLOR, linewidths=0.7)
        ax.set_title(title, fontsize=7.5)
        ax.axis("off")
    return draw


def row_pred(title, sem, mm):
    def draw(ax):
        render_sem(ax, sem)
        ax.contour(mm, colors=PRED_COLOR, linewidths=0.7)
        ax.set_title(title, fontsize=7.5)
        ax.axis("off")
    return draw


def row_err(title, gt, mm):
    def draw(ax):
        ax.imshow(error_map(gt, mm))
        ax.set_title(title, fontsize=7.5)
        ax.axis("off")
    return draw


def fp_fn(gt, mm):
    gt = gt > 0.5
    mm = mm > 0.5
    return int((~gt & mm).sum()), int((gt & ~mm).sum())


def run_arm(arm, tiles_all, tile_ids_sort, imgs, gt_arr):
    import torch
    print(f"[{arm}] forward + evolve ...", flush=True)
    sem_arr = {t: tiles_all[t][0][0, 0].numpy() for t in tile_ids_sort}
    s3 = predict_images(arm, tiles_all)                       # [H,W] fields
    d3 = {t: round(dice_np(s3[t], gt_arr[t]), 4) for t in tile_ids_sort}
    a3 = {t: int((s3[t] > 0.5).sum()) for t in tile_ids_sort}
    prob_batch = torch.stack([torch.from_numpy(s3[t]) for t in tile_ids_sort]
                             ).unsqueeze(1)
    evo = evolve_masks(prob_batch, imgs)
    evo_per_tile = {tid: {tag: evo[tag][i] for tag, _ in LAMS}
                    for i, tid in enumerate(tile_ids_sort)}
    dice_l = {t: {tag: round(dice_np(evo_per_tile[t][tag], gt_arr[t]), 4)
                  for tag, _ in LAMS} for t in tile_ids_sort}
    area_l = {t: {tag: int((evo_per_tile[t][tag] > 0.5).sum())
                  for tag, _ in LAMS} for t in tile_ids_sort}
    xors = {t: {f"xor_{tag}_vs_l0": xor_np(evo_per_tile[t][tag],
                                           evo_per_tile[t]["l0"])
                for tag, _ in LAMS[1:]} for t in tile_ids_sort}

    fig, axes = plt.subplots(len(tile_ids_sort), 6, figsize=(8.2, 1.78 * len(tile_ids_sort) + 0.85))
    axes = np.atleast_2d(axes)
    for i, tid in enumerate(tile_ids_sort):
        gt = gt_arr[tid]
        sem = sem_arr[tid]
        tag_gt = "carbide-free" if (gt > 0.5).sum() == 0 else f"|GT| {int((gt > 0.5).sum())} px"
        mm0 = evo_per_tile[tid]["l0"]
        fp, fn = fp_fn(gt, mm0)
        cells = [
            row_sem_gt(f"tile {tid}\nSEM + GT ({tag_gt})", sem, gt),
            row_pred(f"Stage-3 raw\nDice={d3[tid]:.4f} ({a3[tid]} px)",
                     sem, s3[tid] > 0.5),
        ]
        for tag, lam in LAMS:
            mm = evo_per_tile[tid][tag]
            cells.append(row_pred(
                f"LS @ {tag}\nDice={dice_l[tid][tag]:.4f}"
                f" ({area_l[tid][tag]} px)", sem, mm))
        cells.append(row_err(f"err map @ l0\nFP {fp} / FN {fn}", gt, mm0))
        for c, draw in enumerate(cells):
            draw(axes[i, c])
    fields = ", ".join(f"{k}={v}" for k, v in
                       (("C0", LS_C0), ("dt", LS_DT), ("T_max", LS_TMAX)))
    all_zero = all(x[k] == 0 for x in xors.values()
                   for k in ("xor_l1e4_vs_l0", "xor_l1e2_vs_l0"))
    xor_note = ("" if not all_zero else
                "refined masks XOR-identical (0 px) vs l0, "
                "all levels and tiles")
    fig.text(0.5, 0.978,
             f"arm {arm} - Stage-3 raw vs level-set-refined predictions at "
             "the three recorded pde_lambda levels", ha="center", fontsize=10)
    fig.text(0.5, 0.947, f"{fields}" + (f" | {xor_note}" if xor_note else ""),
             ha="center", fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / f"pgrid_{arm}.png", dpi=140)
    plt.close(fig)

    res = {"stage3_dice_per_tile": d3, "stage3_area_per_tile": a3,
           "ls_dice_per_tile": dice_l, "ls_area_per_tile": area_l,
           "gt_area_per_tile": {t: int((gt_arr[t] > 0.5).sum())
                                for t in tile_ids_sort},
           **{f"tile_{t}": xors[t] for t in tile_ids_sort}}
    print(f"[{arm}] stage3 {d3}")
    print(f"[{arm}] ls {dice_l}")
    del s3, prob_batch
    gc.collect()
    return res, evo_per_tile, dice_l


def featured(sel_tiles, sem_arr, evo_off, evo_aug, gt_arr, d_off, d_aug):
    fig, axes = plt.subplots(len(sel_tiles), 5, figsize=(8.2, 1.95 * len(sel_tiles) + 0.6))
    axes = np.atleast_2d(axes)
    for i, tid in enumerate(sel_tiles):
        gt = gt_arr[tid]
        sem = sem_arr[tid]
        dim = ("carbide-free" if (gt > 0.5).sum() == 0
               else f"|GT| {int((gt > 0.5).sum())} px")
        m_ls = evo_off[tid]["l0"]
        m_pde = evo_aug[tid]["l1e4"]
        fp1, fn1 = fp_fn(gt, m_ls)
        fp2, fn2 = fp_fn(gt, m_pde)
        cells = [
            row_sem_gt(f"tile {tid}\nSEM + GT ({dim})", sem, gt),
            row_pred(f"LS arm (b3_off)\nDice={d_off[tid]['l0']:.4f}", sem, m_ls),
            row_pred(f"PDE arm (b3_augpde)\nDice={d_aug[tid]['l1e4']:.4f}",
                     sem, m_pde),
            row_err(f"err map: LS arm\nFP {fp1} / FN {fn1}", gt, m_ls),
            row_err(f"err map: PDE arm\nFP {fp2} / FN {fn2}", gt, m_pde),
        ]
        for c, draw in enumerate(cells):
            draw(axes[i, c])
    fig.suptitle("Featured comparison - Level-Set training arm (b3_off) vs "
                 "PINN-style training arm (b3_augpde), same test tiles",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "pgrid_featured_ls_vs_pde.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="CPU level-set prediction grids")
    ap.add_argument("--tile-ids", type=str, default="0,3,50,77,104")
    ap.add_argument("--skip-featured", action="store_true")
    args = ap.parse_args()
    tile_ids = {int(x) for x in args.tile_ids.split(",") if x.strip() != ""}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)

    import torch
    print(f"device=cpu torch={torch.__version__}", flush=True)

    tiles_all = load_tiles(tile_ids)
    tile_ids_sort = sorted(tile_ids)
    imgs = torch.cat([tiles_all[t][0] for t in tile_ids_sort], dim=0)
    gt_arr = {t: tiles_all[t][1][0, 0].numpy() for t in tile_ids_sort}
    sem_arr = {t: tiles_all[t][0][0, 0].numpy() for t in tile_ids_sort}
    print(f"tiles={tile_ids_sort} shape={imgs.shape}", flush=True)

    results = {"protocol": {
        "mirrors": "scripts/ablations/t3_4_physics_aug.py::levelset_eval (D15)",
        "device": "cpu", "seed": SEED, "tile_ids": tile_ids_sort,
        "evolver": {"C0": LS_C0, "dt": LS_DT, "T_max": LS_TMAX, "conv_tol": 1e-7},
        "pde_lambda_levels": {t: v for t, v in LAMS},
        "checkpoints": [f"experiments/ablations/t3_4_physics_aug/run_{a}/best_model.pt"
                        for a in ARMS],
        "dice_convention": ("src.utils.metrics.dice_score, smooth=1e-6: "
                            "empty-vs-empty = 1.0 (carbide-free tiles)"),
        "note": ("per-tile CPU values on the selected tiles only; NOT "
                 "comparable to the aggregate Dice in Table B2")}}

    evo_cache, dice_cache = {}, {}
    for arm in ARMS:
        res, evo_per_tile, dice_l = run_arm(arm, tiles_all, tile_ids_sort,
                                            imgs, gt_arr)
        results[arm] = res
        evo_cache[arm] = evo_per_tile
        dice_cache[arm] = dice_l

    if not args.skip_featured:
        featured(FEATURED_TILES, sem_arr, evo_cache["b3_off"],
                 evo_cache["b3_augpde"], gt_arr, dice_cache["b3_off"],
                 dice_cache["b3_augpde"])
        print("featured grid saved", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print("json ->", OUT_JSON)


if __name__ == "__main__":
    main()
