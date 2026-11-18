"""T5.2 harness (USER-RUN GPU, ~10-20 min): full-test ECE / AUROC calibration.

192 test tiles, fixed split (loader seed 42 for EVERYONE — the model seed
varies, the split does NOT; this replicates how the T5.1 seed evals were run,
where evaluate_all.py hardcodes seed=42). Versioned checkpoints only.

Rows
----
  dense (unet / attention_unet / deeplabv3plus):
      sigmoid probs. Temperature T fitted on the val split (Guo et al. 2017,
      NLL). ECE reported raw and after T. AUROC with U = min(p, 1-p) vs
      per-pixel errors (pred>=0.5 != gt). AUROC is invariant under the
      monotone T rescale, so only one AUROC per model.
  sam2_evidential:
      frozen SAM2 + evidential_stage2_v2/best_head.pt, rgb_mode=minmax (P5
      adopted), channel 0 (same as eval_fpn.py tiles() / T5.1 SAM2 evals).
      p = alpha1 / S, U = r.u_composite (deployed routing signal).
  N/A by construction (binary-mask-only outputs — reportable Table 2 fact):
      yolo_seg, sauvola, segsem_repro, sam2 mask branch (zero-shot / GT-box FT).

Known gap: attention_unet seed 42 weights were lost pre-versioning
(see analysis/T5_1_core_metrics.md) — attention runs seeds 0,1 only.

Usage
-----
  .venv311\\Scripts\\python.exe analysis\\eval_calibration_full.py --device cuda
  smoke:  ... --limit 4 --skip-sam2 --methods unet

Outputs analysis/outputs/t5_2_calibration.json; paste the printed table back.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))

import numpy as np
import torch

CKPTS = {
    "unet": {
        42: "experiments/checkpoints/unet_seed42/best_model.pt",
        0: "experiments/checkpoints/unet_seed0/best_model.pt",
        1: "experiments/checkpoints/unet_seed1/best_model.pt",
    },
    "attention_unet": {
        0: "experiments/baselines/checkpoints/attention_unet_seed0/best_model.pt",
        1: "experiments/baselines/checkpoints/attention_unet_seed1/best_model.pt",
        # 42: weights superseded before versioning began — SKIP by design
    },
    "deeplabv3plus": {
        42: "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt",
        0: "experiments/baselines/checkpoints/deeplabv3plus_seed0/best_model.pt",
        1: "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt",
    },
}
LOST = {"attention_unet": [42]}
SAM2_HEAD = "experiments/checkpoints/evidential_stage2_v2/best_head.pt"


def fingerprint(model) -> str:
    import hashlib
    flat = torch.cat([p.detach().flatten()[:20000].cpu() for p in model.parameters()]).numpy().tobytes()
    return hashlib.sha1(flat).hexdigest()[:8]


def load_dense(ckpt_path: str, device):
    from evaluate_all import _detect_unet_arch
    from src.stage3_unet.model import UNet
    sd = torch.load(str(ROOT / ckpt_path), map_location=device, weights_only=False)
    state = sd.get("model_state_dict", sd)
    arch = _detect_unet_arch(state)
    if arch == "attention_unet":
        from src.baselines.attention_unet import AttentionUNet
        m = AttentionUNet(in_channels=2, out_channels=1).to(device)
    elif arch == "deeplabv3plus":
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False).to(device)
    else:
        m = UNet(in_channels=2, out_channels=1).to(device)
    m.load_state_dict(state, strict=True)
    m.eval()
    return m, arch


@torch.no_grad()
def dense_pass(model, loader, device, limit: int = 0):
    logits, gts, n = [], [], 0
    for images, masks, _ in loader:
        out = model(images.to(device)).float().cpu()
        for i in range(out.shape[0]):
            if limit and n >= limit:
                return logits, gts
            logits.append(out[i, 0].numpy())
            g = masks[i]
            g = g[0] if g.ndim == 3 else g
            gts.append((g.numpy() > 0.5).astype(np.float32))
            n += 1
    return logits, gts


def _nll(logits: np.ndarray, gt: np.ndarray, T: float) -> float:
    x = logits / T
    return float(np.mean(np.maximum(x, 0) - x * gt + np.log1p(np.exp(-np.abs(x)))))


def fit_temperature(logits, gts) -> float:
    from scipy.optimize import minimize_scalar
    x = np.concatenate([l.ravel() for l in logits])
    g = np.concatenate([t.ravel() for t in gts])
    res = minimize_scalar(lambda t: _nll(x, g, t), bounds=(0.05, 50.0), method="bounded")
    return float(res.x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def ece_scores(probs, gts):
    from src.utils.metrics import expected_calibration_error
    per_tile = [expected_calibration_error(p, g) for p, g in zip(probs, gts)]
    pooled = expected_calibration_error(
        np.concatenate([p.ravel() for p in probs]),
        np.concatenate([g.ravel() for g in gts]),
    )
    return float(pooled), float(np.mean(per_tile)), float(np.std(per_tile))


def auroc_scores(probs, gts, us):
    from src.utils.metrics import auroc_uncertainty
    errs_pool, u_pool, per_tile, skipped = [], [], [], 0
    for p, g, u in zip(probs, gts, us):
        err = ((p >= 0.5).astype(np.float32) != g).astype(np.float32)
        e, uu = err.ravel(), u.ravel()
        errs_pool.append(e)
        u_pool.append(uu)
        n_pos = float(e.sum())
        if n_pos == 0 or n_pos == len(e):
            skipped += 1
            continue
        per_tile.append(auroc_uncertainty(uu, e))
    pooled = auroc_uncertainty(np.concatenate(u_pool), np.concatenate(errs_pool))
    return float(pooled), float(np.mean(per_tile)), float(np.std(per_tile)), skipped


def dice_list(probs, gts):
    from src.utils.metrics import dice_score
    return [dice_score(p, g) for p, g in zip(probs, gts)]


def run_dense(method: str, seed: int, device, test_loader, val_loader, limit: int) -> dict:
    ckpt = CKPTS[method][seed]
    model, arch = load_dense(ckpt, device)
    fp = fingerprint(model)
    print(f"  [{method} seed {seed}] arch={arch} fp={fp} ckpt={ckpt}")

    logits_t, gts_t = dense_pass(model, test_loader, device, limit)
    logits_v, gts_v = dense_pass(model, val_loader, device, limit)
    T = fit_temperature(logits_v, gts_v)

    probs_t = [sigmoid(l) for l in logits_t]
    probs_T = [sigmoid(l / T) for l in logits_t]
    u_t = [np.minimum(p, 1.0 - p) for p in probs_t]

    ece_raw_pool, ece_raw_mean, ece_raw_std = ece_scores(probs_t, gts_t)
    ece_T_pool, ece_T_mean, ece_T_std = ece_scores(probs_T, gts_t)
    auc_pool, auc_mean, auc_std, skipped = auroc_scores(probs_t, gts_t, u_t)
    dices = dice_list(probs_t, gts_t)

    return {
        "method": method, "seed": seed, "arch": arch, "fp": fp, "ckpt": ckpt,
        "n_tiles": len(dices),
        "T": round(T, 4),
        "ece_pooled_raw": round(ece_raw_pool, 4),
        "ece_pooled_T": round(ece_T_pool, 4),
        "ece_tilemean_raw": round(ece_raw_mean, 4),
        "ece_tilemean_raw_std": round(ece_raw_std, 4),
        "auroc_pooled": round(auc_pool, 4),
        "auroc_tilemean": round(auc_mean, 4),
        "auroc_tilemean_std": round(auc_std, 4),
        "auroc_tiles_skipped": skipped,
        "dice_mean": round(float(np.mean(dices)), 4),
        "dice_std": round(float(np.std(dices)), 4),
    }


def run_sam2(device, limit: int) -> dict:
    from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
    from src.utils.data_loader import CarbideTileDataset

    ds = CarbideTileDataset(str(ROOT / "data"), split="test", augment=False, seed=42)
    w = SAM2Wrapper(device=device, mock_mode=False)  # rgb_mode default = minmax (P5 adopted)
    w.load_head(str(ROOT / SAM2_HEAD))
    w.eval()

    n = min(limit, len(ds)) if limit else len(ds)
    probs, gts, us = [], [], []
    for idx in range(n):
        item = ds[idx]
        img, gt = item[0], item[1]
        img1 = img[:1] if img.shape[0] >= 1 else img  # ch0 = SE2 (eval_fpn tiles protocol)
        with torch.no_grad():
            r = w.predict(img1.to(device))
        a = r.alpha
        p = (a[:, 1:2] / a.sum(dim=1, keepdim=True)).clamp(1e-7, 1 - 1e-7)[0, 0].cpu().numpy()
        g = np.asarray(gt).squeeze()
        g = (g > 0.5).astype(np.float32)
        probs.append(p)
        gts.append(g)
        us.append(r.u_composite[0, 0].cpu().numpy())
        if (idx + 1) % 20 == 0 or idx + 1 == n:
            print(f"  [sam2_evidential] {idx + 1}/{n} tiles")

    ece_pool, ece_mean, ece_std = ece_scores(probs, gts)
    auc_pool, auc_mean, auc_std, skipped = auroc_scores(probs, gts, us)
    dices = dice_list(probs, gts)
    u_mean = float(np.mean([u.mean() for u in us]))

    return {
        "method": "sam2_evidential", "seed": 42, "arch": "evidential_head_v2",
        "fp": "-", "ckpt": SAM2_HEAD,
        "n_tiles": len(dices),
        "T": "-",
        "ece_pooled_raw": round(ece_pool, 4),
        "ece_pooled_T": None,
        "ece_tilemean_raw": round(ece_mean, 4),
        "ece_tilemean_raw_std": round(ece_std, 4),
        "auroc_pooled": round(auc_pool, 4),
        "auroc_tilemean": round(auc_mean, 4),
        "auroc_tilemean_std": round(auc_std, 4),
        "auroc_tiles_skipped": skipped,
        "dice_mean": round(float(np.mean(dices)), 4),
        "dice_std": round(float(np.std(dices)), 4),
        "u_mean": round(u_mean, 4),
    }


def main():
    ap = argparse.ArgumentParser(description="T5.2 full-test ECE/AUROC calibration")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--methods", default="unet,attention_unet,deeplabv3plus,sam2")
    ap.add_argument("--limit", type=int, default=0, help="max tiles per split (0 = all)")
    ap.add_argument("--skip-sam2", action="store_true")
    a = ap.parse_args()

    device = torch.device(a.device)
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.skip_sam2 or "sam2" not in methods:
        methods = [m for m in methods if m != "sam2"]

    from src.utils.data_loader import get_tile_loaders
    _, val_loader, test_loader = get_tile_loaders(
        str(ROOT / "data"), batch_size=32, seed=42, in_channels=2, num_workers=0
    )

    rows = []
    for method in methods:
        if method == "sam2":
            rows.append(run_sam2(device, a.limit))
            continue
        for seed in sorted(CKPTS[method]):
            if seed in LOST.get(method, []):
                print(f"SKIP {method} seed {seed}: weights lost pre-versioning (tile results stand, T5_1_core_metrics.md)")
                continue
            rows.append(run_dense(method, seed, device, test_loader, val_loader, a.limit))

    print()
    print("| Method | Seed | fp | T | ECE_pooled_raw | ECE_pooled_T | ECE_tilemean_raw | AUROC_pooled | AUROC_tilemean | Dice |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['seed']} | {r['fp']} | {r['T']} | {r['ece_pooled_raw']} | "
              f"{r['ece_pooled_T']} | {r['ece_tilemean_raw']}+/-{r['ece_tilemean_raw_std']} | "
              f"{r['auroc_pooled']} | {r['auroc_tilemean']}+/-{r['auroc_tilemean_std']} | "
              f"{r['dice_mean']}+/-{r['dice_std']} |")

    print()
    print("| Method | seeds | ECE_pooled_T (mean±std) | AUROC_pooled (mean±std) | Dice (mean±std) |")
    print("|---|---|---|---|---|")
    for method in methods:
        rr = [r for r in rows if r["method"] == method]
        if not rr:
            continue
        ece_key = "ece_pooled_T" if rr[0]["ece_pooled_T"] is not None else "ece_pooled_raw"
        eces = [r[ece_key] for r in rr]
        aucs = [r["auroc_pooled"] for r in rr]
        dices = [r["dice_mean"] for r in rr]
        seeds = ",".join(str(r["seed"]) for r in rr)
        fmt = (lambda v: f"{np.mean(v):.4f}+/-{np.std(v):.4f}") if len(rr) > 1 else (lambda v: f"{v[0]:.4f}")
        print(f"| {method} | {seeds} | {fmt(eces)} | {fmt(aucs)} | {fmt(dices)} |")

    print()
    print("N/A rows (binary-mask-only outputs, no per-pixel probs): yolo_seg, sauvola, "
          "segsem_repro, sam2 zero-shot / GT-box FT mask branch.")
    print("attention_unet seed 42: weights lost pre-versioning -- seeds 0,1 only.")
    print("AUROC is invariant under the monotone temperature rescale (only ECE changes).")

    out = ROOT / "analysis" / "outputs" / "t5_2_calibration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"Saved {out} -- paste the table back.")


if __name__ == "__main__":
    main()
