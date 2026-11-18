"""T6(b) hard-threshold routing + T6(e) no-prior level-set ablations (GPU, <10 min).

Mirrors scripts/trace_stage_metrics.py EXACTLY for the shared cascade
(checkpoints, conf 0.25, top_k=0 all boxes, u_temperature 1.0, beta 16,
T_max=10, lambdas from config/level_set_params.yaml), so results pair with the
recorded T3.2 trace anchors (experiments/results/T3.2_baseline_diagnostics.json
per-image means): sam2 0.7103 / unet 0.9178 / blended 0.7898 / levelset 0.7926.
(Heads-up: earlier session notes quoted blend 0.7984 / LS 0.7975 — those are the
T5.1 full-image stitch artifacts, NOT this cascade; on-disk trace JSON is the
authoritative anchor set.)

T6(b): replace the soft sigmoid routing weight w = s(beta * z(U)) with a hard
threshold w = 1[z(U) > tau], tau in {0.0, 0.1, 0.3, 0.5}, keeping everything
else identical. tau=0.0 is the beta->inf limit of the same normalization.
Z-score normalization copied verbatim from SoftRouter._compute_weights
(per-image mean/std, eps=1e-8).

T6(e): level-set run twice per image on the deployed soft blend:
 (A) deployed lambda3=0.1 (anchor 0.7975), (B) lambda3=0.0 (no compactness
prior). Paired Dice / IoU / HD95 / compactness(pred vs gt, same estimator).

Prints ASCII-only tables (Windows console: no +/- unicode beyond +/-, --).
Saves analysis/outputs/t6_be_ablation.json.

Usage:
  .venv311\\Scripts\\python.exe analysis\\ablation_t6_be.py --device cuda --limit 1   # smoke
  .venv311\\Scripts\\python.exe analysis\\ablation_t6_be.py --device cuda             # full
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.stage1_yolo.inference import YOLODetector
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage3_unet.model import UNet, load_carde_weights
from src.routing import SoftRouter, prompt_mask, apply_prompt_gate
from src.stage4_levelset.evolution import LevelSetEvolver, EvolverConfig
from src.utils.data_loader import CarbideHoldOutDataset, inference_2ch_from_merged
from src.utils.metrics import (dice_score, iou_score, hausdorff_distance,
                               shape_compactness)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("ablation_t6_be")

UNET_CKPT = "experiments/checkpoints/unet/best_model.pt"
HEAD_CKPT = "experiments/checkpoints/evidential_stage2_v2/best_head.pt"
YOLO_CKPT = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt"
LS_ARGS = dict(lambda1=0.01, lambda2=0.001, lambda3=0.1)  # deployed (trace defaults)
C0 = 1.5454  # config/level_set_params.yaml


def fingerprint(model) -> str:
    import hashlib
    flat = torch.cat([p.detach().flatten()[:20000].cpu() for p in model.parameters()]).numpy().tobytes()
    return hashlib.sha1(flat).hexdigest()[:8]


def hard_weight_from_u(u: torch.Tensor, tau: float) -> torch.Tensor:
    """T6(b): w = 1[z(U) > tau], z-score identical to SoftRouter._compute_weights
    (norm_per_image=True, eps=1e-8). B=1 here, mirroring the trace call."""
    B = u.shape[0]
    flat = u.view(B, -1)
    mu = flat.mean(dim=1).view(B, 1, 1, 1)
    sig = flat.std(dim=1).view(B, 1, 1, 1) + 1e-8
    z = (u - mu) / sig
    return (z > tau).float()


def blend(sam2_probs, unet_probs, w):
    return (1.0 - w) * sam2_probs + w * unet_probs


def make_evolver(device):
    """Fresh evolver per LS run (config loaded from yaml, T_max=10) — no
    cross-run state. Identical to the trace construction."""
    cfg = EvolverConfig.from_yaml(str(PROJECT_ROOT / "config" / "level_set_params.yaml"))
    cfg.T_max = 10
    ev = LevelSetEvolver(config=cfg, device=device)
    ev.update_config(**LS_ARGS)
    return ev


def ls_metrics(mask_preds, gt) -> dict:
    m = {
        "dice": float(dice_score(mask_preds, gt)),
        "iou": float(iou_score(mask_preds, gt)),
        "hd95": float(hausdorff_distance(mask_preds, gt, threshold=0.5)),
        "compactness_pred": float(shape_compactness(mask_preds)),
        "compactness_gt": float(shape_compactness(gt)),
    }
    m["compactness_err_vs_gt"] = abs(m["compactness_pred"] - m["compactness_gt"])
    m["compactness_err_vs_C0"] = abs(m["compactness_pred"] - C0)
    return m


def main():
    ap = argparse.ArgumentParser(description="T6(b) hard routing + T6(e) no-prior LS ablations")
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=3, help="holdout images (3 = all)")
    ap.add_argument("--beta", type=float, default=16, help="deployed soft routing beta (as recorded)")
    ap.add_argument("--top-k", type=int, default=0, help="SAM2 boxes (0 = all YOLO boxes)")
    ap.add_argument("--u-temperature", type=float, default=1.0)
    ap.add_argument("--taus", type=str, default="0.0,0.1,0.3,0.5",
                    help="hard-threshold taus on z-scored U, comma-separated")
    args = ap.parse_args()

    taus = [float(t) for t in args.taus.split(",")]
    device = args.device
    dev_t = torch.device(device)

    out = {
        "protocol": {
            "device": device, "beta": args.beta, "top_k": args.top_k,
            "u_temperature": args.u_temperature, "taus": taus,
            "conf": 0.25, "ls": dict(LS_ARGS, T_max=10, C0_yaml=C0),
            "unet_ckpt": UNET_CKPT, "head_ckpt": HEAD_CKPT, "yolo_ckpt": YOLO_CKPT,
            "note_beta_clamp": "SoftRouter.beta_max=10.0 clamps the effective "
                               "weight field; identical to the recorded runs",
        },
        "per_image": [],
        "aggregate": {},
        "ls_pair": {},
    }

    holdout_ds = CarbideHoldOutDataset(data_root=str(PROJECT_ROOT / "data"))
    log.info("Holdout dataset: %d images", len(holdout_ds))

    yolo = YOLODetector(weights=str(PROJECT_ROOT / YOLO_CKPT), conf_thresh=0.25, device=device)
    sam2 = SAM2Wrapper(
        checkpoint=str(PROJECT_ROOT / "models" / "sam2" / "sam2.1_hiera_large.pt"),
        config_file=str(PROJECT_ROOT / "models" / "sam2" / "sam2.1_hiera_large.yaml"),
        device=device, mock_mode=False, u_temperature=args.u_temperature,
    )
    head_p = PROJECT_ROOT / HEAD_CKPT
    if head_p.exists():
        sam2.load_head(str(head_p))
        log.info("Loaded evidential head: %s", head_p)
    else:
        log.warning("Evidential head NOT found at %s — results will drift!", head_p)
    sam2.eval()

    unet = UNet(in_channels=2, out_channels=1).to(dev_t)
    unet = load_carde_weights(unet, str(PROJECT_ROOT / UNET_CKPT), device=device)
    unet.eval()
    fp = fingerprint(unet)
    out["protocol"]["unet_fingerprint"] = fp
    log.info("UNet fingerprint: %s (anchor: 7df20fd0 = seed-1 as used by trace)", fp)

    router = SoftRouter(beta_init=args.beta).to(dev_t)
    router.eval()

    n_images = min(args.limit, len(holdout_ds))
    with torch.no_grad():
        for idx in range(n_images):
            image, gt_mask, meta = holdout_ds[idx]
            stem = meta["stem"]
            log.info("--- Image %d/%d: %s", idx + 1, n_images, stem)

            image = image.unsqueeze(0).to(dev_t)
            gt = gt_mask.unsqueeze(0).to(dev_t)
            image_2ch = (inference_2ch_from_merged(image) if image.shape[1] == 1 else image)

            # Stage 1: YOLO (as trace)
            det = yolo.detect_auto(image.squeeze(0))
            yolo_box = det.best_box
            yolo_det = det if det.has_detections else None
            sam2_boxes = None
            if yolo_det is not None:
                _order = yolo_det.scores.argsort(descending=True)
                sam2_boxes = yolo_det.boxes[_order]

            # Stage 2: SAM2 multi-prompt union (all boxes, top_k=None)
            sam2_img = image if image.shape[1] == 1 else image.mean(dim=1, keepdim=True)
            _top_k = args.top_k if args.top_k > 0 else None
            sres = sam2.predict_multi_box(sam2_img, sam2_boxes, top_k=_top_k)
            sam2_probs, u_comp = sres.probs, sres.u_composite
            sam2_dice = dice_score(sam2_probs.cpu().numpy(), gt.cpu().numpy())

            # Stage 3: U-Net
            unet_probs = torch.sigmoid(unet(image_2ch.to(dev_t)))
            unet_dice = dice_score(unet_probs.cpu().numpy(), gt.cpu().numpy())

            _pm = prompt_mask(yolo_box, 1, sam2_probs.device)

            def gated(bl, w):
                bg, wg = apply_prompt_gate(bl, unet_probs, w, _pm)
                rate = float((wg > 0.5).float().mean())
                return bg, rate

            rec = {
                "image": stem,
                "sam2_dice": round(sam2_dice, 4),
                "unet_dice": round(unet_dice, 4),
                "has_yolo_box": yolo_box is not None,
            }

            # ---- T6(b): deployed soft beta=16 (recorded trace blend mean 0.7898) ----
            rr = router(sam2_probs, unet_probs, u_comp)
            bg, rate = gated(rr.blended, rr.weights)
            soft_dice = dice_score(bg.cpu().numpy(), gt.cpu().numpy())
            w_soft = rr.weights
            band = float(((w_soft > 0.05) & (w_soft < 0.95)).float().mean())
            rec["soft_beta16"] = {
                "dice": round(soft_dice, 4),
                "iou": round(iou_score(bg.cpu().numpy(), gt.cpu().numpy()), 4),
                "fallback_rate": round(rate, 4),
                "mean_w": round(float(w_soft.mean()), 4),
                "transition_band_frac_0.05_0.95": round(band, 4),
            }
            soft_ref = bg  # deployed blend, input to T6(e)
            log.info("  soft b16: dice=%.4f fallback=%.3f band=%.3f",
                     soft_dice, rate, band)

            # ---- T6(b): hard thresholds ----
            for tau in taus:
                wh = hard_weight_from_u(u_comp, tau)
                bh, rh = gated(blend(sam2_probs, unet_probs, wh), wh)
                d = dice_score(bh.cpu().numpy(), gt.cpu().numpy())
                rec[f"hard_tau{tau:g}"] = {
                    "dice": round(d, 4),
                    "iou": round(iou_score(bh.cpu().numpy(), gt.cpu().numpy()), 4),
                    "fallback_rate": round(rh, 4),
                    "mean_w": round(float(wh.mean()), 4),
                    "dice_delta_vs_soft": round(d - soft_dice, 4),
                }
                log.info("  tau=%.1f  dice=%.4f (delta %+.4f)  w>0.5 frac=%.3f",
                         tau, d, d - soft_dice, rh)

            # ---- T6(e): level-set lambda3 sweep (prior dose-response) ----
            # Primary pair: deployed 0.1 vs no-prior 0. Extra: 1.0 / 10.0 to
            # test whether the compactness prior CAN act on current inputs.
            for tag, lam3 in [("ls_deploy_l3_0.1", 0.1), ("ls_noprior_l3_0", 0.0),
                              ("ls_sens_l3_1", 1.0), ("ls_sens_l3_10", 10.0)]:
                ev = make_evolver(dev_t)
                if abs(lam3 - LS_ARGS["lambda3"]) > 0:
                    ev.update_config(lambda3=lam3)
                lso = ev.evolve(prob_map=soft_ref, image=sam2_img,
                                uncertainty=u_comp, verbose=False)
                m = ls_metrics(lso.mask.cpu().numpy(), gt.cpu().numpy())
                m["iterations"] = lso.n_iterations
                m["converged"] = bool(lso.converged)
                m["lambda3"] = lam3
                rec[tag] = m
                log.info("  %s: dice=%.4f hd95=%.2f comp=%.3f (iters=%d)",
                         tag, m["dice"], m["hd95"], m["compactness_pred"], m["iterations"])

            log.info("  sam2=%.4f unet=%.4f soft=%.4f | LS %.4f vs %.4f",
                     sam2_dice, unet_dice, soft_dice,
                     rec["ls_deploy_l3_0.1"]["dice"], rec["ls_noprior_l3_0"]["dice"])
            out["per_image"].append(rec)

    # ---- aggregates (mean +/- std over images) ----
    # Note: beta clamps at 10 in the module; hard tau=0.0 is the equivalent limit.
    variants = ["soft_beta16"] + [f"hard_tau{t:g}" for t in taus]
    agg = out["aggregate"]
    for v in variants:
        ds = [r[v]["dice"] for r in out["per_image"]]
        agg[v] = {"dice_mean": round(float(np.mean(ds)), 4),
                  "dice_std": round(float(np.std(ds)), 4)}
    ls_variants = ["ls_deploy_l3_0.1", "ls_noprior_l3_0", "ls_sens_l3_1", "ls_sens_l3_10"]
    dmap, dhard = [r["ls_deploy_l3_0.1"]["dice"] for r in out["per_image"]], \
                  [r["ls_noprior_l3_0"]["dice"] for r in out["per_image"]]
    for lv in ls_variants:
        ds = [r[lv]["dice"] for r in out["per_image"]]
        agg[lv] = {"dice_mean": round(float(np.mean(ds)), 4),
                   "dice_std": round(float(np.std(ds)), 4)}

    out["ls_pair"] = {
        "dice_delta_noprior_minus_deploy": [round(b - a, 4) for a, b in zip(dmap, dhard)],
        "hd95_deploy": [r["ls_deploy_l3_0.1"]["hd95"] for r in out["per_image"]],
        "hd95_noprior": [r["ls_noprior_l3_0"]["hd95"] for r in out["per_image"]],
        "compactness_pred_deploy": [r["ls_deploy_l3_0.1"]["compactness_pred"] for r in out["per_image"]],
        "compactness_pred_noprior": [r["ls_noprior_l3_0"]["compactness_pred"] for r in out["per_image"]],
        "compactness_gt": [r["ls_deploy_l3_0.1"]["compactness_gt"] for r in out["per_image"]],
        "compactness_err_vs_gt_deploy": [r["ls_deploy_l3_0.1"]["compactness_err_vs_gt"] for r in out["per_image"]],
        "compactness_err_vs_gt_noprior": [r["ls_noprior_l3_0"]["compactness_err_vs_gt"] for r in out["per_image"]],
        # lambda3 dose-response (all four variants)
        "lambda3_sweep": {
            lv: {"dice": [r[lv]["dice"] for r in out["per_image"]],
                 "compactness_pred": [r[lv]["compactness_pred"] for r in out["per_image"]],
                 "iterations": [r[lv]["iterations"] for r in out["per_image"]],
                 "converged": [r[lv]["converged"] for r in out["per_image"]]}
            for lv in ls_variants},
        "scale_note": "shape_compactness on full-image masks is per-image scalar "
                      "(hundreds, incl. truncated particles); C0=1.5454 is the "
                      "tile-era per-particle target — scale mismatch recorded in T6 documentation",
    }

    # ---- ASCII-only report ----
    print()
    print("=" * 78)
    print("T6(b) HARD-THRESHOLD ROUTING + T6(e) NO-PRIOR LEVEL-SET ABLATIONS")
    print("=" * 78)
    print(f"UNet fingerprint: {fp}   beta={args.beta:g} (module clamps to 10)  "
          f"device={device}")
    print()
    print("-- Per-image stage dice (sam2 / unet / soft blend beta16) --")
    print("| image | sam2 | unet | soft_beta16 |")
    print("|---|---|---|---|")
    for r in out["per_image"]:
        print(f"| {r['image']} | {r['sam2_dice']} | {r['unet_dice']} | "
              f"{r['soft_beta16']['dice']} |")
    print()
    print("-- T6(b): per-image dice, blend variants (delta vs soft in parens) --")
    print("| image | " + " | ".join(variants) + " |")
    print("|---|" + "---|" * len(variants))
    for r in out["per_image"]:
        cells = []
        for v in variants:
            d = r[v]["dice"]
            dv = f" ({r[v]['dice_delta_vs_soft']:+.4f})" if "delta" in r[v] else ""
            cells.append(f"{d}{dv}")
        print("| " + r["image"] + " | " + " | ".join(cells) + " |")
    print()
    head = "| variant | dice mean | dice std |"
    print("-- T6(b): aggregate --")
    print(head)
    print("|---|---|---|")
    for v in variants:
        a = agg[v]
        print(f"| {v} | {a['dice_mean']} | {a['dice_std']} |")
    print()
    print("-- T6(e): level-set pair (deployed lambda3=0.1 vs no-prior lambda3=0) --")
    print("| image | LS deploy | LS no-prior | d-dice | comp deploy | comp no-prior | comp gt | hd95 dep | hd95 nop |")
    print("|---|---|---|---|---|---|---|---|---|")
    lp = out["ls_pair"]
    for r, dd, cp, cn, cg, hda, hdb in zip(
            out["per_image"], lp["dice_delta_noprior_minus_deploy"],
            lp["compactness_pred_deploy"], lp["compactness_pred_noprior"],
            lp["compactness_gt"], lp["hd95_deploy"], lp["hd95_noprior"]):
        a_db, a_nb = r["ls_deploy_l3_0.1"]["dice"], r["ls_noprior_l3_0"]["dice"]
        print(f"| {r['image']} | {a_db} | {a_nb} | {dd:+.4f} | {cp:.3f} | "
              f"{cn:.3f} | {cg:.3f} | {hda:.1f} | {hdb:.1f} |")
    mean_dep, mean_np = agg["ls_deploy_l3_0.1"]["dice_mean"], agg["ls_noprior_l3_0"]["dice_mean"]
    print(f"| MEAN | {mean_dep} | {mean_np} | {mean_np - mean_dep:+.4f} | | | | | |")
    print()
    print("-- T6(e): lambda3 dose-response (dice per image; iters=conv flag) --")
    print("| lambda3 | " + " | ".join(r["image"] for r in out["per_image"]) + " | MEAN |")
    print("|---|" + "---|" * (len(out["per_image"]) + 1))
    for lv in ls_variants:
        cells = []
        for r in out["per_image"]:
            it = r[lv]["iterations"]
            cv = "y" if r[lv]["converged"] else "n"
            cells.append(f"{r[lv]['dice']} (it{it},{cv})")
        lam3 = out["per_image"][0][lv]["lambda3"]
        print(f"| {lam3} | " + " | ".join(cells) + f" | {agg[lv]['dice_mean']} |")

    out_p = PROJECT_ROOT / "analysis" / "outputs" / "t6_be_ablation.json"
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print()
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
