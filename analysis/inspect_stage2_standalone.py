"""
analysis/inspect_stage2_standalone.py
=====================================
Isolated Stage-2 inspection with GT-box semantics, CPU-only, no retraining.

What it does (all read-only imports, no repo files modified):
  1. Imports EvidentialHead, UncertaintyDecomposer, SensoyEvidentialLoss,
     SAM2Wrapper (mock_mode=True so no SAM2 weights/GPU needed).
  2. Verifies Dirichlet invariants: alpha>1, S>=K=2, U_total in [0,1],
     probs in [0,1] — the T2.1 acceptance criteria.
  3. Quantifies the 16x resolution bottleneck: 8x8 features -> 128x128
     bilinear upsample; shows why 1-px boundary AUC is mechanically ~0.5
     (U near-constant inside a 1-2px band) while regional AUC can be high.
  4. Demonstrates prompt-semantics issue: default grid (4 fg points,
     margin 16) on a sparse carbide mask (~4.3% frac) usually prompts
     background-as-foreground; box vs grid vs point paths are enumerated
     without calling real SAM2 (mock predictor only for shape/contract).
  5. Checks loss behaviour on empty vs sparse GT (Dice=1.0 vanishing
     gradient) to document the v1 training failure mechanism without
     re-running training.
  6. Reports SAM2Wrapper contract: frozen encoder, trainable head only,
     RGB conversion (clamp [0,1] -> uint8 -> repeat 3ch), high-res feats
     unused, temperature default identity.

Usage:
    python analysis/inspect_stage2_standalone.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stage2_sam2.evidential_head import EvidentialHead
from src.stage2_sam2.uncertainty import UncertaintyDecomposer
from src.stage2_sam2.evidential_loss import SensoyEvidentialLoss
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper, _grid_prompts, _sem_to_rgb_numpy


def section(t):
    print()
    print("-" * 72)
    print(t)
    print("-" * 72)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    print("=" * 72)
    print("Stage-2 standalone inspection (GT-box semantics, CPU, mock SAM2)")
    print("=" * 72)

    section("1. Dirichlet invariants (T2.1 criteria: S>=K, alpha>1, U in [0,1])")
    head = EvidentialHead(in_channels=256, n_classes=2).eval()
    dec = UncertaintyDecomposer(n_classes=2)
    feats = torch.randn(2, 256, 8, 8)
    with torch.no_grad():
        alpha = head(feats)
        alpha_full = head.upsample(alpha, target_size=(128, 128))
        res = dec(alpha_full)
        S = res.S
    print(f"alpha shape {tuple(alpha_full.shape)} min={alpha_full.min():.4f} (must be >1.0)")
    print(f"S shape {tuple(S.shape)} min={S.min():.4f} mean={S.mean():.4f} (must be >=K=2)")
    print(f"probs range [{res.probs.min():.4f},{res.probs.max():.4f}] (must be in [0,1])")
    print(f"u_composite range [{res.u_composite.min():.4f},{res.u_composite.max():.4f}] (must be in [0,1])")
    print(f"u_aleatoric range [{res.u_aleatoric.min():.4f},{res.u_aleatoric.max():.4f}]")
    print(f"u_epistemic range [{res.u_epistemic.min():.4f},{res.u_epistemic.max():.4f}]")
    print(f"u_task range [{res.u_task.min():.4f},{res.u_task.max():.4f}]")
    ok = bool(alpha_full.min() > 1.0 and S.min() >= 2.0
              and res.u_composite.min() >= 0.0 and res.u_composite.max() <= 1.0 + 1e-4)
    print(f"INVARIANTS HOLD: {ok}")
    print(f"Head params: {head.count_parameters():,} (only trainable part; SAM2 ViT-H ~636M frozen)")

    section("2. Resolution bottleneck: 8x8 -> 128x128 (16x bilinear)")
    print("128px tile -> SAM2 stride 16 -> 8x8 feature map -> EvidentialHead (2x3x3 convs) -> 16x bilinear upsample.")
    print("Median carbide instance = 60px (~7x8px) ~= ~1 feature pixel; sub-3x3 specks are sub-pixel.")
    print("Bilinear 16x makes U near-constant inside any 1-2px boundary band.")
    # Numerical demo: constant-alpha tile with one perturbed feature pixel
    with torch.no_grad():
        f2 = torch.zeros(1, 256, 8, 8)
        f2[:, :, 4, 4] = 2.0  # single feature-pixel evidence bump
        a2 = head.upsample(head(f2), target_size=(128, 128))
        r2 = dec(a2)
        u = r2.u_composite[0, 0].numpy()
    # Variation inside a 16x16 block (one feature pixel footprint) vs across blocks
    block = u[64:80, 64:80]
    print(f"U std inside single feature-pixel footprint (16x16 block): {block.std():.5f} (expect ~small)")
    print(f"U std over full 128x128 tile: {u.std():.5f}")
    print("Current results show boundary r1 AUC ~0.51 for ANY head (T3.2 band-width probe: "
          "r1 0.511, r3 0.544, r5 0.576, r9 0.628, overall 0.83) — resolution ceiling, not head defect.")

    section("3. Prompt semantics with GT boxes (why grid/box matter)")
    H = W = 128
    coords, labels = _grid_prompts(H, W, n_points=4, margin=16)
    print(f"Default grid prompts (n=4, margin=16): {coords.tolist()} labels={labels.tolist()}")
    # Sparse GT: single 16px-radius blob (~4.9% frac, close to 4.26% mean)
    yy, xx = np.ogrid[:H, :W]
    gt = ((yy - 64) ** 2 + (xx - 64) ** 2 <= 16 ** 2).astype(np.float32)
    print(f"Synthetic sparse GT frac={gt.mean():.4f} (repo mean 0.0426)")
    hits = 0
    for (x, y) in coords:
        hits += int(gt[int(y), int(x)] > 0)
    print(f"Grid foreground hits on this GT: {hits}/4 (all 4 labelled foreground=1 regardless).")
    print("If a grid point lands on matrix but is labelled foreground, SAM2 is forced to "
          "segment background-as-carbide -> over-segmentation / low precision. "
          "Current results show SAM2 zero-shot P=0.53 R=0.76 and finetuned P=0.94 R=0.57: "
          "the two operating points of prompt/response trade-off.")
    # GT-box derivation (as in train_evid.py): tight box around GT
    ys, xs = np.where(gt > 0)
    gt_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    print(f"GT-derived tight box (bypass-YOLO protocol, T2.1): {gt_box}")
    print("Single tight box per tile still under-prompts multi-instance tiles "
          "(mean 4.45 instances/positive tile; T3.2: single best-box collapses full-image SAM2 "
          "0.06->0.005; all-box union recovers 0.59-0.67 but costs ~300 prompts, ~1min/image).")
    # RGB conversion contract
    t = torch.rand(1, H, W)
    rgb = _sem_to_rgb_numpy(t, torch.device("cpu"))
    print(f"_sem_to_rgb_numpy: [1,H,W] float [0,1] -> HWC uint8 RGB {rgb.shape} dtype={rgb.dtype} "
          f"(grayscale repeated 3x; no CLAHE/z-score; SAM2 natural-image stats expected -> domain gap).")

    section("4. Loss behaviour: empty GT vs sparse GT (v1 failure mechanism)")
    crit = SensoyEvidentialLoss(n_classes=2, kl_weight=0.2, dice_weight=1.0, t_warmup=20)
    with torch.no_grad():
        a = head.upsample(head(torch.randn(1, 256, 8, 8)), target_size=(H, W))
    empty = torch.zeros(1, 1, H, W)
    y_empty = torch.cat([1.0 - empty, empty], dim=1)
    loss_e, info_e = crit(a, y_empty, epoch=30)
    print(f"Empty GT (all background): total={info_e['total_loss']:.4f} dice={info_e['loss_dice']:.4f} "
          f"data={info_e['loss_data']:.4f} S_mean={info_e['mean_evidence_S']:.2f}")
    print("  -> soft-Dice is ~1.0 with vanishing gradient (eps/(P+eps)^2~0); only MSE/var learn "
          "(background fit + S growth 3.4->7.5). Matches v1 symptoms (S~5.4, NLL~0.29, AUC~0.5).")
    sparse = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).float()
    y_sparse = torch.cat([1.0 - sparse, sparse], dim=1)
    loss_s, info_s = crit(a, y_sparse, epoch=30)
    print(f"Sparse GT (blob, frac {gt.mean():.4f}): total={info_s['total_loss']:.4f} dice={info_s['loss_dice']:.4f} "
          f"data={info_s['loss_data']:.4f} S_mean={info_s['mean_evidence_S']:.2f}")

    section("5. SAM2Wrapper contract (mock, no weights needed)")
    w = SAM2Wrapper(device="cpu", mock_mode=True)
    print(f"mock_mode={w.is_mock} trainable={w.count_trainable():,} u_temperature={w.u_temperature}")
    tile = torch.rand(1, 1, H, W)
    r = w.predict(tile)
    print(f"predict(grid): probs {tuple(r.probs.shape)} U {tuple(r.u_composite.shape)} "
          f"prompt={r.prompt_type} score={r.score:.3f}")
    rb = w.predict(tile, box=torch.tensor([10.0, 15.0, 100.0, 110.0]))
    print(f"predict(box): prompt={rb.prompt_type} (YOLO Stage-1 path; GT box bypasses broken YOLO per T2.1)")
    # Multi-box union contract (shape only in mock; quality proven by T3.2 K-curves on real SAM2)
    rm = w.predict_multi_box(tile, boxes=torch.tensor([[10., 10., 40., 40.], [60., 60., 100., 100.]]))
    print(f"predict_multi_box(2 boxes): prompt={rm.prompt_type} probs {tuple(rm.probs.shape)} "
          f"(real-SAM2 K-curve: K1 0.005 / K10 0.06 / K50 0.23 / all 0.59 on WD6mm_31)")
    print("Frozen: SAM2 params requires_grad=False (real mode); only EvidentialHead trains. "
          "High-res SAM2 feats (H/4, H/8) are extracted but NEVER used — only image_embed (1/16) feeds the head.")
    print()
    print("DONE (no files modified; no training; CPU-only).")


if __name__ == "__main__":
    main()
