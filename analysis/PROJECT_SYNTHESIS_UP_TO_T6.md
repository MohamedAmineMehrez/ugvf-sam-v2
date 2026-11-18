# UGVF-SEM — Project Synthesis up to T6 (pre-manuscript state)

Status: ALL measurement tasks CLOSED (2026-10-28). Nothing remaining will
change a measured number: T7 is writing only, T8 is submission. This file is
the canonical feed for T7.1 (Results rewrite), superseding
`PROJECT_SYNTHESIS_UP_TO_T4.md`.

## 1. System at a glance

Deployment path: **U-Net (Stage 3) direct** — the rest of the cascade is the
**research vehicle** (T6(a); deployment verdict unchanged since T3.2/P7).

Cascade (research vehicle, T_max=10 protocol): YOLO-v2 tiled proposals
(conf 0.25) -> SAM2.1-hiera-large (frozen) + evidential head (v2, ~369K
params) -> soft uncertainty routing w = sig(beta.z(U)) (beta passed 16, module
clamps to 10; prompt gate: no box -> U-Net direct) -> variational level-set
(λ1/λ2/λ3 = 0.01/0.001/0.1, C0 = 1.5454).

## 2. Primary segmentation results (Table 2 backbone)

### 2.1 Tile-level, n = 192 test tiles, seed-42 checkpoints (T4 sweep = T5.3 basis)

| method | tile Dice | note |
|---|---|---|
| attention_unet | 0.9154 | best |
| deeplabv3plus | 0.8950 | |
| unet | 0.8929 | deployment architecture |
| yolo_seg | 0.6760 | P 0.667 / R 0.802 |
| sam2_finetuned | 0.6734 | P 0.9355 / R 0.5701 |
| sam2_zero_shot | 0.5609 | |
| sauvola | 0.1883 | classical, over-predicts (R~0.9 / P~0.1) |
| segsem_repro | 0.1209 | WORSE than raw Sauvola (-0.0675) |

### 2.2 Multi-seed tile means (T5.1/T5.2, fixed split = loader seed 42)

| method | seeds | tile Dice (mean+/-std) |
|---|---|---|
| unet | 0,1,42 | 0.9060+/-0.0104 |
| attention_unet | 0,1 (42 lost) | 0.9052+/-0.0089 |
| deeplabv3plus | 0,1,42 | 0.9010+/-0.0044 |
| sam2_ft | 3 seeds | 0.6982+/-0.0288 |
| yolo | 3 seeds | 0.6678+/-0.0075 |

(T5.1 also quotes attention 0.9086+/-0.0106 — that mean includes the seed-42
T4-sweep value; seeds 0,1 only give 0.9052.)

### 2.3 Full-image stitched (T5.1, 128/96 overlap)

unet 0.9133; attention 0.9127 (seeds 0,1); deeplab 0.9129 (seed-42 0.9279);
sauvola 0.1999; yolo 0.7504; SAM2 mask union 0.7103; soft blend 0.7984.

## 3. Uncertainty / calibration (T5.2, Table 2 uncertainty columns)

| method | ECE_pooled@T | AUROC_pooled | AUROC_tilemean | seeds |
|---|---|---|---|---|
| unet | 0.0022+/-0.0001 | 0.6157+/-0.0169 | 0.70-0.73 | 0,1,42 |
| attention_unet | 0.0016 | 0.6599+/-0.0480 | 0.71-0.76 | 0,1 |
| deeplabv3plus | 0.0013 | 0.8966+/-0.0061 | 0.91-0.92 | 0,1,42 |
| **SAM2 evidential (v2)** | **0.0143 (raw)** | **0.9329** | **0.9492+/-0.0697** | 42 |

- Temperature scaling fitted on VAL only; T = 1.60-2.78; ECE improves 20-45%.
- YOLO / Sauvola / SegSEM / SAM2 mask branches: N/A (binary outputs, no
  per-pixel probabilities) — itself a paper point: calibrated UQ is a
  capability differentiator, not a metric the baselines provide.
- Headline: softmax confidence is a weak pixel-level failure detector for
  U-Net/Attention (AUROC 0.62/0.66), decent for DeepLab (0.90), and the
  evidential head is the best failure detector despite 6x higher ECE
  (0.0143, still << 0.05 target). The two stages are complementary — the
  cascade's core quantitative claim.

## 4. Statistical significance (T5.3)

Wilcoxon signed-rank, paired per-tile Dice, all C(8,2)=28 baseline pairs,
Holm-Bonferroni (`analysis/outputs/t5_3_wilcoxon.json`):
- **26/28 pairs *** (p<0.001)**, 1 pair * (sam2_zero vs yolo, p_holm 0.011),
  **1 pair ns: SAM2-ft vs YOLO (p=0.946, delta -0.0025) — a statistical tie**;
  differentiator is the operating point (P/R above), not Dice.
- Dense ordering Attention > DeepLab > U-Net, all *** (attention vs unet
  p=1.79e-08, 119 strict wins + 15 ties).
- Fine-tuning: zero-shot -> ft +0.1126 *** (2.52e-04).
- Never cite segsem 0.1209 without "significantly worse than raw Sauvola."
- Report U-Net vs DeepLab with mean AND median (mean -0.0021, median +0.0098).

## 5. Cascade-level stage tracers (3 holdout images, recorded + this-session rerun)

| stage | recorded T3.2 | rerun 2026-10-28 |
|---|---|---|
| SAM2 (all-box union) | 0.7103 | 0.7103 **(exact)** |
| U-Net | 0.9178 | 0.9101 (pre-P5 preprocessing drift, fingerprint identical) |
| soft blend (b16) | 0.7898 | 0.8182 |
| level-set | 0.7926 | 0.8169 |

Deployment (U-Net bypass) stays ~9-13 Dice points above the live cascade;
oracle routing ceiling only +0.04 — this is why the cascade is the research
vehicle and U-Net bypass is the product.

## 6. Ablations (T6 — all rows, `analysis/T6_ablations.md`)

| row | ablation | outcome |
|---|---|---|
| (a) | component drop / bypass | bypass stands (0.9178 vs 0.7898 recorded; 0.9101 vs 0.8182 rerun); YOLO-drop (6.4(a)) NOT triggered; P7 fork rejected on evidence |
| (b) | **soft vs hard-threshold routing** | soft wins everywhere: hard tau=0 -0.0082, tau=0.1 -0.0140, tau=0.3 -0.0234, tau=0.5 -0.0315 (paired, 3/3 images). Graded transition band (~12% of pixels) is load-bearing — the differentiability claim is now measured, not asserted |
| (c) | SAM2-only (no routing, no U-Net) | 0.7103; routing adds +0.0795/+0.1079 |
| (d) | level-set stage | neutral: +0.0028 recorded / -0.0013 rerun |
| (e) | **compactness prior lambda3** | inert at deployed 0.1 (delta ~1e-6, 1-iteration convergence); acts at 100x (+0.0029, 2/3 GT-compactness mixed). Limitation recorded: C0=1.5454 is tile-scale per-particle, whole-image C~500 — per-component reformulation needed |
| (f) | no physics augmentation (KO) | aug HURTS: OFF - aug +0.0103/+0.0134/+0.0100 at budgets 3/5/10 |
| (g) | curriculum + memory bank | full-scale: final +0.0134 (0.9567 vs 0.9433) but costs early epochs; test medians favor OFF (0.9710 vs 0.9660); marginal/mixed, report both directions |
| (h) | PDE-residual term | +0.0000 (paired; masks identical to lambda=1e-2) |

## 7. Honest-negatives ledger (paper must keep)

- SAM2-ft ~= YOLO statistically (ns pair) — claim operating point, not Dice.
- SegSEM repro worse than Sauvola.
- Bilevel routing optimization failed to promote; blend is not deployment.
- Bilevel/routing T3.2 probe: oracle ceiling +0.04.
- Physics aug negative; PDE term zero; LS prior inert at deployment weight.
- Stage-2 mask-branch tile Dice (0.6734) vs its evidential path (0.7426) are
  different outputs — keep separate in comparisons.
- Prior holdout AUC ~0.83 (T3.2) vs tile-test 0.933 (T5.2): different domains,
  do not mix.

## 8. Remaining work (none affects measurements)

- T7.4 failure gallery: re-dump command pending (cosmetic; captions drafted in
  `analysis/T7_4_failure_gallery.md`; tiles 104,168,50,155,77).
- T7.1 results rewrite (feed = this file + T5x/T6 records), T7.2 related work
  table, T7.3 convergence/stability analysis text, T7.5 reproducibility
  package, T7.6 journal formatting, T8 submission.
- T3.5 checkbox: formally open, superseded by the canonical 2ch z-scored path —
  note it, do not silently close.
