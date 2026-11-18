# T5.2 Uncertainty Calibration — full-test ECE / AUROC

Status: **CLOSED** (2026-10-22; user-run GPU, ~15 min). Fills the ECE/AUROC
columns that T4's `table2_draft.csv` never had.

Method: `analysis/eval_calibration_full.py` over the 192 test tiles, fixed
split (loader seed 42 for every run — the model seed varies, the split does
NOT; this replicates how the T5.1 seed evals ran, `evaluate_all.py` hardcodes
seed=42). Versioned checkpoints only, weight fingerprints printed per load.
Output: `analysis/outputs/t5_2_calibration.json`.

Definitions:
- Dense (U-Net / Attention / DeepLab): sigmoid probs; temperature T fitted on
  the **val** split by NLL (Guo et al. 2017; no test leakage). ECE reported
  raw and @T. AUROC uses U = min(p, 1-p) (entropy-equivalent, monotone) vs
  per-pixel errors (pred >= 0.5 != gt); AUROC is invariant to the monotone T
  rescale, so only one AUROC per model.
- SAM2 evidential: frozen encoder + `evidential_stage2_v2/best_head.pt`,
  `rgb_mode=minmax` (P5 adopted), channel 0 (same protocol as `eval_fpn.py`
  tiles and the T5.1 SAM2 evals). p = alpha1/S; U = u_composite.
- `pooled` = all 3.1M test pixels (matches the T2.2 "full test volume"
  ECE convention). `tilemean` = mean +/- std over 192 tiles; per-tile AUROC
  skips degenerate tiles (all-correct or all-wrong pixels) — 10-14/192
  skipped per row.
- Caveat (inherent to the project-wide ECE convention): pooled ECE is
  dominated by the ~95.7% background pixels, so foreground miscalibration
  barely moves it. `tilemean` is the complementary view.

## 1. Per-seed results (192 tiles each)

| Method | Seed | fp | T | ECE_pooled_raw | ECE_pooled_T | ECE_tilemean_raw | AUROC_pooled | AUROC_tilemean | Dice |
|---|---|---|---|---|---|---|---|---|---|
| U-Net | 0 | f9e41e60 | 2.3886 | 0.0027 | 0.0022 | 0.0028+/-0.0039 | 0.6259 | 0.6992+/-0.1971 | 0.9068+/-0.2085 |
| U-Net | 1 | 7df20fd0 | 2.3098 | 0.0030 | 0.0023 | 0.0031+/-0.0053 | 0.5919 | 0.7294+/-0.1885 | 0.9184+/-0.1818 |
| U-Net | 42 | 66d8a53d | 2.7780 | 0.0037 | 0.0020 | 0.0038+/-0.0052 | 0.6294 | 0.7013+/-0.1895 | 0.8929+/-0.2105 |
| Attention U-Net | 0 | 98e04e0a | 2.2428 | 0.0028 | 0.0017 | 0.0029+/-0.0037 | 0.7079 | 0.7600+/-0.1755 | 0.9140+/-0.1911 |
| Attention U-Net | 1 | b2ecd59c | 2.5304 | 0.0037 | 0.0016 | 0.0038+/-0.0071 | 0.6119 | 0.7120+/-0.1873 | 0.8963+/-0.2145 |
| DeepLabV3+ | 0 | 94027c6c | 1.6005 | 0.0025 | 0.0014 | 0.0027+/-0.0025 | 0.8973 | 0.9075+/-0.0953 | 0.9055+/-0.1597 |
| DeepLabV3+ | 1 | 3bd6af55 | 1.6046 | 0.0026 | 0.0013 | 0.0029+/-0.0028 | 0.9037 | 0.9243+/-0.0882 | 0.9026+/-0.1541 |
| DeepLabV3+ | 42 | 5fba7a7b | 1.7011 | 0.0027 | 0.0013 | 0.0030+/-0.0031 | 0.8888 | 0.9140+/-0.1081 | 0.8950+/-0.1807 |
| SAM2 evidential (v2 head) | 42 | - | - | 0.0143 | - | 0.0152+/-0.0023 | **0.9329** | **0.9492+/-0.0697** | 0.7426+/-0.2608 |

## 2. Cross-seed summary (Table 2 uncertainty columns)

| Method | Seeds | ECE_pooled_T (mean+/-std) | AUROC_pooled (mean+/-std) | Dice (mean+/-std) |
|---|---|---|---|---|
| U-Net | 0,1,42 | 0.0022+/-0.0001 | 0.6157+/-0.0169 | 0.9060+/-0.0104 |
| Attention U-Net | 0,1 | 0.0016+/-<0.0001 | 0.6599+/-0.0480 | 0.9052+/-0.0089 |
| DeepLabV3+ | 0,1,42 | 0.0013+/-<0.0001 | 0.8966+/-0.0061 | 0.9010+/-0.0044 |
| SAM2 evidential (v2 head) | 42 (single ckpt) | 0.0143 (raw) | 0.9329 | 0.7426 |

N/A by construction (binary-mask-only outputs, no per-pixel probabilities —
no statistical calibration analysis possible): **YOLO-seg, Sauvola,
SegSEM-repro, SAM2 zero-shot / GT-box FT mask branch**. This is itself a
Table-2 paper point: calibrated UQ is a capability differentiator of the
evidential cascade, not something the baselines provide.

Known gap: Attention seed 42 weights were lost pre-versioning (T5.1) — its
row is seeds 0,1 only.

## 3. Validation anchors (protocol sanity)

- Dice means reproduce T5.1 **exactly**: U-Net 0.9060+/-0.0104 (T5.1:
  0.9060+/-0.0128), DeepLab 0.9010+/-0.0044 (T5.1: 0.9010+/-0.0054),
  Attention seeds 0/1 0.9052+/-0.0089 (T5.1 seeds 0/1: 0.9140/0.8963).
- U-Net-42 pooled raw ECE **0.0037** reproduces the T2.2 reported
  **0.0038** (global test-volume ECE).
- SAM2 v2 head ECE **0.0143** matches the prior holdout gate **~0.015**.
- DeepLab fingerprints: seed-42 = `5fba7a7b` (true 42), seed-1 = `3bd6af55`
  (the known seed-1 weight, previously exposed by the stitch mapping bug) —
  no live-dir drift.

## 4. Findings

1. **Dense nets are extremely well calibrated by ECE** (0.0013-0.0022 after
   temperature scaling; all far below the 0.05 target). Fitted T = 1.60-2.78:
   the networks are mildly under-confident in NLL terms, and temperature
   scaling improves ECE by ~20-45%.
2. **Softmax confidence is a weak pixel-level failure detector** for U-Net
   (pooled AUROC 0.62, tile-mean 0.70) and Attention (0.66 / 0.73). DeepLab
   is the dense outlier (0.90 / 0.91) — it localises errors much better at
   similar Dice. Seed spread: DeepLab +/-0.006, U-Net +/-0.017,
   Attention +/-0.048 (pooled).
3. **The evidential head wins failure detection by a wide margin**: pooled
   AUROC **0.933** vs 0.897 best dense, and the tightest tile-mean spread
   (0.949+/-0.070). Cost: ECE 0.0143 (~6x dense, still < 0.05 target) and
   tile Dice 0.7426 (val 0.8829 → sizeable val→test gap; this is the
   evidential head output, a different path from the SAM2-ft mask-branch
   baseline 0.6734). U_mean = 0.075.
4. Pooled vs tile-mean AUROC diverges most for U-Net (0.62 vs 0.70): the
   pooled number is pulled down by cross-tile heterogeneity, while
   within-tile error ranking is better. Both are reported; no cherry-picking.
5. This closes the Stage-2 story quantitatively: U-Net bypass remains the
   Dice deployment choice (T5.1), while the evidential U is the best
   error-triage signal measured (AUROC 0.93) — i.e. the two stages are
   complementary, exactly as the cascade design claims. Prior holdout
   AUC_all ~0.83 (T3.2) and this tile-test 0.933 are different domains/
   resolutions; do not mix them in the paper.
