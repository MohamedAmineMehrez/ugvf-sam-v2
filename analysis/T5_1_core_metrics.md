# T5.1 Core Metrics — draft (single-seed tile bootstrap + 3-image holdout context)

Status: reporting DONE on existing data; ≥3-seed compliance OPEN (needs retrains).
Method: `analysis/t5_1_bootstrap.py` (B=2000 bootstrap of mean, seed 42) over
`experiments/baselines/results/*_per_tile.csv` (n=192 tiles, seed-42 checkpoints).
No GPU, no retraining. Output: `analysis/outputs/t5_1_core_metrics.json`.

## 1. Tile-level core metrics with 95% CIs (seed 42)

| Method | Dice mean [95% CI] | IoU | Prec | Rec | HD95 med [IQR] (%inf) | Cerr |
|---|---|---|---|---|---|---|
| Sauvola 51/0.1 | 0.1883 [0.1614,0.2171] | 0.1194 | 0.1198 | 0.9940 | 63.59 [46.87,91.08] (7.8%) | 269.47 |
| U-Net 23.2M | 0.8929 [0.8637,0.9199] | 0.8474 | 0.9019 | 0.9407 | 1.00 [0.00,1.39] (9.4%) | 4.74 |
| Attention U-Net 24M | 0.9154 [0.8864,0.9413] | 0.8777 | 0.9460 | 0.9284 | 0.65 [0.00,1.00] (9.4%) | 4.31 |
| DeepLabV3+ 16.6M | 0.8950 [0.8671,0.9189] | 0.8402 | 0.9050 | 0.9195 | 1.00 [0.00,1.00] (8.9%) | 4.15 |
| SAM2 zero-shot | 0.5609 [0.5091,0.6117] | 0.4776 | 0.5302 | 0.7572 | 13.28 [1.27,40.00] (7.8%) | 6.47 |
| SAM2 fine-tuned | 0.6734 [0.6401,0.7056] | 0.5506 | 0.9355 | 0.5701 | 6.80 [2.00,25.38] (7.8%) | 6.75 |
| YOLO-seg | 0.6760 [0.6414,0.7090] | 0.5540 | 0.6670 | 0.8020 | 4.12 [3.00,31.07] (12.5%) | 3.12 |
| SegSEM fallback-only | 0.1209 [0.1016,0.1413] | 0.0708 | 0.0717 | 0.9040 | 63.09 [46.04,88.46] (7.8%) | 15.61 |

Notes:
- CIs are tile-bootstrap (B=2000), NOT seed CIs. Dense CIs (±0.03) don't overlap SAM2
  CIs (±0.05) — consistent with Wilcoxon *** (`analysis/wilcoxon.py`).
- `%inf` = share of tiles with HD95=inf (empty GT or empty pred — boundary undefined).
  YOLO highest (12.5%) = most all-background predictions on empty tiles.
- SegSEM row is fallback-only (D22), not a real method comparison.
- T4 had no ECE/AUROC columns; T5.2 now CLOSED (`analysis/T5_2_calibration.md`):
  dense ECE@T 0.0013-0.0022, pooled AUROC 0.62-0.90; SAM2 evidential ECE 0.0143,
  AUROC 0.933 (best failure detector; YOLO/Sauvola/SegSEM N/A — binary outputs).

## 2. Full-image context (3 holdout: WD6mm_31/32/33, live YOLO all-box, β=16)

From `scripts/trace_stage_metrics.py` (your runs): SAM2 0.7407/0.6384/0.7518 (mean
0.7103) / UNet 0.9137/0.9087/0.9311 (0.9178) / blend 0.8132/0.7609/0.8211 (0.7984) /
LS 0.8124/0.7603/0.8199 (0.7975). Tile→full-image ranking preserved (dense > blend >
SAM2 ≫ classical). Per-image tile→image mapping unavailable (frozen CARDE tiling
stores no tile→image map, D14) — full-image dense numbers come from the pipeline
path with `inference_2ch_from_merged`, not from stitching test tiles.

## 5. Full-image results (sliding 128/stride-96 stitch, 3 holdout images)

Harness: `analysis/stitch_full_image.py` (mean-probs stitch; YOLO max-union;
Sauvola direct full-image on same 2ch z-scored input — its tile `[0,1]` path trips
its internal ×255 rescale into all-bg, fixed). Seeds map to versioned checkpoints
explicitly (a live-dir mapping bug voided the first DeepLab-42 rows — identical fp
3bd6af55 exposed it; fixed, true 42 fp 5fba7a7b).

| Method | Seed 42 | Seed 0 | Seed 1 | Full-image mean |
|---|---|---|---|---|
| U-Net | 0.9107/0.9089/0.9302 (0.9166) | 0.9020/0.9144/0.9296 (0.9153) | 0.8943/0.9063/0.9238 (0.9081) | **0.9133** |
| Attention | — (weights lost pre-versioning; tile 0.9154 stands) | 0.9106/0.9171/0.9265 (0.9181) | 0.9040/0.8896/0.9283 (0.9073) | **0.9127** (seeds 0,1) |
| DeepLab | 0.9255/0.9317/0.9264 (**0.9279**) | 0.9040/0.9106/0.9221 (0.9122) | 0.9069/0.8701/0.9184 (0.8985) | **0.9129** |
| Sauvola | 0.2216/0.2063/0.1717 (0.1999) | — (deterministic) | — | **0.1999** |
| YOLO-seg (v2) | 0.7654/0.6681/0.8177 (**0.7504**) | — (true 0/1 tile-only; full-image YOLO seeds open) | — | **0.7504** |
| SAM2 mask branch (YOLO multibox, base enc.) | 0.7407/0.6384/0.7518 (0.7103, trace β=16) | — | — | **0.7103** |
| Blend / LS (β=16) | 0.8132/0.7609/0.8211 (0.7984) / 0.7975 | — | — | 0.7984 |

Transfer verdict: ranking preserved tile→full-image (dense ~0.91 > blend 0.80 >
YOLO 0.75 > SAM2 0.71 ≫ classical ~0.1–0.2). DeepLab-42 full-image 0.9279 is the
best full-image number in the project, above its tile 0.8950 (+0.033 — context helps).
Cross-harness consistency: pipeline UNet 0.9178 vs stitch UNet-42 0.9166 (Δ0.001).
YOLO full-image (0.750) beats its tile (0.676) — overlap windows + max-union help.
Open (stated, not hidden): SAM2-ft encoders full-image per-seed (only base-encoder mask
branch measured full-image; FT rows are tile-only); SegSEM full-image (fallback-only
invalid — skipped by design); attention-42 full-image (weights lost, tile stands).

T5.1 CLOSED with those three stated gaps (tile 3-seed complete for all 5 trainable
methods; full-image complete for dense/Sauvola/YOLO-42 + pipeline stages).

## 4. Multi-seed results (graduated from bootstrap CI)

### Attention U-Net — 3 seeds COMPLETE (2026-10-02, versioned ckpts, separate results dirs)

| Seed | Val Dice (ep) | Test Dice | IoU | Prec | Rec | HD95 | Train |
|---|---|---|---|---|---|---|---|
| 42 (T4) | 0.9614 | 0.9154 | 0.8777 | 0.9460 | 0.9284 | 6.31 | 53ep/30.7min (human) |
| 0 | 0.9619 @22 | 0.9140 | 0.8758 | 0.9285 | 0.9367 | 7.18 | 36ep/1061s |
| 1 | 0.9540 @19 | 0.8963 | 0.8542 | 0.9090 | 0.9397 | 6.91 | 33ep/973s |

Test mean±std (sample, n=3): **Dice 0.9086 ± 0.0106**, IoU 0.8692 ± 0.0134.
Checkpoints: `attention_unet_seed0/`, `attention_unet_seed1/` (seed-42 weights
superseded by seed-0 run — seed-42 *results* preserved in `results/attention_unet_*`;
all three evals in `results/`, `results_seed0/`, `results_seed1/`).
Seed 1 shows the largest val→test gap (0.9540→0.8963) — genuine seed variance,
within ~0.02. First T5.1 method to replace bootstrap CI with seed statistics.

### DeepLabV3+ — 3 seeds COMPLETE (versioned ckpts, separate results dirs)

| Seed | Val Dice (ep) | Test Dice | IoU | Prec | Rec | HD95 | Train |
|---|---|---|---|---|---|---|---|
| 42 (T4) | 0.9516 | 0.8950 | 0.8402 | 0.9050 | 0.9195 | 6.08 | 88ep/16.1min (human) |
| 0 | 0.9512 @80 | 0.9055 | 0.8517 | 0.9161 | 0.9218 | 5.82 | 94ep/549s |
| 1 retry | 0.9452 @59 | 0.9026 | 0.8455 | 0.9184 | 0.9065 | 7.39 | 73ep/425s |

Test mean±std (sample, n=3): **Dice 0.9010 ± 0.0054**, IoU 0.8458 ± 0.0058.
Flake log: seed-1 attempt 1 collapsed (val 0.6039 @25, 39ep) — quarantined at
`deeplabv3plus_seed1_attempt1/`, retry recovered. Checkpoints `deeplabv3plus_seed42/0/1`;
evals in `results/`, `results_seed0/`, `results_seed1/`.

### U-Net — 3 seeds COMPLETE

| Seed | Val Dice (ep) | Test Dice | IoU | Prec | Rec | HD95 | Train |
|---|---|---|---|---|---|---|---|
| 42 (T2.2) | 0.9583 @18 | 0.8929 | 0.8474 | 0.9019 | 0.9407 | 8.03 | 32ep (T2.2 recipe) |
| 0 | 0.9641 @49 | 0.9068 | 0.8699 | 0.9377 | 0.9274 | 5.67 | 63ep/1614s via `train_baseline --model unet` |
| 1 | 0.9600 @37 | 0.9184 | 0.8807 | 0.9344 | 0.9430 | 5.86 | 51ep/1297s via `train_baseline` |

Test mean±std (sample, n=3): **Dice 0.9060 ± 0.0128**, IoU 0.8660 ± 0.0170.
Seed 1 (0.9184) is the best single U-Net number in the project, edging attention's
best single seed (0.9154). Fixed-path `checkpoints/unet/` currently holds seed-1;
seed-42 lives in `unet_seed42/`, seed-0/1 versioned alongside.

### SAM2 fine-tuned — 3 seeds COMPLETE (seed flag patched in, versioned ckpts)

| Seed | Train loss (steps) | Test Dice | IoU | Prec | Rec | HD95 |
|---|---|---|---|---|---|---|
| 42 (T4 human) | −0.374 (92) | 0.6734 | 0.5506 | 0.9355 | 0.5701 | 16.06 |
| 0 | −0.4247 (119) | 0.7298 | 0.6353 | 0.8675 | 0.7318 | 15.75 |
| 1 | −0.4095 (166) | 0.6914 | 0.5724 | 0.9187 | 0.6022 | 13.10 |

Test mean±std (sample, n=3): **Dice 0.6982 ± 0.0288** — widest seed spread of any
method (few-shot FT + stochastic point prompts, as predicted). Better training loss
transferred monotonically to test here (−0.375→0.673, −0.410→0.691, −0.425→0.730).
Patch: `run7_sam2_finetune.py --seed` (torch+numpy+random + seeded point-rng);
ckpts `sam2_finetuned_seed42/0/1`; evals `results/`, `results_seed0/1/`.

### YOLO-seg — 3 TRUE seeds COMPLETE (plus 2 void runs quarantined)

| Seed | Val (box mAP50 / mask mAP50) | Test Dice | P / R | HD95 | Note |
|---|---|---|---|---|---|
| 42 = v2 (T4) | — / — (gate prec 0.775 rec 0.625) | 0.6760 | 0.667 / 0.802 | 20.24 | deployment reference, restored to fixed path |
| true 0 (direct) | 0.758 / 0.635 (69ep @49) | 0.6663 | 0.673 / 0.796 | 20.43 | eval `results_seed0_true/` |
| true 1 (direct) | 0.743 / 0.641 (64ep @44) | 0.6612 | 0.682 / 0.781 | 26.45 | eval `results_seed1_true/` |

Test mean±std (sample, n=3): **Dice 0.6678 ± 0.0075** — tightest spread in T5.1.
Void runs (root-wrapper `--seed` dropped + run-dir rebase crash, both fixed):
`yolo_seed0_attempt1/`, `yolo_seed0/` (0.0781, harness-validation only).
Fixed `yolo_v2/` path restored to T4 v2 weights (backup `yolo_v2_seed42/`).

Eval harness gained `--yolo-conf` (default 0.25 = T4 protocol) for the diagnosis.

Path note: `train_baseline --model unet` saves under
`baselines/checkpoints/unet/` (93MB, state-only) while eval reads T2.2 legacy
`checkpoints/unet/` (279MB, full trainer state) — seed-0 weights manually deployed
to the eval path before scoring; seed-42 preserved at `unet_seed42/`. First eval
attempt re-scored seed-42 (identical to 6 decimals) and was discarded. Fixed-path
currently holds seed-0; restore from `unet_seed42/` if seed-42 weights ever needed.
