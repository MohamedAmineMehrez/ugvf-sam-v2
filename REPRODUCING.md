# Reproducing UGVF-SEM

Roadmap task **T7.5** — reproducibility package. This file maps every
measured artifact of the paper (tables and figures of
`draft_latex_paper/main_v010.tex`) to the exact command that produced it,
its output file, and the expected headline number. It also documents, in
one place, every known deviation between "what the paper reports" and
"what a fresh run would give today".

**Scope of honesty.** All numbers in the paper are measured outputs of the
scripts below — none are design targets. Where a fresh run would NOT
reproduce a number exactly, that is stated explicitly in
[§7 Deviations](#7-deviations-and-known-gaps) rather than hidden.

Paper numbering used below (verified against the compiled PDF):
**Table 5** tile comparison · **Table 6** seed stability · **Table 7**
full-image stitched · **Table 8** uncertainty quality · **Table 9**
ablations · **Figure 2** failure gallery. Tables 1–4 (limitations,
literature positioning, notation, implementation specs) and Figure 1
(pipeline schematic) are static content with no generating command.

---

## 1. Environment

Recorded environment (the one that produced every number in the paper):

| Component | Value |
|---|---|
| OS | Windows 10/11 (PowerShell) |
| Python | 3.11.5 |
| PyTorch | 2.6.0+cu124 (CUDA 12.4 build) |
| GPU | NVIDIA GeForce RTX 3060 (SM 8.6, 12 GB) |
| Key deps | see `requirements-lock.txt` (222 requirement entries: 221 pinned versions + SAM-2 pinned to a git commit; `pip freeze` of this exact env) |

Setup:

```powershell
cd C:\path\to\ugvf-sam-v2
python -m venv .venv311
.venv311\Scripts\python.exe -m pip install --upgrade pip
.venv311\Scripts\python.exe -m pip install -r requirements-lock.txt
```

The lock file carries `--extra-index-url https://download.pytorch.org/whl/cu124`,
so the `+cu124` torch wheels resolve without a separate pre-install step.
`requirements.txt` lists the same stack as direct pins without the Jupyter/dev
extras, and is what `scripts/setup_environment.sh` installs. All commands below use `.venv311\Scripts\python.exe`.
CPU-only machines can run the dense evals and all analysis scripts; the
SAM2 and YOLO paths need a GPU (SAM2 ViT-H inference is ~2 GB VRAM).

Determinism caveat: on the original machine, tile-level Dice values
reproduced **bit-exact** across reruns (the failure-gallery script asserts
this; see §5). On different GPU hardware, expect aggregate drift of at
most ~±0.002 mean Dice from cuDNN kernel non-determinism.

## 2. Data

The repository ships no data. Two downloaders are provided:

```powershell
.venv311\Scripts\python.exe download_dataset.py     # processed tiles (~3 GB) — used by everything
.venv311\Scripts\python.exe download_rodare.py      # raw SEM images+masks (~1.3 GB) — only to re-tile from scratch
```

- `download_dataset.py` fetches and verifies (MD5) the **processed tile
  dataset** — the frozen CARDE tiling used by every tile-level experiment:
  192 test tiles (15 with empty ground truth), 10 train / 3 test images.
- `download_rodare.py` fetches **Rodare record #4124** (Haupt et al.,
  2025): raw SE2/InLens `.tif` pairs and binary masks. Only needed to
  regenerate the tiling from scratch; the tile split used in the paper is
  the frozen CARDE tiling shipped in the processed dataset.
- Re-tiling from raw data is NOT expected to reproduce the frozen split
  bit-for-bit; use the processed dataset for the paper numbers.

## 3. Third-party weights

```powershell
.venv311\Scripts\python.exe download_models.py
```

Fetches (not re-released by this project, license terms of the original
authors apply):

| File | Role | License |
|---|---|---|
| `models/sam2/sam2.1_hiera_large.pt` (+`.yaml`) | frozen SAM2 encoder | Meta SAM 2 license |
| `models/yolo/yolov8n-seg.pt` | YOLO training init (COCO) | Ultralytics AGPL-3.0 |

## 4. Seed policy

- **Split seed** is 42 and is **hardcoded** in the evaluation paths
  (`scripts/baselines/evaluate_all.py`, `get_tile_loaders`): the model
  seed varies per run, the train/test split never does. This replicates
  how the CARDE reference protocol was evaluated.
- **Training seeds** are 42, 0, 1 for every trainable method. Per-seed
  checkpoints live in versioned directories
  (`experiments/checkpoints/unet_seed{42,0,1}`, etc.) — never in the
  plain deployment paths (see §7.1).
- **Remaining stochasticity**: SAM2 zero-shot prompt sampling (GT-box
  oracle prompts, internal point sampling) and Ultralytics YOLO training
  are not bit-reproducible; their recorded values carry that uncertainty.

**Weight fingerprints** use the definition of
`analysis/eval_calibration_full.py::fingerprint`: SHA-1 over the first
20,000 flattened floating-point parameters of the loaded model, first 8
hex chars. Every load in the paper's analysis scripts prints this
fingerprint.

## 5. Checkpoint manifest

Machine-verified manifest: run `analysis/make_weights_manifest.py`
(read-only, ~1 min, CPU) after retrieving the checkpoints; it writes
`analysis/outputs/weights_manifest.md` and `.json`. It records for every
checkpoint: model fingerprint, whole-file SHA-256, size, which paper
artifact uses it, and a diff against the fingerprint values recorded
during T5.2. **Result on the authors' copy: 8/8 recorded fingerprints
MATCH.**

Key facts (verified by the manifest's plain-vs-seeded dedupe):

| Plain path | Actual contents |
|---|---|
| `experiments/checkpoints/unet/best_model.pt` | seed-1 weights (= `unet_seed1`) |
| `experiments/baselines/checkpoints/attention_unet/best_model.pt` | seed-1 weights |
| `experiments/baselines/checkpoints/deeplabv3plus/best_model.pt` | seed-1 weights |
| `experiments/baselines/checkpoints/sam2_finetuned/best_model.pt` | the original 92-step human-run checkpoint — **not** any of the retrained seed dirs |

Total trainable-weight footprint ≈ 1.7 GB (incl. the 898 MB full-SAM2
fine-tuned states). Public release of these weights is a pending human
step (Rodare/Zenodo deposit, mirroring the dataset's record #4124); the
manifest described above is the upload inventory. The third-party base
weights of §3 are excluded from the release.

## 6. Commands per artifact

All commands run from the repository root with
`.venv311\Scripts\python.exe` (written as `py` below for brevity).
Runtime estimates on the RTX 3060 are in parentheses.

### Table 5 — tile-level comparison (192 test tiles, seed-42 checkpoints)

```powershell
py scripts\baselines\evaluate_all.py --baseline sauvola        --data-root data   # seconds
py scripts\baselines\evaluate_all.py --baseline unet           --data-root data   # ~2 min
py scripts\baselines\evaluate_all.py --baseline attention_unet --data-root data   # ~3 min
py scripts\baselines\evaluate_all.py --baseline deeplabv3plus  --data-root data   # ~3 min
py scripts\baselines\evaluate_all.py --baseline sam2_zero_shot --data-root data   # ~15 min (GPU)
py scripts\baselines\evaluate_all.py --baseline sam2_finetuned --data-root data   # ~20 min (GPU)
py scripts\baselines\evaluate_all.py --baseline yolo_seg       --data-root data   # ~10 min (GPU)
py scripts\baselines\evaluate_all.py --baseline segsem_repro   --data-root data   # ~2 min
# or all eight in one sweep (~1–2 h):  py scripts\baselines\evaluate_all.py --data-root data
```

Output: `experiments/baselines/results/<baseline>_per_tile.csv` +
`<baseline>_summary.json` (these generated files are the paper's artifact
of record — see §7.1 before regenerating).

Expected mean / median Dice (from the recorded summaries):

| Row | mean | median |
|---|---|---|
| Sauvola | 0.188 | 0.100 |
| U-Net (23.2M) | 0.893 | 0.959 |
| Attention U-Net | 0.915 | 0.967 |
| DeepLabV3+ | 0.895 | 0.947 |
| SAM2 zero-shot | 0.561 | 0.701 |
| SAM2 fine-tuned | 0.673 | 0.722 |
| YOLO-seg (v2) | 0.676 | 0.729 |
| SegSEM-repro (fallback-only, invalid — §7.4) | 0.121 | 0.053 |

Dice 95% CIs (tile-bootstrap, B=2000) are added by:

```powershell
py analysis\t5_1_bootstrap.py        # → analysis/outputs/t5_1_core_metrics.json (~1 min)
```

### Table 6 — seed stability (train seeds 42/0/1)

```powershell
py analysis\eval_calibration_seeds.py --seeds 42,0,1 --num-tiles 192   # ~10 min (GPU)
```

Expected mean test Dice ± std over seeds: U-Net 0.906±0.013 (seeds
0.9068/0.9184/0.8929 per-tile means), Attention U-Net 0.905±0.009 (two
seeds only — §7.2), DeepLabV3+ 0.901±0.004, SAM2-ft 0.698±0.029,
YOLO 0.668±0.008. Canonical record: `analysis/T5_1_core_metrics.md`.

### Table 7 — full-image stitched Dice (window 128, stride 96)

```powershell
py analysis\stitch_full_image.py --device cuda --seeds 42  --limit 3    # ~20 min (GPU)
py analysis\stitch_full_image.py --device cuda --seeds 0,1 --limit 3
```

Output: `analysis/outputs/stitch_full_image.json`. Expected: DeepLabV3+
seed-42 0.9255 / 0.9317 / 0.9264 on WD6mm_31/32/33 (mean 0.9279 ≈ the
paper's "up to 0.928"); U-Net direct 0.9133; Attention 0.9127 (seeds 0,1);
YOLO 0.7504; SAM2 mask union 0.7103; soft blend 0.7984 (recorded values,
`analysis/PROJECT_SYNTHESIS_UP_TO_T6.md` §2.3). Three cells are open —
§7.8.

### Table 8 — uncertainty quality (ECE / AUROC)

```powershell
py analysis\eval_calibration_full.py --device cuda    # ~15 min (GPU)
```

Output: `analysis/outputs/t5_2_calibration.json`. Expected (pooled over
192 test tiles; temperature fitted on the val split only): dense branches
ECE@T 0.0013–0.0022 but softmax-based failure detection is weak
(AUROC 0.62 U-Net / 0.66 Attention / 0.90 DeepLab); the SAM2 evidential
head (v2) reaches **AUROC 0.933** (0.9329) with **ECE 0.014** (0.0143,
raw) at Dice 0.743 — the paper's headline UQ numbers. Binary-output
methods (YOLO, Sauvola, SegSEM, SAM2 mask branch) are N/A by construction.

### Table 9 — ablations

```powershell
# (b) soft vs hard routing, (d) level-set, (e) λ3 sensitivity — paired on 3 holdout images (~1 h GPU)
py analysis\ablation_t6_be.py --device cuda          # smoke: add --limit 1
# (a) cascade tracer (per-stage live metrics, 3 images)
py scripts\trace_stage_metrics.py --device cuda
# (f) physics-based (KO) augmentation — budgets 3/5/10 images, OFF vs AUG
py scripts\ablations\t3_4_physics_aug.py --arm all   # individual arms: --arm b3_off / b3_aug / b3_augpde / b5_* / b10_*
# (g) curriculum + memory bank
py scripts\ablations\t3_3_curriculum_ablation.py     # defaults: 8 epochs, seed 42
# (h) PDE-residual term — b3_augpde arm vs non-PDE arms (masks identical)
```

Outputs: `analysis/outputs/t6_be_ablation.json`,
`analysis/outputs/t5_1_core_metrics.json` (full-image), T3.4/T3.3 run
dirs. Expected: (a) U-Net bypass 0.9178 recorded / 0.9101 paired vs
cascade 0.7898/0.8182; (b) soft 0.8182 beats every hard threshold
(−0.008/−0.014/−0.023/−0.032 at τ=0/0.1/0.3/0.5); (d) level-set
Dice-neutral (±0.003); (e) λ3 inert at 0.1, +0.003 at λ3=10; (f)
augmentation **hurts** (best-val Dice cost 0.010/0.013/0.010 favouring
OFF at 3/5/10 images); (g) marginal, test medians favour OFF (0.971 vs
0.966); (h) PDE-residual +0.000. Canonical record:
`analysis/T6_ablations.md`.

### §3.5 stability results (T2.4) and C0

```powershell
py scripts\validate_levelset.py                      # ~2 min (CPU) — 200-case stress test + 12 unit tests
py scripts\compute_c0.py --data-root data --update-yaml   # tile-fitted C0
```

Expected: 200/200 energy descent, 0 NaN/Inf, ~62 ms/case, 12/12 tests;
`C0 = 1.5454` written to `config/level_set_params.yaml`. Deviation on
Δt: §7.5.

### §5.2 protocol-matched reproduction (median 0.959 vs CARDE ≈0.98)

The same U-Net seed-42 evaluation above gives the per-tile median 0.959;
the training-side anchors (best val Dice 0.958 at epoch 18, ECE 0.004)
are recorded in `analysis/T5_1_core_metrics.md`.

### YOLO-v2 gate (Table 5 row + cascade stage)

Trained via `train.py --stage yolo` (Ultralytics, 100 epochs, batch 4,
seed 42); gated and promoted per the two-sided acceptance gate. Gate
record (internal T3.2 diagnostics, retained by the authors): tiled
detection 10/10, precision median 0.775, recall median 0.625 at conf 0.25
(probe: `scripts/qa/measure_yolo_detection_rate.py`). YOLO training is
not bit-reproducible (Ultralytics internals); the promoted checkpoint is
the artifact of record.

### Figure 2 — failure gallery

```powershell
py analysis\t7_4_failure_gallery.py                  # ~1 min (GPU)
```

Output: `experiments/figures/failure_gallery.png` +
`analysis/outputs/t7_4_failure_gallery.json`. Tiles 104/95/123/2/182/172
(worst-Dice selection, no cherry-picking). The script **asserts** that
the seed-42 U-Net Dice values reproduce
`experiments/baselines/results/unet_per_tile.csv` bit-exact — run it as a
regression check for checkpoint provenance. Expected U localisation:
missed tiny carbides light up (U-on-GT 0.567/0.659/0.453 vs off-GT
0.042/0.121/0.033); tile 104 honestly does NOT localise (0.224 vs 0.223).

### Qualitative overlays (archive, not in the paper)

```powershell
py scripts\baselines\dump_qualitative.py --tile-ids "104,95,123,2,182,172" --baselines unet,attention_unet,deeplabv3plus,sauvola,segsem_repro
py scripts\baselines\dump_qualitative.py --tile-ids "104,95,123,2,182,172" --baselines sam2_zero_shot,sam2_finetuned,yolo_seg --include-heavy
```

Expected: 48 overlays in `experiments/baselines/qualitative/`.

### Significance tests (§6 text)

```powershell
py analysis\wilcoxon.py                              # ~10 s (CPU)
```

Output: `analysis/outputs/t5_3_wilcoxon.json`. Expected: Wilcoxon
signed-rank (two-sided, zero-diffs dropped, Holm-Bonferroni over 28
pairs) on the per-tile Dice csvs → 26/28 pairs significant at p<0.001
(the two exceptions are the SegSEM-invalid and the YOLO-vs-SAM2-ft tie,
consistent with the paper's honesty ledger).

## 7. Deviations and known gaps

Stated openly — each is either a documented limitation in the paper or a
provenance note for regenerators:

1. **`evaluate_all.py` checkpoint paths are fixed, not seeded.** Its
   `ckpt_map` points at the plain deployment paths, which today hold
   **seed-1** weights (verified by the manifest dedupe). The per-tile CSVs
   behind Table 5 were produced with **seed-42** weights and are
   bit-exact against the versioned seed-42 checkpoints (verified 6/6 by
   the gallery assert for U-Net). To regenerate Table 5 exactly, swap the
   three `ckpt_map` entries to
   `experiments/checkpoints/unet_seed42/best_model.pt` and
   `experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt`
   — **except Attention U-Net**, see next item. Otherwise treat the
   recorded CSVs as the artifact of record.
2. **Attention U-Net seed-42 weights are lost** (pre-versioning; recorded
   in `analysis/T5_1_core_metrics.md`). Its Table 5 row (mean 0.9154) and
   per-tile CSV are the only surviving artifacts of that checkpoint; a
   fresh run from the plain path yields seed-1 (0.8963). The paper states
   this in the Table 6 caption context and the failure-gallery caption.
3. **`sam2_finetuned/best_model.pt` is not a seed-42 checkpoint.** It is
   the original 92-step human-run fine-tune (Table 5 row: 0.673/0.722);
   the `sam2_finetuned_seed{42,0,1}` directories are the retrained
   uniform-protocol runs used for the seed table (0.698±0.029).
   Additionally `sam2_finetuned_summary.json` is empty — regenerate the
   summary from the intact per-tile CSV if needed.
4. **SegSEM-repro is fallback-only.** Its Table 5 row (0.121/0.053) is
   the honest metric of the fallback path; the mask branch is invalid
   (documented in the paper and the honesty ledger). The row is kept and
   flagged, not hidden.
5. **T2.4 stability harness Δt = 0.01 vs deployed Δt = 0.1.** The 200-case
   stress test ran the conservative harness step (CFL margin 125×); the
   deployed configuration (0.1, margin 6.25×) is separately verified —
   both descent-clean. Stated in §3.5.
6. **Per-tile CSVs are a single seed (42).** The seed table (Table 6)
   comes from separate per-seed evaluations (T5.1), not from these CSVs.
7. **Config drift note:** `config/level_set_params.yaml` records
   `T_max: 50`, but the deployed harness overrides to `T_max = 10`
   (ablation protocol and §3.5 use 10). The yaml value is legacy.
8. **Three Table 7 cells are open** (stated in the paper): per-seed
   full-image for fine-tuned SAM2, Attention U-Net seed 42, and the
   invalid fallback-only SegSEM. None affect the tile-level conclusions.
9. **SAM2 zero-shot is stochastic** (oracle GT-box prompts with internal
   point sampling): expect small run-to-run variation (±0.005 mean Dice);
   YOLO training (Ultralytics) likewise is not bit-reproducible.
10. **Windows console encoding:** scripts print Unicode box characters;
    if the console is cp1252, use
    `python -X utf8 ...` or set `PYTHONUTF8=1`.

## 8. Training from scratch

Full pipeline, in dependency order (each stage has per-seed output dirs;
use `--seed S` and the matching save-dir so the versioned-checkpoint
policy of §4 holds):

```powershell
# Stage 1 — YOLO-seg (v2 protocol; not bit-reproducible, see §7.9)
py train.py --stage yolo --seed 42

# Stage 3 — U-Net (per-seed, versioned dirs)
py train.py --stage unet --seed 42 --unet-save-dir experiments/checkpoints/unet_seed42
py train.py --stage unet --seed 0  --unet-save-dir experiments/checkpoints/unet_seed0
py train.py --stage unet --seed 1  --unet-save-dir experiments/checkpoints/unet_seed1

# Baselines (per-seed, versioned dirs)
py scripts\baselines\train_baseline.py --model deeplabv3plus --seed 42 --save-dir experiments/baselines/checkpoints/deeplabv3plus_seed42
py scripts\baselines\train_baseline.py --model attention_unet --seed 0  --save-dir experiments/baselines/checkpoints/attention_unet_seed0

# SAM2 fine-tune (SegSEM protocol; run7 = human-run reference, seed dirs = retrained)
py scripts\baselines\run7_sam2_finetune.py

# Evidential head (v2 protocol: 369k params on frozen SAM2; tile-val 0.8829@50)
py train_evid.py --mode train
```

Training-level details (epochs, lr, early stopping, hardware) are pinned
in Table 4 of the paper and `config/training_config.yaml`. The evidential
v2 protocol is recorded in `analysis/T5_2_calibration.md`;
retrain is not bit-reproducible (point-sampling), the head checkpoint is
the artifact of record. Full pipeline stage (`train.py --stage pipeline`)
assembles YOLO→SAM2→U-Net with the deployed routing; the cascade's
measured position vs the U-Net bypass is in Table 9(a) — the bypass is
the deployment path.

## 9. What "reproduced" means — verification checklist

1. Run `analysis/make_weights_manifest.py` → all fingerprints **MATCH**
   the recorded T5.2 values (8/8).
2. Run the gallery script → its built-in assert passes (seed-42 U-Net
   dices == regenerated per-tile CSV, bit-exact).
3. Re-run Table 5 rows (with the §7.1 checkpoint note respected) → means
   within ±0.005 of the recorded summaries on the same hardware
   (±0.01 cross-hardware).
4. Re-run Table 8 → AUROC 0.933 / ECE 0.014 for the evidential head;
   dense AUROCs 0.62/0.66/0.90.
5. Re-run `scripts/validate_levelset.py` → 200/200 descent, 12/12 tests.
6. Re-run `analysis/wilcoxon.py` → 26/28 pairs p<0.001 (Holm).

Any check failing beyond the stated tolerances is a bug or a
provenance break — treat it as such rather than adjusting the paper.

---

*Package contents:* `REPRODUCING.md` (this file),
`requirements-lock.txt`, `analysis/make_weights_manifest.py` (regenerates
the fingerprint manifest from the deposited checkpoints). The
released-weights upload (Rodare/Zenodo) and the final repository archival
are human steps; the §5 manifest is the upload inventory.
