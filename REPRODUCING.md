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

## 0. One-shot reproduction (start here)

Everything below is scripted end-to-end in a single entry point:

```powershell
.venv311\Scripts\python.exe reproduce_all.py --plan        # list steps + time estimate
.venv311\Scripts\python.exe reproduce_all.py --preflight   # env / data / weights readiness
.venv311\Scripts\python.exe reproduce_all.py --verify-only # validate the verifiers, run nothing
.venv311\Scripts\python.exe reproduce_all.py --cpu-only    # cheap CPU checks only (~10 min)
.venv311\Scripts\python.exe reproduce_all.py               # all reproducible tables (~6-7 h GPU)
.venv311\Scripts\python.exe reproduce_all.py --with-heavy  # + Table 9(f) 7 trainings (~6 h more)
.venv311\Scripts\python.exe reproduce_all.py --with-training
```

It runs the steps in dependency order (unit tests → C0 → level-set stress
test → weights manifest → Tables 5/6/7/8 → ablations → Figure 2), then
compares every regenerated value with the recorded one and prints a
report with a **PASS/WARN/FAIL** verdict per table plus a **honesty
ledger** for the paper's negative results. Outputs:

```
experiments/reproduce/<timestamp>/logs/<step>.log        full stdout of each step
experiments/reproduce/<timestamp>/artifacts/<step>/...   copies of the regenerated JSON/CSV/PNG
experiments/reproduce/<timestamp>/summary.md             human-readable report
experiments/reproduce/<timestamp>/summary.json           machine-readable report
```

Honesty rules baked into the driver:

- A step whose inputs are missing is **skipped with the reason**, never
  silently run on a substitute checkpoint.
- Values that cannot be regenerated are labelled: Attention U-Net seed 42
  (weights lost, §7.2), SAM2-ft seed 42 (original 92-step run, §7.3),
  the three open Table 7 cells (§7.8).
- The recorded artifacts are snapshotted to `before/` before a step
  overwrites them, so nothing is lost even if a rerun drifts.
- Falling back to recorded artifacts is reported as **WARN**, never as
  **PASS**: only a value produced in this run counts as reproduced.
- `--device cpu`/`--cpu-only` restricts to the CPU-safe subset (§1 note).
- `--verify-only` runs every verifier without executing anything, to check
  the checks themselves (all results become WARN by construction).

`--only table5,table6 --skip table9g` runs a subset; step keys are printed
by `--plan`. Use `--quiet` for CI logs and `--keep-going` to continue past
a critical failure (the weights-manifest gate stops the run by default).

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

The repository ships no data. The supported chain is download → preprocess:

```powershell
.venv311\Scripts\python.exe download_rodare.py   # Rodare #4124 -> data/raw/ (~1.3 GB)
.venv311\Scripts\python.exe preprocess.py        # data/raw/ -> data/cloud/{preprocessed,processed_tiles}
```

- `download_rodare.py` fetches **Rodare record #4124** (Haupt et al., 2025):
  SE2/InLens `.tif` pairs and binary masks. CLI: `--dest`, `--zip-dir`,
  `--skip-download`, `--verify-only`, `--force`; resumable.
- `preprocess.py` merges SE2+InLens, strips the SEM metadata bar, routes
  JFL → train and ANP-10 → hold-out, and writes the 128×128 tiles
  (`TILE_SIZE=128`, `TILE_OVERLAP=0`). This is the tiling behind the paper's
  192 test tiles: 1920 tiles total (1536 train / 192 val / 192 test), 15 of the
  test tiles with empty ground truth.
- `download_dataset.py` is a **legacy duplicate** of the same Rodare fetch with
  no CLI flags; it extracts into `data/` rather than `data/raw/`, so
  `preprocess.py` cannot find its raw images. Kept for archive compatibility —
  use `download_rodare.py`.
- `data/yolo_dataset/` is not downloaded; `prepare_yolo_dataset()`
  (`src/stage1_yolo/train.py`) builds it from `data/cloud/processed_tiles/`.
- **Not verified from a fresh download:** the raw → tile chain above has not
  been exercised end-to-end from a clean clone by the authors. The frozen split
  behind every paper number is the one described in §4; if you re-tile, expect
  the split to differ and treat the numbers as approximate.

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

**Consequence for a fresh clone:** until that deposit exists, every GPU step is
skipped and the manifest step reports `MISSING` rows rather than passing
vacuously. The supported from-scratch route is `--with-training` (§8), which
retrains the checkpoints locally; expect on the order of a day of GPU time and
judge it with the §9 tolerances, not exact equality.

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

The paper's seed table is built from three *separately evaluated*
checkpoints per method (one per training seed) — the loader split stays
42 for everyone (§4). Seed 42 is the Table 5 run above; seeds 0 and 1 are
two extra sweeps into their own output directories:

```powershell
# seed 0 and seed 1 (same loader seed 42, model seed varies)
py scripts\baselines\evaluate_all.py --seed 0 --data-root data --baselines unet,attention_unet,deeplabv3plus,sam2_finetuned,yolo_seg
py scripts\baselines\evaluate_all.py --seed 1 --data-root data --baselines unet,attention_unet,deeplabv3plus,sam2_finetuned,yolo_seg
```

`--seed S` resolves the versioned checkpoints in `SEED_CKPTS`
(`evaluate_all.py`) and writes to `experiments/baselines/results_seed<S>/`.
It is the supported way to reproduce Table 5 *and* Table 6; the legacy
fixed deployment paths are used when `--seed` is omitted.

Expected mean test Dice ± std (sample std over seeds): U-Net
0.9061 ± 0.0128 (0.8929/0.9068/0.9184), Attention U-Net 0.9051 (seeds 0,1
only — §7.2; the paper prints ±0.009 = population std), DeepLabV3+
0.9010 ± 0.0054, SAM2-ft 0.6982 ± 0.0288, YOLO 0.6678 ± 0.0075. Canonical
record: `analysis/T5_1_core_metrics.md`. Note `analysis/eval_calibration_seeds.py`
is a one-checkpoint stopgap (it varies only the loader seed) and does **not**
produce this table.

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
# (b) soft vs hard routing, (d) level-set, (e) λ3 sensitivity — paired on 3 holdout images (~45 min GPU)
py analysis\ablation_t6_be.py --device cuda          # smoke: add --limit 1
# (a) cascade tracer (per-stage live metrics, 3 images) — --beta 16 is REQUIRED
#     (the script default is 1.0 and does not match the paper)
py scripts\trace_stage_metrics.py --device cuda --beta 16 --limit 3
# (f) physics-based (KO) augmentation — budgets 3/5/10 images, OFF vs AUG, plus PDE arms
py scripts\ablations\t3_4_physics_aug.py --arm all   # 7 trainings, ~6 h GPU
py scripts\ablations\t3_4_physics_aug.py --assemble  # writes SUMMARY.md + levelset_eval.json
#   individual arms: --arm b3_off / b3_aug / b3_augpde / b5_* / b10_*
# (g) curriculum + memory bank — FULL-SCALE run (not the 8-epoch dry run)
py scripts\ablations\compute_train_tile_uncertainties.py   # caches tile_uncertainties.npz (no-op if present)
py scripts\ablations\t3_3_curriculum_fullscale.py          # two 23M U-Nets, ~1.7 h GPU
# (h) PDE-residual term — b3_augpde arm vs non-PDE arms (masks identical)
```

Outputs: `analysis/outputs/t6_be_ablation.json`,
`experiments/results/T3.2_baseline_diagnostics.json`,
`experiments/ablations/t3_4_physics_aug/` (`arm_*_result.json`,
`levelset_eval.json`, `SUMMARY.md`),
`experiments/ablations/t3_3_curriculum_fullscale/` (arm JSONs + `SUMMARY.md`),
and `analysis/outputs/t5_1_core_metrics.json` (full-image). Expected: (a) U-Net bypass 0.9178 recorded / 0.9101 paired vs
cascade 0.7898/0.8182; (b) soft 0.8182 beats every hard threshold
(−0.008/−0.014/−0.023/−0.032 at τ=0/0.1/0.3/0.5); (d) level-set
Dice-neutral (±0.003); (e) λ3 inert at 0.1, +0.003 at λ3=10; (f)
augmentation **hurts** (best-val Dice cost 0.010/0.013/0.010 favouring
OFF at 3/5/10 images); (g) marginal, best-val 0.9597 (OFF) vs 0.9602 (ON),
final 0.9433 vs 0.9567, test medians 0.9710 vs 0.9660 favour OFF; (h)
PDE-residual +0.000 (identical masks at both λ probes). The 8-epoch
lightweight dry run (`t3_3_curriculum_ablation.py`: OFF 0.7464 vs ON
0.4734) is **superseded** and must not be cited as Table 9(g). Canonical
record: `analysis/T6_ablations.md`.

### §3.5 stability results (T2.4) and C0

```powershell
py scripts\validate_levelset.py                      # ~2 min (CPU) — 200-case stress test
py scripts\compute_c0.py --data-root data --update-yaml   # tile-fitted C0
```

Expected: 200/200 energy descent, 0 NaN/Inf, ~62 ms/case. The code-level
unit tests live in `tests/` (`pytest -q tests/`: 129 test functions,
132 pytest cases).
`C0 = 1.5454` (written to `config/level_set_params.yaml` only with
`--update-yaml`; `reproduce_all.py` runs without it and compares the value).
Deviation on Δt: §7.5.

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
pairs) on the per-tile Dice CSVs → 26/28 pairs significant at p<0.001.
The two exceptions are both SAM2-vs-YOLO: SAM2-ft vs YOLO is the paper's
statistical tie (p≈0.95), and SAM2 zero-shot vs YOLO only reaches
p≈0.011 (Holm). The SegSEM-invalid row vs Sauvola *is* significant —
it is flagged as an invalid-method row in the paper, not as a tie.

## 7. Deviations and known gaps

Stated openly — each is either a documented limitation in the paper or a
provenance note for regenerators:

1. **`evaluate_all.py` checkpoint paths are fixed by default, not seeded.**
   Without `--seed`, its `ckpt_map` points at the plain deployment paths,
   which today hold **seed-1** weights (verified by the manifest dedupe).
   Pass `--seed 42` (supported since the one-shot driver) to evaluate the
   versioned seed-42 checkpoints directly; that is how Table 5 is
   regenerated without editing code. The per-tile CSVs behind the paper's
   Table 5 were produced with **seed-42** weights and are bit-exact
   against the versioned seed-42 checkpoints (verified 6/6 by the gallery
   assert for U-Net) — **except Attention U-Net**, see next item.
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
11. **Bilevel routing selection is not identifiable at this data scale.**
    The β grid (0.5/1.0/2.0) spans only 0.005–0.007 val Dice, below the
    GPU run-to-run drift (~1e-3 in isolation, >6e-3 under full-suite
    load), so the argmax can move across the whole grid between runs or
    seeds (observed: β=0.5 and β=2.0 for the same seed in two runs).
    `tests/test_bilevel.py` therefore asserts what holds — same-seed
    per-candidate agreement within 2e-2, argmax consistency, and a flat
    landscape — rather than cross-run selection agreement. This is why
    the paper reports the bilevel search as non-promotable instead of
    claiming a stable optimum.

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

0. Run `reproduce_all.py` (no flags) — it executes items 1–6 below in
   order, prints PASS/WARN/FAIL per table, and writes
   `experiments/reproduce/<timestamp>/summary.md`. The individual checks
   remain valid on their own:
1. Run `analysis/make_weights_manifest.py` → all fingerprints **MATCH**
   the recorded T5.2 values (8/8).
2. Run the gallery script → its built-in assert passes (seed-42 U-Net
   dices == regenerated per-tile CSV, bit-exact).
3. Re-run Table 5 rows (with the §7.1 checkpoint note respected) → means
   within ±0.005 of the recorded summaries on the same hardware
   (±0.01 cross-hardware).
4. Re-run Table 8 → AUROC 0.933 / ECE 0.014 for the evidential head;
   dense AUROCs 0.62/0.66/0.90.
5. Re-run `scripts/validate_levelset.py` → 200/200 descent, 0 NaN/Inf
   (`pytest -q tests/` covers the code-level units).
6. Re-run `analysis/wilcoxon.py` → 26/28 pairs p<0.001 (Holm).

Any check failing beyond the stated tolerances is a bug or a
provenance break — treat it as such rather than adjusting the paper.

---

*Package contents:* `REPRODUCING.md` (this file),
`requirements-lock.txt`, `analysis/make_weights_manifest.py` (regenerates
the fingerprint manifest from the deposited checkpoints). The
released-weights upload (Rodare/Zenodo) and the final repository archival
are human steps; the §5 manifest is the upload inventory.
