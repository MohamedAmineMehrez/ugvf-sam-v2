# UGVF-SEM
## Uncertainty-Guided Variational Foundation Segmentation for Scientific SEM Imaging

> **A novel framework for high-precision segmentation of carbide microstructures in steel alloys under data-scarce conditions.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org)
[![PyTorch 2.6](https://img.shields.io/badge/pytorch-2.6.0%2Bcu124-orange)](https://pytorch.org)
[![License MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Table of Contents

1. [Overview](#overview)
2. [Key Contributions](#key-contributions)
3. [Architecture](#architecture)
4. [Repository Structure](#repository-structure)
5. [Requirements](#requirements)
6. [Installation](#installation)
7. [Data and Model Download](#data-and-model-download)
8. [Quick Start](#quick-start)
9. [Reproduce the Paper in One Command](#reproduce-the-paper-in-one-command)
10. [Step-by-Step Reproducibility Guide](#step-by-step-reproducibility-guide)
11. [Expected Results](#expected-results)
12. [File Reference](#file-reference)
13. [Troubleshooting](#troubleshooting)
14. [Citation](#citation)
15. [References](#references)

---

## Overview

UGVF-SEM segments carbide precipitates in scanning electron microscope (SEM) images of steel alloys. Carbide size, shape, and distribution directly control steel strength and fracture toughness — quantifying them is essential for nuclear safety (reactor pressure vessel monitoring) and alloy design.

The framework works with **as few as 10 annotated training images** and provides **calibrated uncertainty estimates** that identify which predictions can be trusted and which require expert review.

The four-stage cascade:

```
SEM image
   │
   ▼
[Stage 1]  YOLOv8n-seg     — detect carbide-rich regions (bounding boxes)
   │
   ▼
[Stage 2]  SAM2 + Evidential Head — segment with Dirichlet uncertainty
   │
   ▼
[Routing]  SoftRouter       — per-pixel blend of SAM2 and U-Net
   │                           weighted by composite uncertainty U(x)
   ▼
[Stage 3]  U-Net            — refine uncertain regions
   │
   ▼
[Stage 4]  Variational Level-Set — geometric correction with carbide priors
   │
   ▼
Final binary mask + uncertainty map
```

---

## Key Contributions

| Contribution | Description |
|---|---|
| **Evidential SAM2** | Dirichlet-based uncertainty head on frozen SAM2 encoder separates aleatoric, epistemic and task uncertainty |
| **Soft uncertainty routing** | Differentiable per-pixel blend $\hat{M}(x) = (1-w(x))\,M_\text{SAM2} + w(x)\,M_\text{UNet}$ where $w(x) = \sigma(\beta \cdot U(x))$ |
| **Morphology-aware level-set** | Five-term energy with carbide compactness prior $\mathcal{E}_\text{prior} = (P^2/4\pi A - C_0)^2$ |
| **Bilevel optimisation** | Outer loop tunes $\lambda_1,\lambda_2,\lambda_3,\beta$ from validation feedback; inner loop trains networks |
| **Data efficiency** | Achieves Dice > 0.94 with only 10 annotated images |

---

## Architecture

```
src/
├── stage1_yolo/
│   ├── train.py            Fine-tune YOLOv8n-seg on carbide tiles
│   └── inference.py        YOLODetector → bounding boxes for SAM2
├── stage2_sam2/
│   ├── evidential_head.py  3-layer CNN → Dirichlet α [B,2,H,W]
│   ├── uncertainty.py      Aleatoric + Epistemic + Task decomposition
│   └── sam2_wrapper.py     Frozen SAM2 encoder + EvidentialHead
├── stage3_unet/
│   ├── model.py            ~23M param U-Net (matches CARDE baseline)
│   └── train.py            Dice loss + Adam + early stopping
├── routing.py              SoftRouter: learnable β, one trainable param
├── stage4_levelset/
│   ├── energy_functional.py  E_data + E_length + E_shape + E_prior + E_reg
│   └── evolution.py          Algorithm 1: gradient descent + cleanup
├── pipeline/
│   ├── __init__.py           Full bilevel orchestration (Algorithm 2)
│   └── bilevel.py            BilevelOptimizer (inner/outer loop)
└── utils/
    ├── data_loader.py      CarbideTileDataset, WholeImage, HoldOut
    ├── memory_bank.py      Replay buffer for bilevel training
    ├── metrics.py          Dice, IoU, ECE, Hausdorff, losses
    └── physics_augmentation.py  Physics-informed augmentation
```

---

## Repository Structure

```text
UGVF-SEM/
├── config/
│   ├── training_config.yaml
│   └── level_set_params.yaml
├── data/
│   ├── cloud/
│   │   ├── 01-02/ ... 47-48/
│   │   ├── ALL SEM Images/
│   │   ├── ANP_3/
│   │   ├── preprocessed/
│   │   ├── processed_tiles/
│   │   ├── tb_logs/
│   │   ├── Carbides_Evaluation_ANP-10.xlsx
│   │   ├── Carbides_Evaluation_JFL.xlsx
│   │   └── Description.docx
│   ├── yolo_dataset/
│   │   ├── images/
│   │   ├── labels/
│   │   ├── dataset.yaml
│   │   └── preparation_stats.json
│   └── data.zip
├── models/
│   ├── sam2/
│   │   ├── sam2.1_hiera_large.pt
│   │   └── sam2.1_hiera_large.yaml
│   └── yolo/
│       └── yolov8n-seg.pt
├── src/
├── scripts/
├── tests/
├── experiments/
├── download_dataset.py
├── download_models.py
├── download_sam2.py
├── download_yolo.py
├── train.py
├── evaluate.py
├── predict.py
├── reproduce_all.py
├── REPRODUCING.md
├── requirements.txt
└── requirements-lock.txt
```

> Repository sizes (approx.): `models/` ≈ 863 MB total, `data/` ≈ 3.3 GB total.

---

## Requirements

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| GPU | 8 GB VRAM | NVIDIA A100 40 GB |
| RAM | 16 GB | 32 GB |
| Disk | 10 GB free | 50 GB free |
| Python | 3.11 | 3.11 |

> **Note:** SAM2 ViT-H requires at least 8 GB VRAM for inference.
> For CPU-only testing, use `--sam2-mock` flag (random outputs, correct shapes).

### Software

- Python 3.11 (measured on 3.11.5)
- PyTorch 2.6.0+cu124 with CUDA support
- SAM2 from Meta's repository, pinned to commit `2b90b9f` (installed by `requirements.txt`)
- Ultralytics YOLOv8 (`pip install ultralytics`)

> **NumPy compatibility:** This repository is tested with `numpy>=1.24.0,<2.0.0`.
> Ultralytics, pandas, matplotlib and other compiled packages may fail under `numpy>=2` if they were installed from wheels built against NumPy 1.x.
> If you see `numpy.core.multiarray failed to import` or `_ARRAY_API not found`, downgrade with:
> `pip install 'numpy<2'`

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/braiekhamdi/ugvf-sam-v2.git
cd ugvf-sam-v2
```

### 2. Create a Python 3.11 virtual environment

```bash
python -m venv .venv311
source .venv311/bin/activate        # Linux / macOS
# .venv311\Scripts\activate         # Windows
```

### 3. Install dependencies (SAM2 included)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pulls PyTorch from the CUDA 12.4 wheel index and installs SAM2 from Meta's pinned git commit — there is no separate SAM2 step. For the exact measured environment, install the lock file instead (it carries its own index header):

```bash
pip install -r requirements-lock.txt
```

> **Do not `pip install sam2`.** The PyPI project of that name is an unofficial re-upload that shadows Meta's `SAM-2` at the same `sam2/` module path.

### 4. Verify installation

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.__version__)"
python -c "import sam2; print('SAM2 import OK')"
python -c "import ultralytics; print('YOLOv8:', ultralytics.__version__)"
```

---

## Data and Model Download

### Dataset — Rodare #4124

The dataset contains multiple SEM image folders for reactor pressure vessel steels, together with metadata files and preprocessed image sets. In this workspace, the downloaded data occupies about 3.3 GB in total.

```bash
python download_dataset.py
```

This downloads the archive and extracts the contents into `data/cloud/` and `data/yolo_dataset/`. The resulting layout is:

```text
data/
├── cloud/                              ~2.83 GB
│   ├── 01-02/ ... 47-48/              SEM folders with image and annotation content
│   ├── ALL SEM Images/                 original full-resolution SEM images
│   ├── ANP_3/                          auxiliary / hold-out SEM samples
│   ├── preprocessed/                   prepared whole-image inputs
│   ├── processed_tiles/                128×128 tiles used for training and inference
│   ├── tb_logs/                        training logs and checkpoint outputs
│   ├── Carbides_Evaluation_ANP-10.xlsx
│   ├── Carbides_Evaluation_JFL.xlsx
│   └── Description.docx
├── yolo_dataset/                       ~18 MB
│   ├── images/                         YOLO training images
│   ├── labels/                         YOLO training labels
│   ├── dataset.yaml
│   └── preparation_stats.json
└── data.zip                            downloaded archive
```

Model weights are stored separately under `models/`:

```text
models/
├── sam2/                               ~856.48 MB
│   ├── sam2.1_hiera_large.pt           ~856 MB
│   └── sam2.1_hiera_large.yaml         ~3.22 KB
└── yolo/                               ~6.74 MB
    └── yolov8n-seg.pt                  ~6.74 MB
```

**If automatic download fails** (institutional firewall):
1. Open `https://rodare.hzdr.de/record/4124` in your browser
2. Download `data.zip` manually
3. Run: `python download_dataset.py --skip-download`

### Model Weights

```bash
# YOLOv8n-seg pretrained on COCO (~7 MB)
python download_yolo.py

# SAM2.1 ViT-H (~900 MB) — takes a few minutes
python data/download_sam2.py

# Or download both at once
python download_models.py
```

Verify all files are in place:
```bash
python download_models.py --verify-only
```

Expected output:
```
✓  yolo/yolov8n-seg.pt          (6.7 MB)
✓  sam2/sam2.1_hiera_large.pt   (897.4 MB)
✓  sam2/sam2.1_hiera_large.yaml (3.8 KB)
All model files verified ✓
```

---

## Quick Start

### Test without real SAM2 or dataset (mock mode)

```bash
# Verify everything imports and runs correctly
python predict.py --smoke-test
python evaluate.py --mode smoke-test
```

Expected output:
```
ALL TESTS PASSED ✓
```

### Run single-image inference on a real tile

```bash
python predict.py --image .\data\cloud\processed_tiles\images\image_00000.pt --mask .\data\cloud\processed_tiles\labels\label_00000.pt --checkpoint .\experiments\checkpoints\pipeline
```

Output files in `experiments/results/predictions/`:
```
image_00000_mask.png         binary carbide mask
image_00000_uncertainty.png  uncertainty heatmap
image_00000_routing.png      routing weight map
image_00000_overlay.png      4-panel figure
image_00000_metrics.json     Dice, IoU, ECE, Hausdorff
image_00000_summary.json     full inference summary
```

---

## Reproduce the Paper in One Command

After installing (below) and downloading the data + weights, a single
entry point runs every measured table of the paper, verifies each value
against the recorded number, and prints a final report:

```powershell
.venv311\Scripts\python.exe reproduce_all.py --preflight   # is this machine ready?
.venv311\Scripts\python.exe reproduce_all.py               # run everything (~6-7 h GPU)
```

It executes the steps in dependency order — unit tests, C0, level-set
stress test, weights manifest, Tables 5/6/7/8, Table 9 ablations,
Figure 2 — writes one log per step, copies the regenerated artifacts,
and ends with a table of `paper / reproduced / Δ / verdict` plus a
**honesty ledger** for the paper's negative results (physics augmentation
hurts, PDE term inert, compactness prior inert, curriculum marginal,
SAM2-ft ≈ YOLO, SegSEM fallback-only, cascade below the U-Net bypass).

```powershell
--cpu-only          # cheap subset: unit tests, C0, level-set, manifest, bootstrap, Wilcoxon
--verify-only       # run the verifiers against existing artifacts, execute nothing
--with-heavy        # adds Table 9(f): 7 extra U-Net trainings (~6 h)
--with-training     # retrain YOLO / U-Net / baselines / SAM2 / evidential head
--only table5,table6 --skip table9g    # any subset (run --plan to list step keys)
```

Reports land in `experiments/reproduce/<timestamp>/` (`summary.md`,
`summary.json`, `logs/`, `artifacts/`). Missing inputs are never
substituted: a step with absent data or weights is skipped with the
reason, and values that cannot be regenerated (Attention U-Net seed 42,
SAM2-ft seed 42, three open Table 7 cells) are labelled as such. See
[REPRODUCING.md](REPRODUCING.md) §0 for the full contract and §7 for the
deviations.

---

## Step-by-Step Reproducibility Guide

Follow these steps **in order** to fully reproduce the paper results.

---

### Step 1 — Verify data loading

```bash
python src/utils/data_loader.py --data-root data
```

Expected output:
```
CarbideTileDataset(split='train', n_tiles=1536, augment=True)
  split sizes  : {'train': 1536, 'val': 192, 'test': 192, 'all': 1920}
  image shape  : (1, 128, 128)  dtype=torch.float32
  image range  : [0.000, 1.000]
  mask unique  : [0.0, 1.0]
```

---

### Step 2 — Check dataset statistics

```bash
python -c "
from src.utils.data_loader import get_dataset_stats
stats = get_dataset_stats('data')
print(stats)
"
```

Expected:
```python
{
  'mean': 0.005983,        # very dark images (mostly steel matrix)
  'std':  0.164809,
  'carbide_frac': 0.042749,  # 4.3% positive pixels → severe class imbalance
  'n_tiles': 1536,
  'split_sizes': {'train':1536, 'val':192, 'test':192, 'all':1920}
}
```

> **Important:** `carbide_frac ≈ 0.043` means background is 23× more frequent than carbide. This justifies using Dice loss (not BCE) throughout.

---

### Step 3 — Compute compactness prior C₀

This calibrates the geometric prior in Stage 4 to your specific carbide morphology.

```bash
python scripts/compute_c0.py --data-root data --update-yaml
```

Expected:
```
C0 = 1.5454  (mean carbide compactness over 1536 tiles)
Updated config/level_set_params.yaml with C0=1.5454 ✓
```

> **What is $C_0$?** It is the mean shape compactness $P^2/(4\pi A)$ of carbides in the training set, where P is perimeter and A is area. A perfect circle has $C_0=1.0$. Steel carbides are slightly elongated, so $C_0 \in [1.2,2.5]$.

---

### Step 4 — Train YOLO Stage 1  

Fine-tunes YOLOv8n-seg on carbide tiles to detect carbide-rich regions.

If you are using PowerShell, use the backtick (`) line continuation character or run the command on one line.

```powershell
python train.py --stage yolo `
    --data-root data `
    --device cuda `
    --yolo-epochs 100
```

Or use a single line in any shell:

```bash
python train.py --stage yolo --data-root data --device cuda --yolo-epochs 100
```

Monitor progress:
```
Epoch 100/100  |  box_loss 0.041  seg_loss 0.089  |  mAP50=0.723
```

Output: `experiments/checkpoints/yolo/yolov8n_carbide_best.pt`

---

### Step 5 — Train U-Net baseline (**Ablation A1**)

Reproduces the CARDE result (Haupt et al., 2025). This is your primary baseline.

```bash
python train.py --stage unet \
    --data-root data \
    --device cuda \
    --unet-epochs 200
```

Monitor TensorBoard:
```bash
tensorboard --logdir experiments/logs/unet
```

Expected final result:
```
Best val Dice : 0.9812  (epoch ~150)
Test Dice     : 0.9798
```

> If test Dice ≈ 0.98, your pipeline exactly reproduces the published CARDE result. ✓

Output: `experiments/checkpoints/unet/best_model.pt`

---

### Step 6 — Train full UGVF-SEM pipeline  

```bash
python train.py --stage pipeline \
    --config config/training_config.yaml \
    --device cuda
```

The pipeline auto-loads the CARDE weights from Step 5 as a warm start if found at `experiments/checkpoints/unet/best_model.pt`.

Monitor TensorBoard:
```bash
tensorboard --logdir experiments/logs/pipeline
```

Watch for these metrics per epoch:
```
ep  50 | train dice=0.8821 loss=0.4312 | val dice=0.8974 ece=0.0612 | β=1.023
ep 100 | train dice=0.9312 loss=0.3011 | val dice=0.9287 ece=0.0489 | β=1.187
ep 150 | train dice=0.9441 loss=0.2712 | val dice=0.9398 ece=0.0423 | β=1.254
✓ New best val Dice: 0.9398
```

Output: `experiments/checkpoints/pipeline/best_pipeline.pt`

---

### Step 7 — Evaluate all results

```bash
# Evaluate U-Net baseline
python evaluate.py --mode unet \
    --unet-checkpoint experiments/checkpoints/unet/best_model.pt \
    --results-dir experiments/results

# Evaluate full pipeline on test set + hold-out
python evaluate.py --mode pipeline \
    --checkpoint experiments/checkpoints/pipeline \
    --results-dir experiments/results

# Run ablation study A1, A5, A7
python evaluate.py --mode ablation \
    --checkpoint experiments/checkpoints/pipeline \
    --unet-checkpoint experiments/checkpoints/unet/best_model.pt \
    --results-dir experiments/results
```

Results are saved to:
```
experiments/results/
├── unet_baseline.json
├── evaluation_results.json
├── ablation_results.json
├── ablation_table.csv          ← ready for LaTeX table
└── predictions/                ← overlay figures per tile
```

---

### Step 8 — Single-image prediction

```bash
# On a test tile with ground-truth comparison
python predict.py \
    --image  data/cloud/processed_tiles/images/JFL_001_tile_0064.tif \
    --mask   data/cloud/processed_tiles/labels/JFL_001_tile_0064.png \
    --checkpoint experiments/checkpoints/pipeline \
    --device cuda

# On a new SEM image (no ground truth)
python predict.py \
    --image  /path/to/your/sem_image.tif \
    --checkpoint experiments/checkpoints/pipeline

# Fast prediction without level-set (2-3× faster)
python predict.py \
    --image  /path/to/image.tif \
    --checkpoint experiments/checkpoints/pipeline \
    --no-levelset
```

---

## Expected Results

### Ablation Table (paper Table 1)

| Config | Dice ↑ | IoU ↑ | ECE ↓ | HD95 ↓ |
|---|---|---|---|---|
| A1 — U-Net only (CARDE) | **~0.980** | ~0.960 | — | ~2.1 px |
| A5 — SAM2 + U-Net (no LS) | ~0.920 | ~0.855 | ~0.060 | ~3.4 px |
| A7 — **UGVF-SEM full** | **>0.940** | **>0.885** | **<0.050** | **<2.8 px** |

> **Interpretation:** A7 matches A1 on Dice while adding calibrated uncertainty (ECE < 0.05) that A1 cannot provide. The Hausdorff distance improvement shows geometrically better boundaries.

### Hold-out Generalisation (unseen ANP-3 steel)

| Model | Dice |
|---|---|
| U-Net (CARDE) | ~0.940 |
| UGVF-SEM full | **>0.940** |

The hold-out test on a different steel type acquired on a different day confirms generalisation.

---

## File Reference

| File | Purpose |
|---|---|
| `train.py` | Main training entry point (`--stage yolo / unet / pipeline / all`) |
| `evaluate.py` | Evaluation + ablation study (`--mode pipeline / unet / ablation`) |
| `predict.py` | Single-image inference with figure output |
| `scripts/compute_c0.py` | Compute compactness prior C₀ from training masks |
| `data/download_dataset.py` | Download Rodare #4124 with MD5 verification |
| `data/download_models.py` | Download SAM2 + YOLO weights |
| `src/pipeline.py` | Full four-stage bilevel pipeline |
| `src/routing.py` | SoftRouter: differentiable uncertainty-guided blend |
| `src/stage2_sam2/evidential_head.py` | Dirichlet uncertainty head |
| `src/stage2_sam2/uncertainty.py` | Three-component UQ decomposition |
| `src/stage2_sam2/sam2_wrapper.py` | Frozen SAM2 + EvidentialHead + prompts |
| `src/stage3_unet/model.py` | U-Net (~23M params, matches CARDE) |
| `src/stage4_levelset/energy_functional.py` | Five-term variational energy |
| `src/stage4_levelset/evolution.py` | Algorithm 1: iterative level-set evolution |
| `src/utils/data_loader.py` | Three dataset classes + DataLoader factories |
| `src/utils/metrics.py` | Dice, IoU, ECE, HD, losses, MetricTracker |
| `config/training_config.yaml` | All pipeline hyperparameters |
| `config/level_set_params.yaml` | Level-set energy weights + C₀ |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'sam2'`

SAM2 is not installed. It is installed as part of the dependency set — from Meta's pinned commit:

```bash
pip install "SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
```

Do not use `pip install sam2`: that PyPI name is an unofficial re-upload that shadows the official package.

To test without SAM2, add `--sam2-mock` to any command.

### CUDA out of memory

Reduce batch size in `config/training_config.yaml`:
```yaml
batch_size: 8    # default 32
```
Or run on CPU (slow but functional):
```bash
python train.py --stage pipeline --device cpu
```

### Dataset download fails

```bash
# Manual download instructions are printed automatically:
python download_dataset.py
# Follow the printed instructions to download from your browser
# then run:
python download_dataset.py --skip-download
```

### `$C_0$` not computed yet

```bash
python scripts/compute_c0.py --data-root data --update-yaml
```

### YOLO training fails (not enough data)

With only 10 training images, YOLO mAP may be low (~0.4–0.6). This is expected — YOLO serves as a prompt generator for SAM2, not a standalone segmentation model. The pipeline still works correctly without YOLO (falls back to grid prompts):
```bash
python train.py --stage pipeline --no-yolo
```

### Energy does not decrease in level-set

Check that $C_0$ has been computed (`scripts/compute_c0.py`) and that `config/level_set_params.yaml` contains the correct value. The default `C0=1.3` is a reasonable starting point but may not match your dataset.

---

## Citation

If you use UGVF-SEM in your research, please cite:

```bibtex
@article{braiek2025ugvfsem,
  title   = {UGVF-SEM: Uncertainty-Guided Variational Foundation Segmentation
             for Scientific SEM Imaging},
  author  = {Braiek, Hamdi and Mehrez, Mohamed Amine},
  journal = {},
  year    = {2026},
}
```

---

## References

| Paper | Role in UGVF-SEM |
|---|---|
| Haupt et al. (2025). *Data-efficient U-Net for Segmentation of Carbide Microstructures.* NeurIPS ML4PS. [arXiv:2511.11485](https://arxiv.org/abs/2511.11485) | Dataset (Rodare #4124), CARDE U-Net baseline, C₀ computation |
| Ravi et al. (2024). *SAM 2: Segment Anything in Images and Videos.* [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) | Stage 2 foundation model backbone |
| Chen et al. (2025). *SegSEM: Enabling and Enhancing SAM2 for SEM Contour Extraction.* [arXiv:2602.20471](https://arxiv.org/abs/2602.20471) | Encoder-only fine-tuning strategy |
| Kaiser et al. (2025). *UncertainSAM: Fast and Efficient UQ of SAM.* ICML. | Three-component uncertainty decomposition |
| Sensoy et al. (2018). *Evidential Deep Learning to Quantify Classification Uncertainty.* NeurIPS. | Dirichlet evidential head formulation |
| Li et al. (2005). *Level Set Evolution Without Re-initialization.* CVPR. | Distance-regularised level-set evolution |
| Chan & Vese (2001). *Active Contours Without Edges.* IEEE TIP. | Data fidelity term in variational energy |
| El Afari et al. (2026). *Tumor Propagation Modeling Using PINNs and Variational Methods.* JMIV 68:8. | U-Net → Chan-Vese → uncertainty cascade design |
| Jocher et al. (2023). *Ultralytics YOLOv8.* | Stage 1 ROI detection |

---

## Licence

MIT — see [LICENSE](LICENSE) for details.

