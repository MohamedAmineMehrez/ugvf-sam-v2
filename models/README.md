# Model Weights

The pretrained model weights required by **UGVF-SEM** are **not included** in this repository because of their size.

Download the required models automatically by running:

```bash
python download_models.py
```

or download specific models:

```bash
python download_models.py --yolo-only
python download_models.py --sam2-only
```

To verify that all required files are already available:

```bash
python download_models.py --verify-only
```

To download the models to a custom location:

```bash
python download_models.py --models-dir /path/to/models
```

---

## Downloaded Models

### 1. YOLOv8n-seg

| Property | Value |
|----------|-------|
| **Source** | Ultralytics |
| **Repository** | https://github.com/ultralytics/ultralytics |
| **File** | `yolov8n-seg.pt` |
| **Size** | ~6.7 MB |
| **Used in** | **Stage 1** — ROI proposal and coarse carbide segmentation |

---

### 2. SAM2 ViT-H (sam2.1_hiera_large)

| Property | Value |
|----------|-------|
| **Source** | Meta AI / Facebook Research |
| **Model** | `facebook/sam2.1-hiera-large` |
| **Files** | `sam2.1_hiera_large.pt` (~900 MB)<br>`sam2.1_hiera_large.yaml` |
| **Used in** | **Stage 2** — Evidential foundation segmentation |

---

### 3. SAM2 Configuration

This configuration file defines the architecture of the SAM2 model.

| Property | Value |
|----------|-------|
| **Source** | Official SAM2 GitHub repository |
| **File** | `sam2.1_hiera_large.yaml` |
| **Purpose** | Builds the SAM2 architecture before loading pretrained weights |

---

## Downloaded Directory Structure

After downloading, the directory will contain

```text
models/
├── sam2/
│   ├── sam2.1_hiera_large.pt
│   └── sam2.1_hiera_large.yaml
└── yolo/
    └── yolov8n-seg.pt
```

---

## Notes

- The SAM2 checkpoint is approximately **900 MB** and may take several minutes to download.
- Downloads are verified automatically by `download_models.py`.
- The script supports resumable downloads whenever the remote server allows HTTP range requests.
- The downloaded files are excluded from Git and are intended to remain local.