# Dataset

The dataset is not included in this repository because of its size (>3 GB).

To download and prepare it, run these two steps in order:

```bash
python download_rodare.py     # Rodare #4124 -> data/raw/ (~1.3 GB)
python preprocess.py          # data/raw/ -> data/cloud/{preprocessed,processed_tiles}
```

- `download_rodare.py` downloads the official Rodare record, resumes partial
  downloads, and verifies the extracted structure. Useful flags:
  `--skip-download`, `--verify-only`, `--force`, `--dest`, `--zip-dir`.
- `preprocess.py` merges the SE2 + InLens channels, strips the SEM metadata
  bar, routes JFL to train and ANP-10 to hold-out, and writes the 128×128 tiles.

Afterwards the layout is:

```text
data/
├── raw/                      # Rodare images/{JFL,ANP-10} + masks/{JFL,ANP-10}
└── cloud/
    ├── preprocessed/         # images/ labels/ hold-out/
    └── processed_tiles/      # images/ labels/  (1920 tiles: 1536/192/192)
```

`data/yolo_dataset/` is not downloaded — the YOLO stage builds it from
`data/cloud/processed_tiles/` via `prepare_yolo_dataset()`.

> `download_dataset.py` also fetches the Rodare record, but it is a legacy
> duplicate with no CLI flags that extracts into `data/` instead of `data/raw/`,
> so `preprocess.py` cannot use its output. Prefer `download_rodare.py`.
