# Dataset

The dataset is not included in this repository because of its size (>3 GB).

To download and prepare the dataset automatically, run

```bash
python download_dataset.py
```

The script

- downloads the official dataset from Rodare,
- verifies the MD5 checksum,
- extracts the archive,
- removes the zip file (default).

After downloading, the directory structure will be

```text
data/
├── cloud/
├── yolo_dataset/
└── ...
```

No manual download is required under normal circumstances.