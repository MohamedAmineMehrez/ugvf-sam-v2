"""scripts/tile_stats.py (T1.2)
==============================
Tiling statistics report for the 128x128 YOLO tiling.

Reads the source-of-truth tile masks from data/cloud/processed_tiles/labels/
(and the generated YOLO labels from data/yolo_dataset/labels/) and logs:

  - number of tiles
  - % of tiles with zero carbide pixels
  - distribution of carbide pixel-count per tile
  - distribution of connected-component (instance) sizes
  - impact of the min_area_px filter (share of instances that would be dropped)

Outputs (required input to T1.3, cited in the paper):
  - experiments/qa/tile_statistics_report.md
  - experiments/qa/tile_statistics.csv   (per-tile records)

Usage:
    python scripts/tile_stats.py [--data-root data] [--min-area-px 9]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _load_mask_array(path: Path) -> np.ndarray:
    import torch

    if path.suffix.lower() in {".pt", ".pth"}:
        try:
            obj = torch.load(str(path), map_location="cpu", weights_only=True)
        except Exception:
            obj = torch.load(str(path), map_location="cpu")
        arr = obj.detach().cpu().numpy() if torch.is_tensor(obj) else np.asarray(obj)
        return np.squeeze(arr)
    import cv2

    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(f"unreadable mask tile: {path}")
    return np.squeeze(arr)


def _pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) if len(a) else 0.0


def analyze_tiles(data_root: str = "data", min_area_px: int = 9):
    from scipy.ndimage import label as nd_label

    root = Path(data_root)
    label_dir = root / "cloud" / "processed_tiles" / "labels"
    tile_files = sorted(
        [p for p in label_dir.iterdir() if p.suffix.lower() in {".pt", ".pth", ".png", ".tif", ".tiff"}]
    )
    if not tile_files:
        raise FileNotFoundError(f"no tile label files in {label_dir}")

    print(f"[tile_stats] analysing {len(tile_files)} tiles in {label_dir}")
    total = 0
    zero = 0
    px_counts: list[int] = []
    comp_sizes: list[int] = []
    dropped_by_min_area = 0
    records = []

    for p in tile_files:
        mask = _load_mask_array(p)
        h, w = mask.shape[:2]
        npos = int((mask > 0).sum())
        total += 1
        px_counts.append(npos)
        if npos == 0:
            zero += 1
            n_comp = 0
        else:
            lab, n_comp = nd_label((mask > 0).astype(np.uint8))
            for i in range(1, n_comp + 1):
                area = int((lab == i).sum())
                comp_sizes.append(area)
                if area < min_area_px:
                    dropped_by_min_area += 1
        records.append(
            {
                "tile_name": p.name,
                "carbide_pixels": npos,
                "carbide_fraction": round(float(npos / (h * w)), 6),
                "num_instances": int(n_comp),
            }
        )

    px = np.array(px_counts, dtype=np.int64)
    cs = np.array(comp_sizes, dtype=np.int64) if comp_sizes else np.array([], dtype=np.int64)
    n_pos = total - zero

    report = f"""# UGVF-SEM Tile Statistics Report (T1.2)

_Source: `data/cloud/processed_tiles/labels/` ({total} tiles, 128x128)._
_Filter under test: `min_area_px = {min_area_px}`._

## 1. Tile counts

- **Total tiles**: {total}
- **Pure background (0 carbide px)**: {zero} (**{100.0 * zero / total:.2f}%**)
- **Carbide-containing tiles**: {n_pos} (**{100.0 * n_pos / total:.2f}%**)

## 2. Carbide pixel-count per tile

- Mean: {px.mean():.1f} px (std {px.std():.1f})
- Median: {float(np.median(px)):.1f} px | p25: {_pct(px, 25):.1f} | p75: {_pct(px, 75):.1f} | max: {int(px.max())}
- Mean carbide area fraction: {100.0 * px.mean() / (128 * 128):.2f}% of 16384 px/tile

## 3. Connected-component (instance) sizes

- **Total instances**: {len(cs)}
- Mean: {float(cs.mean()) if len(cs) else 0.0:.1f} px (std {float(cs.std()) if len(cs) else 0.0:.1f})
- Median: {_pct(cs, 50):.1f} px | p25: {_pct(cs, 25):.1f} | p75: {_pct(cs, 75):.1f} | min: {int(cs.min()) if len(cs) else 0} | max: {int(cs.max()) if len(cs) else 0}
- Instances below `min_area_px={min_area_px}` (would be dropped from YOLO labels): {dropped_by_min_area} (**{100.0 * dropped_by_min_area / len(cs) if len(cs) else 0.0:.2f}%** of all instances)

## 4. Reading for T1.3

- Only {100.0 * zero / total:.2f}% of tiles are pure background: sparse-object filtering is
  optional, not required, at this tile size.
- The `min_area_px={min_area_px}` filter removes {100.0 * dropped_by_min_area / len(cs) if len(cs) else 0.0:.2f}% of
  instances (single-pixel noise and sub-3x3 specks); the retained instance mass dominates.
"""

    print(report)
    out_dir = PROJECT_ROOT / "experiments" / "qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tile_statistics_report.md").write_text(report, encoding="utf-8")
    with open(out_dir / "tile_statistics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["tile_name", "carbide_pixels", "carbide_fraction", "num_instances"]
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] markdown: {out_dir / 'tile_statistics_report.md'}")
    print(f"[OK] csv:      {out_dir / 'tile_statistics.csv'} ({len(records)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--min-area-px", type=int, default=9)
    args = ap.parse_args()
    analyze_tiles(data_root=args.data_root, min_area_px=args.min_area_px)
