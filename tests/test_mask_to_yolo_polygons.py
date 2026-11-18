"""
tests/test_mask_to_yolo_polygons.py
====================================
Regression tests for mask_to_yolo_polygons() (roadmap 6.4, task T0).

Locks in the STEP 1 (2026-09-12) diagnostic findings: the label-generation
function is CORRECT on the current dataset, and these tests prevent the
Stage-1 degenerate-training bug class (box/seg/dfl loss identically zero,
mAP50 = 0) from silently reappearing.

Covers:
  1. Synthetic 20px disk at a known location -> non-empty label, coords in
     [0, 1], polygon centroid within tolerance of the true centroid.
  2. Polarity regression: 0/1 and 0/255 encodings produce identical labels.
  3. Path-convention: every image under data/yolo_dataset/images/{train,val}
     has a same-stem .txt under labels/{train,val} (Ultralytics infers label
     paths by replacing the images/ segment with labels/).
  4. min_area_px boundary: a component of exactly min_area_px - 1 is dropped,
     a component of exactly min_area_px is kept.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage1_yolo.train import (
    MIN_CARBIDE_AREA_PX,
    mask_to_yolo_polygons,
)


def _disk_mask(h=128, w=128, cy=64.0, cx=48.0, r=20):
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r**2).astype(np.uint8) * 255


def _parse_label_lines(lines):
    out = []
    for line in lines:
        toks = line.split()
        assert toks[0] == "0", f"single-class dataset, class must be 0, got {toks[0]}"
        pts = np.array([float(v) for v in toks[1:]]).reshape(-1, 2)
        out.append(pts)
    return out


def test_synthetic_disk_known_geometry():
    """20px disk at (cy=64, cx=48) -> 1 label, coords in [0,1], centroid close."""
    H = W = 128
    mask = _disk_mask(H, W, cy=64.0, cx=48.0, r=20)
    lines = mask_to_yolo_polygons(mask, H, W)
    assert len(lines) == 1, f"expected 1 instance, got {len(lines)}"
    (pts,) = _parse_label_lines(lines)
    assert pts.shape[1] == 2 and len(pts) >= 4, "polygon must have >= 4 points"
    assert pts.min() >= 0.0 and pts.max() <= 1.0, "coords must lie in [0, 1]"
    centroid = pts.mean(axis=0)  # (x, y) in normalised units
    assert abs(centroid[0] - 48.0 / W) < 0.03, f"x centroid off: {centroid[0]}"
    assert abs(centroid[1] - 64.0 / H) < 0.03, f"y centroid off: {centroid[1]}"


def test_polarity_0_1_vs_0_255_identical():
    """Polarity regression: 0/1 and 0/255 masks must yield identical labels."""
    H = W = 128
    mask_255 = _disk_mask(H, W)
    mask_01 = (mask_255 > 0).astype(np.uint8)
    lines_255 = mask_to_yolo_polygons(mask_255, H, W)
    lines_01 = mask_to_yolo_polygons(mask_01, H, W)
    assert len(lines_255) == len(lines_01) == 1
    assert lines_255 == lines_01, "0/1 vs 0/255 encodings must agree exactly"


def test_empty_mask_emits_no_labels():
    """All-background tile -> empty label list (never silent garbage)."""
    lines = mask_to_yolo_polygons(np.zeros((128, 128), dtype=np.uint8), 128, 128)
    assert lines == []


def test_min_area_px_boundary():
    """Component with area == min_area_px kept; area == min_area_px - 1 dropped."""
    H = W = 128
    assert MIN_CARBIDE_AREA_PX >= 2, "boundary test needs min_area_px >= 2"
    keep = np.zeros((H, W), dtype=np.uint8)
    keep[10 : 10 + 3, 10 : 10 + MIN_CARBIDE_AREA_PX // 3 + 1] = 255
    # Normalise to exact areas using flat spans (single-row => single component)
    keep[:] = 0
    keep[20, 30 : 30 + MIN_CARBIDE_AREA_PX] = 255      # area == min_area_px
    keep[60, 30 : 30 + MIN_CARBIDE_AREA_PX - 1] = 255  # area == min_area_px - 1
    from scipy.ndimage import label as _label

    _, ncomp = _label((keep > 0).astype(np.uint8))
    assert ncomp == 2, f"fixture must hold 2 components, got {ncomp}"
    lines = mask_to_yolo_polygons(keep, H, W)
    assert len(lines) == 1, (
        f"expected exactly the min_area_px component kept, got {len(lines)}"
    )


def test_yolo_label_path_convention():
    """images/<split>/*.png <-> labels/<split>/*.txt mirror 1:1 (Ultralytics rule)."""
    yolo_root = _PROJECT_ROOT / "data" / "yolo_dataset"
    if not (yolo_root / "dataset.yaml").exists():
        pytest.skip("data/yolo_dataset not materialised in this checkout")
    for split in ("train", "val"):
        img_dir = yolo_root / "images" / split
        lbl_dir = yolo_root / "labels" / split
        assert img_dir.is_dir() and lbl_dir.is_dir(), f"missing {split} dirs"
        images = sorted(img_dir.glob("*.png"))
        assert images, f"no images in {img_dir}"
        missing = [p.stem for p in images if not (lbl_dir / f"{p.stem}.txt").exists()]
        assert not missing, f"{len(missing)} images without mirrored labels: {missing[:5]}"
        orphan = [
            p.stem for p in lbl_dir.glob("*.txt")
            if not (img_dir / f"{p.stem}.png").exists()
        ]
        assert not orphan, f"{len(orphan)} labels without mirrored images: {orphan[:5]}"
