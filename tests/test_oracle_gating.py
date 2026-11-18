"""tests/test_oracle_gating.py
=============================
Oracle-gating methodology pins (spatial prompt-proximity probe).

The production verdict (clean negative: SAM2 never beats U-Net in any
distance band) was measured on real holdout data and lives in the report.
These tests pin the MEASUREMENT method on synthetic masks so the paper
table is reproducible: band-restricted Dice, distance-to-box maps, and the
per-pixel-argmax oracle bound (>= both branches by construction).
"""

import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scipy.ndimage import distance_transform_edt  # noqa: E402

from src.utils.metrics import dice_score  # noqa: E402


def _box_distance(boxes, H, W):
    """Distance map to nearest box (inside = 0), mirrors the probe."""
    canvas = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        canvas[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)] = True
    return distance_transform_edt(~canvas)


def _band_dice(pred, gt, dist, lo, hi):
    m = (dist >= lo) & (dist <= hi)
    assert m.sum() > 0, "empty band"
    return dice_score(pred[m].astype(np.float32), gt[m].astype(np.float32))


def test_box_distance_map_semantics():
    """Inside boxes reads 0; distance grows outward monotonically."""
    d = _box_distance([(10, 10, 20, 20)], 64, 64)
    assert d.shape == (64, 64)
    assert (d[10:20, 10:20] == 0).all()
    assert d[0, 0] > d[5, 5] > 0
    assert d[10, 10] == 0 and d[15, 15] == 0
    assert d[30, 30] > d[20, 20]


def test_band_dice_matches_global_on_single_band():
    """A single band covering everything reproduces the global Dice."""
    rng = np.random.default_rng(0)
    gt = (rng.random((32, 32)) < 0.2).astype(np.float32)
    pred = np.where(rng.random((32, 32)) < 0.8, gt, 1 - gt)
    d = _box_distance([(0, 0, 32, 32)], 32, 32)  # whole image inside
    assert _band_dice(pred, gt, d, 0, 0) == dice_score(pred, gt)


def test_oracle_bound_dominates_both_branches():
    """Per-pixel argmax (GT-cheating) >= each branch on the same masks."""
    rng = np.random.default_rng(1)
    gt = (rng.random((48, 48)) < 0.15).astype(np.float32)
    # Branch A good (0.9-ish), branch B weak: oracle must beat both.
    flip_a = rng.random((48, 48)) < 0.05
    A = np.where(gt > 0.5, np.where(flip_a, 0, 1), np.where(flip_a, 1, 0))
    keep = (rng.random((48, 48)) < 0.1) & (gt > 0.5)
    B = np.where(keep, 1, 0)
    oracle = np.where(A != B, np.where(A == gt, A, B), A)
    dA = dice_score(A.astype(np.float32), gt)
    dB = dice_score(B.astype(np.float32), gt)
    dO = dice_score(oracle.astype(np.float32), gt)
    assert dO >= dA and dO >= dB
    assert dO > 0.9
