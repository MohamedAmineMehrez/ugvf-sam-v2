"""tests/test_yolo_qa.py
======================
QA overlay render contract (T1.4 hook fix): render_qa_overlay_cv2 requires a
YOLO-API-like object with .predict(source=, conf=, verbose=) — never
trainer.model (raw module has no predict API; that silent failure is why the
hook once never rendered a single overlay).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stage1_yolo.train import render_qa_overlay_cv2


class _StubBox:
    def __init__(self, xyxy, conf):
        self._xyxy = torch.tensor([xyxy], dtype=torch.float32)
        self._conf = torch.tensor([conf], dtype=torch.float32)

    @property
    def xyxy(self):
        return self._xyxy

    @property
    def conf(self):
        return self._conf


class _MaskList(list):
    """Mimics ultralytics masks: len() works and .data iterates tensors."""

    @property
    def data(self):
        return list(self)


class _StubResults:
    def __init__(self):
        self.masks = _MaskList([torch.ones(8, 8)])
        self.boxes = [_StubBox([1, 1, 4, 4], 0.9)]


class _StubModel:
    """Records predict kwargs; mimics ultralytics YOLO return shapes."""

    def __init__(self):
        self.calls = []

    def predict(self, source=None, conf=None, verbose=False):
        self.calls.append({"source": source, "conf": conf,
                           "verbose": verbose})
        return [_StubResults()]


def _write_png(path: Path, shape=(32, 40), val=128):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full(shape, val, dtype=np.uint8))


def test_render_calls_predict_with_source_kwarg(tmp_path):
    """The hook contract: predict(source=<str path>, conf=, verbose=)."""
    img_p = tmp_path / "tile.png"
    _write_png(img_p)
    stub = _StubModel()
    out = render_qa_overlay_cv2(img_p, tmp_path / "missing.txt", stub,
                                conf=0.15)
    assert len(stub.calls) == 1
    assert stub.calls[0]["source"] == str(img_p)
    assert stub.calls[0]["conf"] == 0.15
    assert out is not None
    assert out.shape == (32, 40, 3)
    # Full-image mask tint: red channel boosted over the grey input
    assert float(out[:, :, 2].mean()) > 128.0


def test_render_missing_image_returns_none(tmp_path):
    """Unreadable image -> None (caller skips the write)."""
    stub = _StubModel()
    assert render_qa_overlay_cv2(tmp_path / "nope.png", None, stub) is None
    assert stub.calls == []


def test_render_no_detections_keeps_gt(tmp_path):
    """Empty predictions still render the GT polygons underneath."""
    img_p = tmp_path / "tile.png"
    _write_png(img_p)

    class _QuietModel(_StubModel):
        def predict(self, source=None, conf=None, verbose=False):
            self.calls.append({})
            empty = _StubResults()
            empty.masks = _MaskList()
            empty.boxes = []
            return [empty]

    lbl_p = tmp_path / "tile.txt"
    lbl_p.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    out = render_qa_overlay_cv2(img_p, lbl_p, _QuietModel())
    assert out is not None and out.shape == (32, 40, 3)
