"""
src/stage1_yolo/inference.py
=============================
YOLO Stage 1 inference — carbide ROI detection for UGVF-SEM.

This module runs the fine-tuned YOLOv8n-seg model on SEM images and
converts detections into bounding box prompts for SAM2Wrapper.

Role in the pipeline
---------------------
  SEM image  →  YOLODetector.detect()
                    ↓
               YOLODetection(boxes, masks, scores)
                    ↓  (one box per detected carbide region)
               SAM2Wrapper.predict(image, box=detection.best_box)
                    ↓
               SAM2Result  →  routing.py

Why YOLO before SAM2?
----------------------
On full 2048×1404 SEM images, SAM2 with only grid prompts may:
  - Miss densely clustered carbides
  - Produce over-segmented or fragmented masks
  - Require many prompt points to cover the full image

YOLO first localises carbide-rich regions with tight bounding boxes,
giving SAM2 precise prompts that produce sharper masks and better-
calibrated evidential uncertainty.

Key outputs
-----------
  YOLODetection.boxes     : [N, 4]  tensor  [x0,y0,x1,y1] per detection
  YOLODetection.scores    : [N]     tensor  confidence per detection
  YOLODetection.masks     : [N,H,W] tensor  coarse YOLO seg masks
  YOLODetection.best_box  : [4]     tensor  highest-confidence detection

SAM2 integration example
-------------------------
    detector = YOLODetector("experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt")
    result   = detector.detect(image_tensor)

    if result.has_detections:
        for box in result.boxes:
            sam2_result = sam2_wrapper.predict(image_tensor, box=box)
    else:
        # Fallback: SAM2 with grid prompts (no YOLO detections)
        sam2_result = sam2_wrapper.predict(image_tensor)

Usage
-----
    # Single image
    python src/stage1_yolo/inference.py \\
        --image path/to/image.tif \\
        --weights experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt

    # Batch over whole dataset
    python src/stage1_yolo/inference.py \\
        --data-root data \\
        --weights experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt \\
        --save-results experiments/results/yolo_detections/
"""

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_WEIGHTS  = "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt"
DEFAULT_CONF     = 0.25    # minimum detection confidence
DEFAULT_IOU      = 0.45    # NMS IoU threshold
MAX_DETECTIONS   = 50      # max detections per image


# ─────────────────────────────────────────────────────────────────────────────
# Detection result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class YOLODetection:
    """
    Container for YOLO detection results on one image.

    All coordinates are in pixel space of the original image.

    Attributes
    ----------
    boxes       : torch.Tensor  [N, 4]  float32  [x0, y0, x1, y1]
                  N = number of detected carbide instances
    scores      : torch.Tensor  [N]     float32  confidence ∈ [0, 1]
    masks       : torch.Tensor  [N, H, W] float32  coarse seg masks ∈ [0, 1]
                  (None if no masks were produced)
    image_shape : (H, W) of the source image
    conf_thresh : confidence threshold used for filtering
    n_detected  : number of valid detections after NMS
    """
    boxes:        torch.Tensor
    scores:       torch.Tensor
    masks:        Optional[torch.Tensor]
    image_shape:  Tuple[int, int]
    conf_thresh:  float
    n_detected:   int

    @property
    def has_detections(self) -> bool:
        """True if at least one carbide was detected."""
        return self.n_detected > 0

    @property
    def best_box(self) -> Optional[torch.Tensor]:
        """
        Bounding box of the highest-confidence detection.

        Returns
        -------
        torch.Tensor  [4]  [x0, y0, x1, y1]  or None if no detections.
        Use directly as the `box=` argument to SAM2Wrapper.predict().
        """
        if not self.has_detections:
            return None
        best_idx = self.scores.argmax()
        return self.boxes[best_idx]

    @property
    def best_mask(self) -> Optional[torch.Tensor]:
        """Coarse mask of the highest-confidence detection  [H, W]."""
        if not self.has_detections or self.masks is None:
            return None
        best_idx = self.scores.argmax()
        return self.masks[best_idx]

    def sorted_boxes(self) -> torch.Tensor:
        """All boxes sorted by confidence (highest first)."""
        if not self.has_detections:
            return self.boxes
        order = self.scores.argsort(descending=True)
        return self.boxes[order]

    def to_sam2_prompts(self) -> List[torch.Tensor]:
        """
        Convert all detections to a list of SAM2 box prompts.

        Returns
        -------
        List of [4] tensors — one per detection, sorted by confidence.
        Each can be passed directly to SAM2Wrapper.predict(box=prompt).

        Example
        -------
        >>> prompts = detection.to_sam2_prompts()
        >>> for box in prompts:
        ...     result = sam2_wrapper.predict(image, box=box)
        """
        if not self.has_detections:
            return []
        return [self.sorted_boxes()[i] for i in range(self.n_detected)]

    def summary(self) -> str:
        return (
            f"YOLODetection | n={self.n_detected} | "
            f"conf_thresh={self.conf_thresh} | "
            f"image={self.image_shape}"
        )

    def to_dict(self) -> Dict:
        """Serialise to a JSON-compatible dict for saving results."""
        return {
            "n_detected"  : self.n_detected,
            "conf_thresh" : self.conf_thresh,
            "image_shape" : list(self.image_shape),
            "boxes"       : self.boxes.cpu().tolist() if self.has_detections else [],
            "scores"      : self.scores.cpu().tolist() if self.has_detections else [],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def _load_sem_image(path: Union[str, Path]) -> torch.Tensor:
    """
    Load a SEM image from disk as a [1, H, W] float32 tensor in [0, 1].

    Handles .tif, .tiff, .png with automatic 16-bit normalisation.
    """
    path = Path(path)

    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile
            arr = tifffile.imread(str(path)).astype(np.float32)
        except ImportError:
            arr = np.array(Image.open(path)).astype(np.float32)
    else:
        arr = np.array(Image.open(path).convert("L")).astype(np.float32)

    if arr.max() > 1.0:
        arr = arr / arr.max()

    return torch.from_numpy(arr).unsqueeze(0)   # [1, H, W]


def _sem_tensor_to_yolo_input(
    image: torch.Tensor,
) -> np.ndarray:
    """Convert grayscale SEM tensor to YOLO-compatible RGB numpy array.

    YOLO expects: [H, W, 3]  uint8  (0–255)
    Input       : [1, H, W] or [H, W]  float32 (any range)

    Per-input min-max stretch mirrors the training PNG conversion
    (train.py: per-tile max>1 branch). The old clamp(0,1) destroyed
    negatives on z-scored tiles and left full-image windows unstretched
    while training saw stretched tiles — a contrast mismatch hitting faint
    carbides hardest. Constant inputs map to all-zeros (safe via eps).

    Returns np.ndarray [H, W, 3] uint8.
    """
    if image.ndim == 4:
        image = image.squeeze(0)
    if image.ndim == 3:
        image = image.squeeze(0)             # [H, W]

    arr = image.detach().cpu().float().numpy()
    lo, hi = float(arr.min()), float(arr.max())
    img_255 = ((arr - lo) / (hi - lo + 1e-8) * 255).astype(np.uint8)
    return np.stack([img_255, img_255, img_255], axis=-1)   # [H,W,3]


# ─────────────────────────────────────────────────────────────────────────────
# Detector
# ─────────────────────────────────────────────────────────────────────────────

class YOLODetector:
    """
    YOLO Stage 1 ROI detector for carbide SEM images.

    Wraps the fine-tuned YOLOv8n-seg model and converts raw YOLO
    predictions into structured YOLODetection results ready for
    SAM2Wrapper.predict(box=...).

    Parameters
    ----------
    weights     : path to fine-tuned .pt weights
                  Falls back to COCO pretrained if fine-tuned not found.
    conf_thresh : minimum detection confidence  (default 0.25)
    iou_thresh  : NMS IoU threshold             (default 0.45)
    device      : 'auto', 'cpu', 'cuda', or device index string
    max_det     : maximum detections per image  (default 50)
    verbose     : suppress YOLO per-image output  (default False)

    Example
    -------
    >>> detector = YOLODetector("experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt")
    >>> image    = torch.rand(1, 1, 1404, 2048)   # full SEM image
    >>> result   = detector.detect(image)
    >>> if result.has_detections:
    ...     for box in result.to_sam2_prompts():
    ...         sam2_result = wrapper.predict(image, box=box)
    """

    def __init__(
        self,
        weights:     str   = DEFAULT_WEIGHTS,
        conf_thresh: float = DEFAULT_CONF,
        iou_thresh:  float = DEFAULT_IOU,
        device:      str   = "auto",
        max_det:     int   = MAX_DETECTIONS,
        verbose:     bool  = False,
    ) -> None:
        try:
            from ultralytics import YOLO as _YOLO
            self._YOLO = _YOLO
        except ImportError:
            raise ImportError(
                "ultralytics not installed.\n"
                "Install with: pip install ultralytics"
            )

        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh
        self.max_det     = max_det
        self.verbose     = verbose

        # Resolve device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load model
        self.model = self._load_model(weights)
        log.info(
            "YOLODetector ready | weights=%s | conf=%.2f | device=%s",
            Path(weights).name, conf_thresh, self.device,
        )

    def _load_model(self, weights: str):
        """Load YOLO model. Missing weights are a hard error.

        There is deliberately no COCO fallback: a silent fallback once
        poisoned a measurement with wrong-domain weights.
        """
        path = Path(weights)
        if path.exists():
            log.info("Loading fine-tuned YOLO weights: %s", path)
            return self._YOLO(str(path))
        raise FileNotFoundError(
            f"YOLO weights not found: {path}\n"
            f"Train with: python train.py --stage yolo --data-root data"
        )

    # ── Core detection ────────────────────────────────────────────────────────

    def detect(
        self,
        image:       Union[torch.Tensor, np.ndarray, str, Path],
        return_masks: bool = True,
    ) -> YOLODetection:
        """
        Run YOLO detection on a single SEM image.

        Parameters
        ----------
        image        : SEM image in any of these formats:
                         - torch.Tensor  [1,H,W] or [1,1,H,W]  float32 [0,1]
                         - np.ndarray    [H,W,3]  uint8  (already preprocessed)
                         - str / Path    path to .tif or .png file
        return_masks : if True, return YOLO segmentation masks

        Returns
        -------
        YOLODetection — structured result with boxes, scores, masks

        Notes
        -----
        If YOLO returns no detections above conf_thresh, the returned
        YOLODetection has n_detected=0 and has_detections=False.
        In this case SAM2Wrapper.predict() should use grid prompts.
        """
        # ── Preprocess input ──────────────────────────────────────────────────
        if isinstance(image, (str, Path)):
            image = _load_sem_image(image)    # → [1,H,W] float32

        if isinstance(image, torch.Tensor):
            if image.ndim == 4:
                image = image.squeeze(0)      # [1,H,W]
            H, W       = image.shape[1], image.shape[2]
            image_np   = _sem_tensor_to_yolo_input(image)   # [H,W,3] uint8
        else:
            # Already numpy HWC
            image_np   = image
            H, W       = image_np.shape[:2]

        # ── Run YOLO prediction ───────────────────────────────────────────────
        raw_results = self.model.predict(
            source  = image_np,
            conf    = self.conf_thresh,
            iou     = self.iou_thresh,
            max_det = self.max_det,
            device  = self.device,
            verbose = self.verbose,
            retina_masks = return_masks,   # full-res masks (not downsampled)
        )

        return self._parse_results(raw_results, H, W)

    def _parse_results(
        self,
        raw_results: list,
        H: int,
        W: int,
    ) -> YOLODetection:
        """
        Convert raw ultralytics Results to YOLODetection.

        Handles the case where no detections are made (empty tensors).
        """
        if not raw_results or raw_results[0].boxes is None:
            return YOLODetection(
                boxes        = torch.zeros(0, 4),
                scores       = torch.zeros(0),
                masks        = None,
                image_shape  = (H, W),
                conf_thresh  = self.conf_thresh,
                n_detected   = 0,
            )

        r = raw_results[0]   # single image result

        # ── Boxes: [N,4]  xyxy format ─────────────────────────────────────────
        if r.boxes is not None and len(r.boxes) > 0:
            boxes  = r.boxes.xyxy.cpu().float()    # [N,4]
            scores = r.boxes.conf.cpu().float()    # [N]
            n      = len(boxes)
        else:
            return YOLODetection(
                boxes       = torch.zeros(0, 4),
                scores      = torch.zeros(0),
                masks       = None,
                image_shape = (H, W),
                conf_thresh = self.conf_thresh,
                n_detected  = 0,
            )

        # ── Masks: [N, H, W]  float32 in [0,1] ───────────────────────────────
        masks = None
        if r.masks is not None and len(r.masks) > 0:
            masks = r.masks.data.cpu().float()    # [N, H_mask, W_mask]
            # Upsample to original image size if needed
            if masks.shape[1] != H or masks.shape[2] != W:
                masks = F.interpolate(
                    masks.unsqueeze(1),           # [N,1,h,w]
                    size=(H, W),
                    mode="bilinear",
                    align_corners=True,
                ).squeeze(1)                      # [N,H,W]

        return YOLODetection(
            boxes       = boxes,
            scores      = scores,
            masks       = masks,
            image_shape = (H, W),
            conf_thresh = self.conf_thresh,
            n_detected  = n,
        )

    # ── Batch detection ───────────────────────────────────────────────────────

    def detect_batch(
        self,
        images: torch.Tensor,
        return_masks: bool = True,
    ) -> List[YOLODetection]:
        """
        Run detection over a batch of SEM tiles.

        Parameters
        ----------
        images : [B, 1, H, W]  float32 SEM tiles
        return_masks : include coarse YOLO masks

        Returns
        -------
        List[YOLODetection]  — length B

        Example
        -------
        >>> detections = detector.detect_batch(tile_batch)   # [32,1,128,128]
        >>> for img, det in zip(images, detections):
        ...     box = det.best_box
        ...     result = wrapper.predict(img, box=box)
        """
        B   = images.shape[0]
        out = []
        for i in range(B):
            out.append(self.detect(images[i], return_masks=return_masks))
        return out

    # ── Full-image detection with tiling ─────────────────────────────────────

    def detect_full_image(
        self,
        image:      torch.Tensor,
        tile_size:  int   = 128,
        overlap:    int   = 32,
        conf_thresh: float = None,
    ) -> YOLODetection:
        """
        Detect carbides in a full-size SEM image using sliding tiles.

        Full SEM images are ~11x the 128px training scale, so they are split
        into overlapping training-scale tiles, detected separately, and the
        results are merged with NMS. (Former 512px default never matched the
        training operating point — hence 0/10 full-image detections.)

        Full SEM images are too large for YOLO (trained on 128×128 tiles)
        so they are split into overlapping tiles, detected separately,
        and the results are merged with NMS.

        Parameters
        ----------
        image      : [1, H, W] float32 full SEM image
        tile_size  : size of each sliding tile  (default 512)
        overlap    : pixel overlap between tiles  (default 64)
        conf_thresh: override confidence threshold  (default: self.conf_thresh)

        Returns
        -------
        YOLODetection — merged detections in original image coordinates
        """
        if image.ndim == 4:
            image = image.squeeze(0)   # [1, H, W]

        _, H, W    = image.shape
        conf       = conf_thresh or self.conf_thresh
        stride     = tile_size - overlap

        all_boxes  = []
        all_scores = []

        # Slide window across full image
        for y0 in range(0, H, stride):
            for x0 in range(0, W, stride):
                y1 = min(y0 + tile_size, H)
                x1 = min(x0 + tile_size, W)

                tile = image[:, y0:y1, x0:x1]   # [1, th, tw]

                det = self.detect(tile, return_masks=False)
                if not det.has_detections:
                    continue

                # Translate box coordinates to original image space
                offset = torch.tensor([x0, y0, x0, y0], dtype=torch.float32)
                shifted_boxes = det.boxes + offset
                all_boxes.append(shifted_boxes)
                all_scores.append(det.scores)

        if not all_boxes:
            return YOLODetection(
                boxes       = torch.zeros(0, 4),
                scores      = torch.zeros(0),
                masks       = None,
                image_shape = (H, W),
                conf_thresh = conf,
                n_detected  = 0,
            )

        boxes  = torch.cat(all_boxes,  dim=0)   # [N_total, 4]
        scores = torch.cat(all_scores, dim=0)   # [N_total]

        # Apply NMS to merge overlapping detections from adjacent tiles
        from torchvision.ops import nms
        keep   = nms(boxes, scores, iou_threshold=self.iou_thresh)
        boxes  = boxes[keep]
        scores = scores[keep]

        return YOLODetection(
            boxes       = boxes,
            scores      = scores,
            masks       = None,       # masks not computed in tiled mode
            image_shape = (H, W),
            conf_thresh = conf,
            n_detected  = len(boxes),
        )

    def detect_auto(
        self,
        image:      torch.Tensor,
        tile_size:  int   = 128,
        overlap:    int   = 32,
        return_masks: bool = True,
    ) -> YOLODetection:
        """Dispatch on image size: tiles go direct, large images go tiled.

        The production full-image path (1403x2048) must use training-scale
        sliding windows; single-shot full-image inference is scale-mismatched
        and yields no detections. Tile batches keep using detect()/detect_batch().
        """
        t = image
        if t.ndim == 4:
            t = t.squeeze(0)
        H, W = t.shape[-2], t.shape[-1]
        if max(H, W) <= tile_size:
            return self.detect(image, return_masks=return_masks)
        return self.detect_full_image(image, tile_size=tile_size,
                                      overlap=overlap)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def save_results(
        self,
        detection: YOLODetection,
        image:     torch.Tensor,
        save_path: Union[str, Path],
    ) -> None:
        """
        Save detection results as a JSON file and optionally a visualisation.

        Parameters
        ----------
        detection : YOLODetection from detect()
        image     : original image tensor  [1, H, W]
        save_path : path for the output JSON (without extension)
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Save JSON
        with open(str(save_path) + ".json", "w") as f:
            json.dump(detection.to_dict(), f, indent=2)

        log.debug("Detection results saved: %s.json", save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    print("=" * 58)
    print("UGVF-SEM  YOLODetector Smoke Test")
    print("=" * 58)

    # Cannot import YOLO in this env — test all non-YOLO logic

    # ── Test image preprocessing ───────────────────────────────────────────────
    print("\n── Image preprocessing ──────────────────────────────")
    tile = torch.rand(1, 1, 128, 128)
    img_np = _sem_tensor_to_yolo_input(tile.squeeze(0))
    assert img_np.shape == (128, 128, 3), f"Bad shape: {img_np.shape}"
    assert img_np.dtype == np.uint8
    print(f"  Tile [1,1,128,128] → numpy {img_np.shape} {img_np.dtype}  ✓")

    # Full SEM image
    full_img = torch.rand(1, 1404, 2048)
    img_full_np = _sem_tensor_to_yolo_input(full_img)
    assert img_full_np.shape == (1404, 2048, 3)
    print(f"  Full SEM [1,1404,2048] → {img_full_np.shape}  ✓")

    # ── Test YOLODetection container ────────────────────────────────────────────
    print("\n── YOLODetection container ──────────────────────────")

    # With detections
    det = YOLODetection(
        boxes       = torch.tensor([[10., 20., 80., 90.],
                                    [30., 40., 70., 75.]]),
        scores      = torch.tensor([0.91, 0.73]),
        masks       = torch.rand(2, 128, 128),
        image_shape = (128, 128),
        conf_thresh = 0.25,
        n_detected  = 2,
    )
    assert det.has_detections == True
    assert det.best_box.shape == (4,)
    assert len(det.to_sam2_prompts()) == 2
    assert det.sorted_boxes().shape == (2, 4)
    print(f"  has_detections : {det.has_detections}  ✓")
    print(f"  best_box       : {det.best_box.tolist()}  ✓")
    print(f"  SAM2 prompts   : {len(det.to_sam2_prompts())} boxes  ✓")
    print(f"  summary        : {det.summary()}")

    # Empty detection
    empty = YOLODetection(
        boxes=torch.zeros(0,4), scores=torch.zeros(0),
        masks=None, image_shape=(128,128), conf_thresh=0.25, n_detected=0,
    )
    assert empty.has_detections == False
    assert empty.best_box is None
    assert empty.to_sam2_prompts() == []
    print(f"  empty.has_detections : {empty.has_detections}  ✓")
    print(f"  empty.best_box       : {empty.best_box}  ✓")

    # Serialise to dict
    d = det.to_dict()
    assert d["n_detected"] == 2
    assert len(d["boxes"]) == 2
    print(f"  to_dict n_detected   : {d['n_detected']}  ✓")

    # ── Test mask-to-polygon conversion (from train.py) ────────────────────────
    print("\n── Mask → YOLO polygon conversion ────────────────────")
    from src.stage1_yolo.train import mask_to_yolo_polygons

    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[20:60, 30:90] = 255     # carbide region 1
    mask[70:90, 10:40] = 255     # carbide region 2

    lines = mask_to_yolo_polygons(mask, 128, 128)
    assert len(lines) == 2, f"Expected 2 instances, got {len(lines)}"
    for line in lines:
        tokens = line.split()
        assert tokens[0] == "0",    "Class must be 0"
        assert len(tokens) >= 9,    "Polygon must have ≥4 points"
        assert all(0 <= float(v) <= 1 for v in tokens[1:]), "Coords out of [0,1]"
    print(f"  Generated {len(lines)} polygon lines  ✓")
    print(f"  Line 0: class={lines[0].split()[0]}  "
          f"n_pts={len(lines[0].split()[1:])//2}  ✓")

    # Empty mask
    empty_mask = np.zeros((128, 128), dtype=np.uint8)
    empty_lines = mask_to_yolo_polygons(empty_mask, 128, 128)
    assert empty_lines == [], f"Empty mask should produce no lines: {empty_lines}"
    print(f"  Empty mask → 0 lines  ✓")

    # ── Test loading from file ─────────────────────────────────────────────────
    print("\n── Load SEM image from file (TIF simulation) ─────────")
    import tempfile, tifffile, shutil
    tmp = Path(tempfile.mkdtemp())
    fake_img = (np.random.rand(128, 128) * 65535).astype(np.uint16)
    tif_path = tmp / "test.tif"
    tifffile.imwrite(str(tif_path), fake_img)

    loaded = _load_sem_image(tif_path)
    assert loaded.shape == (1, 128, 128), f"Bad shape: {loaded.shape}"
    assert 0.0 <= loaded.min() and loaded.max() <= 1.0
    print(f"  Loaded 16-bit TIF: {tuple(loaded.shape)}  "
          f"range=[{loaded.min():.3f},{loaded.max():.3f}]  ✓")
    shutil.rmtree(tmp)

    print("\n" + "=" * 58)
    print("ALL TESTS PASSED ✓")
    print("=" * 58)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run YOLO Stage 1 carbide detection on SEM images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--weights",  default=DEFAULT_WEIGHTS,
                   help="Path to fine-tuned YOLOv8n-seg.pt weights.")
    p.add_argument("--image",    default=None,
                   help="Path to a single SEM image file (.tif/.png).")
    p.add_argument("--data-root", default="data",
                   help="Data root — runs detection on all preprocessed images.")
    p.add_argument("--save-results", default="experiments/results/yolo",
                   help="Directory for detection result JSONs.")
    p.add_argument("--conf",     type=float, default=DEFAULT_CONF)
    p.add_argument("--iou",      type=float, default=DEFAULT_IOU)
    p.add_argument("--device",   default="auto")
    p.add_argument("--full-image", action="store_true",
                   help="Use sliding-window tiled detection on full SEM images.")
    p.add_argument("--smoke-test", action="store_true",
                   help="Run smoke test (no YOLO model needed).")
    return p


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    args = _build_parser().parse_args()

    if args.smoke_test:
        _smoke_test()
    elif args.image:
        detector = YOLODetector(
            weights     = args.weights,
            conf_thresh = args.conf,
            iou_thresh  = args.iou,
            device      = args.device,
        )
        if args.full_image:
            det = detector.detect_full_image(args.image)
        else:
            det = detector.detect(args.image)
        log.info(det.summary())
        log.info("Boxes:\n%s", det.boxes)
        log.info("Scores: %s", det.scores)
    else:
        log.info("No --image specified. Use --smoke-test or --image path/to/image.tif")
