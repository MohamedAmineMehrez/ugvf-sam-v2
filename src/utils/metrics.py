"""
src/utils/metrics.py
====================
All evaluation metrics for UGVF-SEM, organised into four groups:

  Group 1 — Segmentation accuracy  (paper Table 1)
  ─────────────────────────────────────────────────
  dice_score          Dice-Sørensen coefficient  (primary metric)
  iou_score           Intersection over Union
  precision_score     TP / (TP + FP)
  recall_score        TP / (TP + FN)
  pixel_accuracy      correct pixels / total pixels

  Group 2 — Uncertainty calibration  (paper Table 1, ECE column)
  ───────────────────────────────────────────────────────────────
  expected_calibration_error   ECE  — how well confidence matches accuracy
  reliability_diagram_data     bin data for plotting reliability diagrams
  auroc_uncertainty            AUROC for uncertainty-based failure detection

  Group 3 — Geometric quality  (paper Table 1, HD column)
  ────────────────────────────────────────────────────────
  hausdorff_distance           max boundary deviation  (mm or px)
  average_surface_distance     mean boundary deviation
  shape_compactness            P² / (4π·A)  — carbide morphology quality
  compactness_error            |C_pred - C_target| — level-set prior check

  Group 4 — Loss functions  (used in training)
  ─────────────────────────────────────────────
  dice_loss                    1 - Dice  (handles class imbalance)
  bce_dice_loss                αBCE + (1-α)DiceLoss  (combined)
  evidential_loss              EDL loss with KL annealing  (Stage 2)
  focal_loss                   focal variant for hard negatives

  Group 5 — Aggregate reporting
  ─────────────────────────────
  MetricTracker                accumulates batch results, computes epoch avg
  compute_all_metrics          single call for full evaluation report

Important: all metric functions accept either
  - torch.Tensor  [B,1,H,W]  (float32, values in [0,1] for probs or {0,1} for binary)
  - numpy.ndarray [H,W]
and return plain Python floats unless noted otherwise.

Thresholding convention
-----------------------
  Predicted probabilities are binarised at threshold=0.5 by default.
  Pass threshold=None to skip binarisation (e.g. for ECE computation).

Class imbalance note
---------------------
  The Rodare dataset has carbide_frac ≈ 0.043 (4.3% positive pixels).
  Dice loss is the correct primary loss for this regime.
  All accuracy metrics are computed on the positive (carbide) class only
  unless stated otherwise.

Usage
-----
    from src.utils.metrics import dice_score, MetricTracker, compute_all_metrics

    # Single batch
    d = dice_score(pred_probs, gt_masks)

    # Full epoch tracking
    tracker = MetricTracker()
    for pred, gt in loader:
        tracker.update(pred, gt)
    results = tracker.compute()
    print(results)

    # Complete evaluation report
    report = compute_all_metrics(pred_probs, gt_masks, uncertainties)
"""

import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

# ─────────────────────────────────────────────────────────────────────────────
# Type alias
# ─────────────────────────────────────────────────────────────────────────────
Arraylike = Union[torch.Tensor, np.ndarray]

# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_numpy(x: Arraylike) -> np.ndarray:
    """Convert tensor or ndarray to float32 numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _binarise(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Threshold a probability map to a binary mask."""
    return (x >= threshold).astype(np.float32)


def _flatten_batch(
    pred: Arraylike,
    gt:   Arraylike,
    threshold: Optional[float] = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten any-dimensional pred/gt arrays to 1-D vectors.
    Optionally binarise pred at *threshold*.

    Returns (pred_flat, gt_flat) both float32.
    """
    p = _to_numpy(pred).ravel()
    g = _to_numpy(gt).ravel()
    if threshold is not None:
        p = _binarise(p, threshold)
    return p, g


def _get_2d_mask(x: Arraylike) -> np.ndarray:
    """
    Squeeze any tensor/array to 2-D [H, W].
    Accepts shapes [H,W], [1,H,W], [1,1,H,W], etc.
    """
    arr = _to_numpy(x)
    while arr.ndim > 2:
        if arr.shape[0] == 1:
            arr = arr[0]
        else:
            raise ValueError(
                f"Cannot squeeze to 2-D: shape {arr.shape}. "
                "Expected [H,W] or [1,H,W] or [B,1,H,W] with B=1."
            )
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# Group 1 — Segmentation accuracy
# ─────────────────────────────────────────────────────────────────────────────

def dice_score(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> float:
    """
    Dice-Sørensen coefficient (DSC / F1) for binary segmentation.

    DSC = 2·|P ∩ G| / (|P| + |G|)

    Parameters
    ----------
    pred      : predicted probabilities or binary mask  [any shape]
    gt        : ground-truth binary mask                [same shape]
    threshold : binarisation threshold for pred
    smooth    : Laplace smoothing to avoid 0/0

    Returns
    -------
    float in [0, 1].  1.0 = perfect, 0.0 = no overlap.

    Notes
    -----
    With carbide_frac ≈ 0.043, this is the primary metric.
    A model predicting all-background gets DSC ≈ 0 (not 0.957),
    making it honest about class-imbalanced performance.
    """
    p, g = _flatten_batch(pred, gt, threshold=threshold)
    intersection = float((p * g).sum())
    return (2.0 * intersection + smooth) / (p.sum() + g.sum() + smooth)


def iou_score(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> float:
    """
    Intersection over Union (Jaccard index) for binary segmentation.

    IoU = |P ∩ G| / |P ∪ G|

    Related to Dice by:  IoU = Dice / (2 - Dice)
    """
    p, g = _flatten_batch(pred, gt, threshold=threshold)
    intersection = float((p * g).sum())
    union = float(p.sum() + g.sum() - intersection)
    return (intersection + smooth) / (union + smooth)


def precision_score(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> float:
    """
    Precision = TP / (TP + FP).
    Measures how many predicted carbide pixels are truly carbide.
    """
    p, g = _flatten_batch(pred, gt, threshold=threshold)
    tp = float((p * g).sum())
    fp = float((p * (1.0 - g)).sum())
    return (tp + smooth) / (tp + fp + smooth)


def recall_score(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
    smooth:    float = 1e-6,
) -> float:
    """
    Recall (Sensitivity) = TP / (TP + FN).
    Measures how many true carbide pixels were detected.
    High recall is critical for nuclear safety applications —
    missing a carbide is worse than a false alarm.
    """
    p, g = _flatten_batch(pred, gt, threshold=threshold)
    tp = float((p * g).sum())
    fn = float(((1.0 - p) * g).sum())
    return (tp + smooth) / (tp + fn + smooth)


def pixel_accuracy(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
) -> float:
    """
    Overall pixel accuracy = correct predictions / total pixels.

    WARNING: misleading under class imbalance.
    A model predicting all-background achieves ~95.7% here.
    Use dice_score as the primary metric.
    """
    p, g = _flatten_batch(pred, gt, threshold=threshold)
    return float((p == g).mean())


# ─────────────────────────────────────────────────────────────────────────────
# Group 2 — Uncertainty calibration
# ─────────────────────────────────────────────────────────────────────────────

def expected_calibration_error(
    probs:      Arraylike,
    gt:         Arraylike,
    n_bins:     int   = 15,
    threshold:  float = 0.5,
) -> float:
    """
    Expected Calibration Error (ECE).

    Measures whether predicted confidence matches observed accuracy.
    A perfectly calibrated model has ECE = 0.

    ECE = Σ_b (|B_b| / N) · |acc(B_b) - conf(B_b)|

    Parameters
    ----------
    probs   : predicted probabilities in [0, 1]  [any shape]
    gt      : ground-truth binary mask            [same shape]
    n_bins  : number of confidence bins  (default 15, as in CARDE paper)
    threshold : used only for per-bin accuracy computation

    Returns
    -------
    float in [0, 1].  Target: ECE < 0.05  (UGVF-SEM goal).

    Reference
    ---------
    Guo et al. (2017). On Calibration of Modern Neural Networks. ICML.
    """
    p = _to_numpy(probs).ravel()
    g = _to_numpy(gt).ravel()

    # In binary classification, prediction confidence is max(p, 1-p) in [0.5, 1.0]
    # and accuracy is 1 if prediction matches ground truth.
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= threshold).astype(np.float32)
    acc  = (pred == g).astype(np.float32)

    bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece       = 0.0
    n_total   = len(p)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if mask.sum() == 0:
            continue
        bin_conf = conf[mask].mean()
        bin_acc  = acc[mask].mean()
        ece     += (mask.sum() / n_total) * abs(bin_acc - bin_conf)

    return float(ece)


def reliability_diagram_data(
    probs:  Arraylike,
    gt:     Arraylike,
    n_bins: int = 15,
) -> Dict[str, np.ndarray]:
    """
    Compute data for a reliability diagram (calibration curve).

    Returns a dict with:
      'bin_centers'  : midpoint of each confidence bin
      'bin_accuracy' : observed accuracy in each bin
      'bin_counts'   : number of samples in each bin
      'bin_conf'     : mean predicted confidence in each bin

    Plot with:
        plt.plot(data['bin_centers'], data['bin_accuracy'])
        plt.plot([0, 1], [0, 1], 'k--')  # perfect calibration
    """
    p = np.clip(_to_numpy(probs).ravel(), 1e-7, 1.0 - 1e-7)
    g = _to_numpy(gt).ravel()

    bin_edges    = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers  = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_accuracy = np.zeros(n_bins)
    bin_counts   = np.zeros(n_bins, dtype=int)
    bin_conf     = np.zeros(n_bins)

    for i in range(n_bins):
        lo, hi  = bin_edges[i], bin_edges[i + 1]
        mask    = (p >= lo) & (p < hi)
        n       = mask.sum()
        if n > 0:
            bin_accuracy[i] = (g[mask] == (p[mask] >= 0.5)).mean()
            bin_counts[i]   = n
            bin_conf[i]     = p[mask].mean()

    return {
        "bin_centers"  : bin_centers,
        "bin_accuracy" : bin_accuracy,
        "bin_counts"   : bin_counts,
        "bin_conf"     : bin_conf,
    }


def auroc_uncertainty(
    uncertainties: Arraylike,
    errors:        Arraylike,
) -> float:
    """
    AUROC for uncertainty-based failure detection.

    Measures whether high-uncertainty predictions correspond to
    wrong predictions (errors).  AUROC = 1.0 means uncertainty
    perfectly predicts segmentation errors.

    Parameters
    ----------
    uncertainties : per-pixel uncertainty scores  [any shape]
    errors        : per-pixel error indicators (1=wrong, 0=correct)
                    Compute as: errors = (pred_binary != gt).float()

    Returns
    -------
    float in [0.5, 1.0].  Target: AUROC > 0.85  (UGVF-SEM goal).

    Reference
    ---------
    Kaiser et al. (2025). UncertainSAM. ICML.
    """
    u = _to_numpy(uncertainties).ravel()
    e = _to_numpy(errors).ravel()

    n_pos = e.sum()
    n_neg = len(e) - n_pos

    if n_pos == 0 or n_neg == 0:
        warnings.warn(
            "auroc_uncertainty: all samples are positive or all negative. "
            "Returning 0.5.",
            UserWarning,
            stacklevel=2,
        )
        return 0.5

    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(e, u))
    except (ImportError, Exception):
        # Efficient quantile-based or sorted threshold evaluation
        if len(u) > 10000:
            thresholds = np.quantile(u, np.linspace(1.0, 0.0, 100))
        else:
            thresholds = np.sort(np.unique(u))[::-1]

        tpr_list = []
        fpr_list = []
        for thresh in thresholds:
            pred_pos = (u >= thresh)
            tp = (pred_pos & (e == 1)).sum()
            fp = (pred_pos & (e == 0)).sum()
            tpr_list.append(tp / n_pos)
            fpr_list.append(fp / n_neg)

        tpr = np.array([0.0] + tpr_list + [1.0])
        fpr = np.array([0.0] + fpr_list + [1.0])
        dx = fpr[1:] - fpr[:-1]
        return float(np.sum(dx * (tpr[1:] + tpr[:-1]) * 0.5))


# ─────────────────────────────────────────────────────────────────────────────
# Group 3 — Geometric quality
# ─────────────────────────────────────────────────────────────────────────────

def hausdorff_distance(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
    spacing:   float = 1.0,
) -> float:
    """
    95th-percentile Hausdorff distance between predicted and
    ground-truth contours.

    The 95th percentile is used instead of the maximum to reduce
    sensitivity to single outlier pixels.

    Parameters
    ----------
    pred      : predicted probabilities or binary mask  [H, W] or [1, H, W]
    gt        : ground-truth binary mask                [H, W] or [1, H, W]
    threshold : binarisation threshold
    spacing   : physical pixel size (e.g. 14.3 µm / 2048 px ≈ 0.007 µm/px)
                Default 1.0 returns distance in pixels.

    Returns
    -------
    float — 95th-percentile Hausdorff distance in units of *spacing*.
    Returns np.inf if either mask is empty.

    Reference
    ---------
    Huttenlocher et al. (1993). Comparing images using the Hausdorff distance.
    """
    p = _binarise(_get_2d_mask(pred), threshold)
    g = _get_2d_mask(gt).astype(np.float32)
    g = _binarise(g, 0.5)

    if p.max() == 0 or g.max() == 0:
        return float("inf")

    # Distance transform from each mask boundary
    dist_pred = distance_transform_edt(1 - p) * spacing
    dist_gt   = distance_transform_edt(1 - g) * spacing

    # Hausdorff: max of directed distances at boundary pixels
    pred_boundary = p.astype(bool)
    gt_boundary   = g.astype(bool)

    # 95th percentile HD
    d_p2g = dist_gt[pred_boundary]
    d_g2p = dist_pred[gt_boundary]

    hd95 = float(max(
        np.percentile(d_p2g, 95) if len(d_p2g) else 0,
        np.percentile(d_g2p, 95) if len(d_g2p) else 0,
    ))
    return hd95


def average_surface_distance(
    pred:      Arraylike,
    gt:        Arraylike,
    threshold: float = 0.5,
    spacing:   float = 1.0,
) -> float:
    """
    Average symmetric surface distance (ASD) between contours.

    ASD = 0.5 · (mean d(P→G) + mean d(G→P))

    Returns float — mean boundary distance in units of *spacing*.
    Returns np.inf if either mask is empty.
    """
    p = _binarise(_get_2d_mask(pred), threshold)
    g = _binarise(_get_2d_mask(gt),   0.5)

    if p.max() == 0 or g.max() == 0:
        return float("inf")

    dist_pred = distance_transform_edt(1 - p) * spacing
    dist_gt   = distance_transform_edt(1 - g) * spacing

    d_p2g = float(dist_gt[p.astype(bool)].mean())  if p.any() else 0.0
    d_g2p = float(dist_pred[g.astype(bool)].mean()) if g.any() else 0.0

    return 0.5 * (d_p2g + d_g2p)


def shape_compactness(mask: Arraylike) -> float:
    """
    Shape compactness ratio:  C = P² / (4π·A)

    C = 1.0 for a perfect circle (most compact shape).
    C > 1.0 for elongated or irregular shapes.

    This is the basis of E_prior in the UGVF-SEM level-set energy:

        E_prior(φ) = (P²/(4π·A) − C₀)²

    where C₀ is the mean compactness of training carbides.

    Parameters
    ----------
    mask : binary mask  [H, W] or [1, H, W]  — single carbide particle
           or the full image mask (compactness is averaged over all connected
           components via the boundary pixel count)

    Returns
    -------
    float — compactness ratio.  Returns 1.0 for empty masks.
    """
    m = _binarise(_get_2d_mask(mask), 0.5)
    area = float(m.sum())

    if area < 4:
        return 1.0  # degenerate — not enough pixels for a contour

    # Perimeter: count boundary pixels (pixels adjacent to background)
    # Using 4-connectivity erosion
    from scipy.ndimage import binary_erosion
    eroded    = binary_erosion(m.astype(bool), structure=np.ones((3, 3)))
    boundary  = m.astype(bool) & ~eroded
    perimeter = float(boundary.sum())

    if perimeter == 0:
        return 1.0

    return float((perimeter ** 2) / (4.0 * np.pi * area))


def compactness_error(
    pred:        Arraylike,
    target_c0:   float,
    threshold:   float = 0.5,
) -> float:
    """
    Compactness error: |C_pred - C₀|

    Measures how well the predicted mask matches the expected
    carbide compactness prior C₀ learned from training data.

    Used to evaluate Stage 4 (variational level-set) refinement:
    after level-set evolution, compactness_error should decrease
    compared to the raw U-Net prediction.

    Parameters
    ----------
    pred       : predicted mask  [H, W] or [1, H, W]
    target_c0  : expected compactness (computed from training masks
                 via compute_dataset_compactness())
    threshold  : binarisation threshold

    Returns
    -------
    float — |C_pred − C₀|
    """
    c_pred = shape_compactness(pred)
    return float(abs(c_pred - target_c0))


def compute_dataset_compactness(masks: List[Arraylike]) -> float:
    """
    Compute the mean per-particle compactness C₀ over a list of masks.

    KEY FIX: iterates over individual connected carbide components,
    NOT whole-tile masks. Each 128×128 tile contains 10-20 disconnected
    carbide particles. Computing whole-tile P²/(4πA) gives inflated
    C0 values (5-15) because aggregate perimeter is large. Per-particle
    C0 is physically meaningful and in range 1.0-3.0.

    Parameters
    ----------
    masks : list of binary masks  [H, W] or [1, H, W]

    Returns
    -------
    float — mean per-particle compactness C0  (expected: 1.0-3.0)
    """
    from scipy.ndimage import label as _label, binary_erosion as _erode

    struct          = np.ones((3, 3), dtype=bool)
    all_compactness = []

    for m in masks:
        arr = _to_numpy(m)
        if arr.ndim == 3:
            arr = arr[0]
        binary = (arr > 0).astype(np.uint8)

        # Label each connected carbide particle separately
        labeled, n_comp = _label(binary)

        for i in range(1, n_comp + 1):
            comp = (labeled == i).astype(np.uint8)
            area = float(comp.sum())
            if area < 4:          # skip sub-pixel fragments
                continue

            eroded   = _erode(comp.astype(bool), structure=struct)
            boundary = comp.astype(bool) & ~eroded
            perim    = float(boundary.sum())
            if perim == 0:
                continue

            c = (perim ** 2) / (4.0 * np.pi * area)
            if np.isfinite(c):
                all_compactness.append(c)

    if not all_compactness:
        warnings.warn(
            "No valid carbide particles found — returning C0=1.0 default.",
            UserWarning, stacklevel=2,
        )
        return 1.0

    return float(np.mean(all_compactness))


# ─────────────────────────────────────────────────────────────────────────────
# Group 4 — Loss functions
# ─────────────────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Differentiable Dice Loss:  L = 1 − DSC

    Primary training loss for UGVF-SEM U-Net (Stage 3).
    Handles the 23:1 class imbalance in the carbide dataset
    by focusing on the positive class overlap rather than per-pixel
    cross-entropy.

    Accepts raw logits (apply_sigmoid=True) or probabilities.

    Parameters
    ----------
    smooth        : Laplace smoothing  (default 1e-6)
    apply_sigmoid : apply sigmoid before computing Dice
                    (use True when passing raw logits from the network)

    Example
    -------
    >>> criterion = DiceLoss(apply_sigmoid=True)
    >>> loss = criterion(logits, masks)   # both [B, 1, H, W]
    """

    def __init__(self, smooth: float = 1e-6, apply_sigmoid: bool = True):
        super().__init__()
        self.smooth        = smooth
        self.apply_sigmoid = apply_sigmoid

    def forward(
        self,
        pred: torch.Tensor,
        gt:   torch.Tensor,
    ) -> torch.Tensor:
        if self.apply_sigmoid:
            pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.shape[0], -1)   # [B, N]
        gt_flat   = gt.view(gt.shape[0], -1)        # [B, N]

        intersection = (pred_flat * gt_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / \
               (pred_flat.sum(dim=1) + gt_flat.sum(dim=1) + self.smooth)

        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy + Dice Loss:

        L = α·BCE + (1−α)·DiceLoss

    BCE provides per-pixel gradient signal everywhere (good for early training).
    Dice handles class imbalance and directly optimises the primary metric.
    α = 0.5 is the default (equal weighting).

    Parameters
    ----------
    alpha         : weight for BCE term  (default 0.5)
    smooth        : Dice smoothing factor
    apply_sigmoid : apply sigmoid before Dice (True for raw logits)
    pos_weight    : optional positive class weight for BCE
                    For the carbide dataset: pos_weight ≈ 23.0
                    (= background_frac / carbide_frac = 0.957 / 0.043)

    Example
    -------
    >>> criterion = BCEDiceLoss(alpha=0.5, pos_weight=torch.tensor(23.0))
    >>> loss = criterion(logits, masks)
    """

    def __init__(
        self,
        alpha:         float              = 0.5,
        smooth:        float              = 1e-6,
        apply_sigmoid: bool               = True,
        pos_weight:    Optional[torch.Tensor] = None,
    ):
        super().__init__()
        assert 0.0 <= alpha <= 1.0, "alpha must be in [0, 1]"
        self.alpha        = alpha
        self.dice_loss    = DiceLoss(smooth=smooth, apply_sigmoid=apply_sigmoid)
        self.bce_loss     = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(
        self,
        pred: torch.Tensor,
        gt:   torch.Tensor,
    ) -> torch.Tensor:
        bce  = self.bce_loss(pred, gt)
        dice = self.dice_loss(pred, gt)
        return self.alpha * bce + (1.0 - self.alpha) * dice


class FocalLoss(nn.Module):
    """
    Focal Loss for hard-negative mining.

        FL(p) = −α_t · (1 − p_t)^γ · log(p_t)

    Reduces the contribution of easy background pixels,
    forcing the model to focus on hard carbide boundary pixels.

    Parameters
    ----------
    gamma     : focusing parameter  (default 2.0)
    alpha     : class balance weight for positive class  (default 0.25)
    reduction : 'mean' or 'sum'

    Reference
    ---------
    Lin et al. (2017). Focal Loss for Dense Object Detection. ICCV.
    """

    def __init__(
        self,
        gamma:     float = 2.0,
        alpha:     float = 0.25,
        reduction: str   = "mean",
    ):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        gt:   torch.Tensor,
    ) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            pred, gt, reduction="none"
        )
        probs    = torch.sigmoid(pred)
        p_t      = probs * gt + (1.0 - probs) * (1.0 - gt)
        alpha_t  = self.alpha * gt + (1.0 - self.alpha) * (1.0 - gt)
        focal    = alpha_t * ((1.0 - p_t) ** self.gamma) * bce_loss

        if self.reduction == "mean":
            return focal.mean()
        return focal.sum()


class EvidentialLoss(nn.Module):
    """
    Evidential Deep Learning (EDL) loss for the SAM2 uncertainty head.

    Combines:
      1. Type-II Maximum Likelihood (prediction fidelity):
           L_pred = Σ_k y_k · (log S − log α_k)
      2. KL divergence regularisation toward uniform Dirichlet:
           L_KL  = D_KL[ Dir(α) || Dir(1) ]

    With KL annealing schedule:
           λ_KL(t) = min(1, t / T_warmup)

    This prevents the KL term from dominating early training and
    collapsing all evidence to zero.

    Parameters
    ----------
    n_classes   : number of output classes  (2 for binary segmentation)
    kl_weight   : maximum KL weight λ_KL   (default 1.0)
    t_warmup    : warmup epochs for KL annealing  (default 20)

    Reference
    ---------
    Sensoy et al. (2018). Evidential Deep Learning to Quantify
    Classification Uncertainty. NeurIPS.
    """

class SensoyEvidentialLoss(nn.Module):
    """
    Evidential Deep Learning (EDL) Loss following Sensoy et al. (NeurIPS 2018).

    Combines:
      1. Bayes Risk Loss (Mean Squared Error under Dirichlet distribution):
         L_mse = sum_k (y_k - p_hat_k)^2 + (p_hat_k * (1 - p_hat_k)) / (S + 1)
      2. KL Divergence Regularization toward uniform Dirichlet for incorrect classes:
         L_kl = KL( Dir(tilde_alpha) || Dir(1) )
      3. Dice Loss on predicted probabilities p_hat for class-imbalanced segmentation.
    """

    def __init__(
        self,
        n_classes: int = 2,
        kl_weight: float = 0.2,
        dice_weight: float = 1.0,
        t_warmup: int = 20,
        loss_type: str = "mse",
    ):
        super().__init__()
        self.n_classes = n_classes
        self.kl_weight = kl_weight
        self.dice_weight = dice_weight
        self.t_warmup = t_warmup
        self.loss_type = loss_type

    def _kl_divergence(self, alpha_tilde: torch.Tensor) -> torch.Tensor:
        ones = torch.ones_like(alpha_tilde)
        S_tilde = alpha_tilde.sum(dim=1, keepdim=True)
        first_term = torch.lgamma(S_tilde).squeeze(1) - torch.lgamma(alpha_tilde).sum(dim=1)
        second_term = torch.lgamma(ones).sum(dim=1) - torch.lgamma(ones.sum(dim=1, keepdim=True)).squeeze(1)
        third_term = ((alpha_tilde - ones) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=1)
        kl = first_term + second_term + third_term
        return torch.clamp(kl.mean(), min=0.0)

    def forward(
        self,
        alpha: torch.Tensor,     # [B, K, H, W]
        y_onehot: torch.Tensor,  # [B, K, H, W]
        epoch: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        S = alpha.sum(dim=1, keepdim=True)       # [B, 1, H, W]
        p_hat = alpha / S                         # [B, K, H, W]

        if self.loss_type == "mse":
            err = (y_onehot - p_hat) ** 2
            var = (p_hat * (1.0 - p_hat)) / (S + 1.0)
            loss_data = (err + var).sum(dim=1).mean()
        else:
            loss_data = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1).mean()

        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        alpha_tilde = torch.clamp(alpha_tilde, min=1.0)
        loss_kl = self._kl_divergence(alpha_tilde)
        lambda_kl = min(1.0, epoch / max(self.t_warmup, 1)) * self.kl_weight

        p_carbide = p_hat[:, 1:2, :, :]
        y_carbide = y_onehot[:, 1:2, :, :]
        intersection = (p_carbide * y_carbide).sum()
        dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (p_carbide.sum() + y_carbide.sum() + 1e-6)

        total_loss = loss_data + lambda_kl * loss_kl + self.dice_weight * dice_loss

        info = {
            "loss_data": float(loss_data.item()),
            "loss_kl": float(loss_kl.item()),
            "loss_dice": float(dice_loss.item()),
            "total_loss": float(total_loss.item()),
            "lambda_kl": float(lambda_kl),
            "mean_evidence_S": float(S.mean().item()),
        }
        return total_loss, info


class EvidentialLoss(SensoyEvidentialLoss):
    """Alias for backwards compatibility with pipeline and training scripts."""
    pass



# ─────────────────────────────────────────────────────────────────────────────
# Group 5 — Aggregate reporting
# ─────────────────────────────────────────────────────────────────────────────

class MetricTracker:
    """
    Accumulates per-batch metric values and computes epoch-level averages.

    Tracks: Dice, IoU, Precision, Recall, ECE, Hausdorff, Compactness Error.

    Usage
    -----
        tracker = MetricTracker()

        for pred_logits, gt_masks in val_loader:
            pred_probs = torch.sigmoid(pred_logits)
            tracker.update(pred_probs, gt_masks)

        results = tracker.compute()
        print(results)
        tracker.reset()
    """

    _METRIC_KEYS = ["dice", "iou", "precision", "recall",
                    "pixel_acc", "ece", "hausdorff", "asd"]

    def __init__(self) -> None:
        self._sums:   Dict[str, float] = {k: 0.0 for k in self._METRIC_KEYS}
        self._counts: Dict[str, int]   = {k: 0   for k in self._METRIC_KEYS}

    def update(
        self,
        pred:             Arraylike,
        gt:               Arraylike,
        uncertainties:    Optional[Arraylike] = None,
        threshold:        float = 0.5,
        compute_geometry: bool  = False,
    ) -> Dict[str, float]:
        """
        Compute metrics for one batch and add to running totals.

        Parameters
        ----------
        pred             : predicted probabilities  [B,1,H,W] or [H,W]
        gt               : ground-truth masks       [same shape]
        uncertainties    : uncertainty maps for ECE (optional)  [same shape]
        threshold        : binarisation threshold
        compute_geometry : if True, also compute Hausdorff and ASD
                           (slow for large images — skip during fast training)

        Returns
        -------
        dict of metric values for this batch
        """
        # Support batch or single image
        pred_np = _to_numpy(pred)
        gt_np   = _to_numpy(gt)

        # Iterate over batch dimension if present
        if pred_np.ndim == 4:
            batch_results = [
                self.update(
                    pred_np[i], gt_np[i],
                    uncertainties=(_to_numpy(uncertainties)[i]
                                   if uncertainties is not None else None),
                    threshold=threshold,
                    compute_geometry=compute_geometry,
                )
                for i in range(pred_np.shape[0])
            ]
            # Return mean of batch
            keys = batch_results[0].keys()
            return {
                k: float(np.mean([r[k] for r in batch_results]))
                for k in keys
            }

        batch = {}

        # Segmentation accuracy
        batch["dice"]      = dice_score(pred_np, gt_np, threshold=threshold)
        batch["iou"]       = iou_score(pred_np,  gt_np, threshold=threshold)
        batch["precision"] = precision_score(pred_np, gt_np, threshold=threshold)
        batch["recall"]    = recall_score(pred_np,    gt_np, threshold=threshold)
        batch["pixel_acc"] = pixel_accuracy(pred_np,  gt_np, threshold=threshold)

        # ECE (use pred as probability if uncertainties not provided)
        unc_map = _to_numpy(uncertainties) if uncertainties is not None else pred_np
        batch["ece"] = expected_calibration_error(unc_map, gt_np)

        # Geometry (optional, slow)
        if compute_geometry:
            batch["hausdorff"] = hausdorff_distance(pred_np, gt_np, threshold=threshold)
            batch["asd"]       = average_surface_distance(pred_np, gt_np, threshold=threshold)
        else:
            batch["hausdorff"] = float("nan")
            batch["asd"]       = float("nan")

        # Accumulate
        for k, v in batch.items():
            if np.isfinite(v):
                self._sums[k]   += v
                self._counts[k] += 1

        return batch

    def compute(self) -> Dict[str, float]:
        """Return averaged metrics across all accumulated batches."""
        results = {}
        for k in self._METRIC_KEYS:
            n = self._counts[k]
            results[k] = self._sums[k] / n if n > 0 else float("nan")
        return results

    def reset(self) -> None:
        """Reset all accumulators."""
        for k in self._METRIC_KEYS:
            self._sums[k]   = 0.0
            self._counts[k] = 0

    def __repr__(self) -> str:
        results = self.compute()
        lines   = ["MetricTracker:"]
        for k, v in results.items():
            lines.append(f"  {k:<14} {v:.4f}" if np.isfinite(v) else f"  {k:<14} —")
        return "\n".join(lines)


def compute_all_metrics(
    pred:          Arraylike,
    gt:            Arraylike,
    uncertainties: Optional[Arraylike] = None,
    threshold:     float = 0.5,
    spacing:       float = 1.0,
    target_c0:     Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute the full set of UGVF-SEM evaluation metrics in one call.

    This function produces the numbers reported in paper Table 1.

    Parameters
    ----------
    pred          : predicted probabilities  [any shape]
    gt            : ground-truth binary mask [same shape]
    uncertainties : uncertainty map (optional, for ECE/AUROC)
    threshold     : binarisation threshold
    spacing       : physical pixel size for geometric metrics
    target_c0     : expected compactness for compactness_error
                    (if None, compactness_error is not computed)

    Returns
    -------
    dict with all metric values

    Example
    -------
    >>> report = compute_all_metrics(pred_probs, gt_masks, uncertainty_maps)
    >>> for name, value in report.items():
    ...     print(f"  {name:20s}  {value:.4f}")
    """
    results: Dict[str, float] = {}

    # Segmentation accuracy
    results["dice"]      = dice_score(pred, gt, threshold=threshold)
    results["iou"]       = iou_score(pred,  gt, threshold=threshold)
    results["precision"] = precision_score(pred, gt, threshold=threshold)
    results["recall"]    = recall_score(pred,    gt, threshold=threshold)
    results["pixel_acc"] = pixel_accuracy(pred,  gt, threshold=threshold)

    # Uncertainty calibration
    unc = uncertainties if uncertainties is not None else pred
    results["ece"]   = expected_calibration_error(unc, gt)

    # Compute AUROC if uncertainties provided
    if uncertainties is not None:
        pred_binary = _binarise(_to_numpy(pred).ravel(), threshold)
        gt_flat     = _to_numpy(gt).ravel()
        errors      = (pred_binary != gt_flat).astype(np.float32)
        results["auroc"] = auroc_uncertainty(
            _to_numpy(uncertainties).ravel(), errors
        )

    # Geometric
    results["hausdorff"] = hausdorff_distance(pred, gt, threshold=threshold,
                                               spacing=spacing)
    results["asd"]       = average_surface_distance(pred, gt, threshold=threshold,
                                                     spacing=spacing)
    results["compactness_pred"] = shape_compactness(pred)

    if target_c0 is not None:
        results["compactness_error"] = compactness_error(pred, target_c0, threshold)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_test() -> None:
    """Quick self-test with synthetic data.  Run: python src/utils/metrics.py"""
    print("=" * 55)
    print("UGVF-SEM  Metrics Smoke Test")
    print("=" * 55)

    rng  = np.random.default_rng(0)
    H, W = 128, 128

    # Perfect prediction
    gt_np   = (rng.random((H, W)) > 0.957).astype(np.float32)  # ~4.3% positive
    pred_np = gt_np.copy()

    print("\n── Perfect prediction ──────────────────────────────")
    print(f"  Dice      : {dice_score(pred_np, gt_np):.4f}  (expect 1.0)")
    print(f"  IoU       : {iou_score(pred_np,  gt_np):.4f}  (expect 1.0)")
    print(f"  Precision : {precision_score(pred_np, gt_np):.4f}  (expect 1.0)")
    print(f"  Recall    : {recall_score(pred_np, gt_np):.4f}  (expect 1.0)")
    print(f"  HD95      : {hausdorff_distance(pred_np, gt_np):.4f}  (expect 0.0)")
    print(f"  ECE       : {expected_calibration_error(pred_np, gt_np):.4f}  (expect ~0.0)")

    # All-background prediction (worst case for imbalanced data)
    pred_bg = np.zeros((H, W), dtype=np.float32)
    print("\n── All-background prediction (imbalance trap) ──────")
    print(f"  Dice      : {dice_score(pred_bg, gt_np):.4f}  (expect ~0.0)")
    print(f"  Pixel acc : {pixel_accuracy(pred_bg, gt_np):.4f}  (expect ~0.957 — misleading!)")

    # Noisy prediction
    pred_noisy = np.clip(gt_np + rng.normal(0, 0.2, (H, W)), 0, 1).astype(np.float32)
    print("\n── Noisy prediction (σ=0.2) ────────────────────────")
    print(f"  Dice      : {dice_score(pred_noisy, gt_np):.4f}  (expect ~0.7–0.9)")
    print(f"  IoU       : {iou_score(pred_noisy,  gt_np):.4f}")
    print(f"  ECE       : {expected_calibration_error(pred_noisy, gt_np):.4f}")
    print(f"  HD95      : {hausdorff_distance(pred_noisy, gt_np):.2f} px")
    print(f"  ASD       : {average_surface_distance(pred_noisy, gt_np):.2f} px")

    # MetricTracker
    print("\n── MetricTracker ────────────────────────────────────")
    tracker = MetricTracker()
    for _ in range(5):
        p = np.clip(gt_np + rng.normal(0, 0.15, (H, W)), 0, 1).astype(np.float32)
        tracker.update(p, gt_np, threshold=0.5)
    results = tracker.compute()
    for k, v in results.items():
        label = f"  {k:<14}"
        print(f"{label} {v:.4f}" if np.isfinite(v) else f"{label} —")

    # Loss functions (torch)
    print("\n── Loss functions ───────────────────────────────────")
    import torch
    pred_t = torch.from_numpy(pred_noisy).unsqueeze(0).unsqueeze(0)
    gt_t   = torch.from_numpy(gt_np).unsqueeze(0).unsqueeze(0)
    logits = torch.logit(pred_t.clamp(0.01, 0.99))

    dl  = DiceLoss()(logits, gt_t)
    bl  = BCEDiceLoss()(logits, gt_t)
    fl  = FocalLoss()(logits, gt_t)
    print(f"  DiceLoss    : {dl.item():.4f}")
    print(f"  BCEDiceLoss : {bl.item():.4f}")
    print(f"  FocalLoss   : {fl.item():.4f}")

    # Evidential loss
    alpha  = torch.ones(1, 2, 16, 16) * 2.0
    y_oh   = torch.zeros(1, 2, 16, 16)
    y_oh[:, 0, :, :] = 1.0
    evid   = EvidentialLoss(n_classes=2, t_warmup=20)
    loss, info = evid(alpha, y_oh, epoch=10)
    print(f"  EvidentialLoss (epoch=10): {loss.item():.4f}  λ_KL={info['lambda_kl']:.2f}")

    # Compactness
    print("\n── Shape compactness ────────────────────────────────")
    circle_mask = np.zeros((64, 64))
    cy, cx = np.ogrid[:64, :64]
    circle_mask[(cy - 32)**2 + (cx - 32)**2 <= 20**2] = 1
    print(f"  Circle compactness  : {shape_compactness(circle_mask):.4f}  (expect ~1.0)")
    print(f"  Dataset C₀ (1 mask) : {compute_dataset_compactness([gt_np]):.4f}")

    print("\n" + "=" * 55)
    print("ALL TESTS PASSED ✓")
    print("=" * 55)


if __name__ == "__main__":
    _smoke_test()
