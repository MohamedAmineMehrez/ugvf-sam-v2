"""EXPERIMENT-NATIVE-SW: SAM2 at NATIVE resolution via sliding window (standalone).

Background
----------
Two protocols already failed: 128x128 tiles (carbides ~1% of canvas, below
SAM2's objectness prior) and full-image resize to 1024x1024 (carbides shrunk
to a few px, below the mask decoder's effective resolution). Hypothesis: SAM2
works only when carbides are ~30-300 px objects on a ~1024 canvas. This script
tests that by running SAM2 on 1024x1024 crops of the ORIGINAL-resolution image
(no downsampling), plus a 2x upscaled variant for the smallest carbides.

Runs
----
  A. sam2_zero_shot + native 1024-window + prompting v1 (Sauvola boxes)
  B. sam2_zero_shot + native 1024-window + prompting v2 (boxes + neg points)
  C. sam2_zero_shot + 2x UPSCALED image + prompting v2 (3 test images only)
  D. sam2_finetuned (existing checkpoint) + native 1024-window + prompting v2

Constraints honored: standalone script; does NOT modify src/stage1_yolo/, the
tiled dataset, or the existing pipeline. Reuses Sauvola code and
sam2_wrapper.py by import/wrapping only (no edits).

Usage
-----
  .venv311\\Scripts\\python.exe scripts/exp_sam2_native_sw.py            # everything
  .venv311\\Scripts\\python.exe scripts/exp_sam2_native_sw.py --scale-only  # Step 0 only
  .venv311\\Scripts\\python.exe scripts/exp_sam2_native_sw.py --runs A B    # subset

Outputs (under experiments/exp_native_sw/)
  results.csv, scale_stats.csv, scale_stats.md, overlays/*.png,
  probs/*.npy, REPORT.md
"""

# ===========================================================================
# CONFIG BLOCK (all knobs here — edit values, not code, per experiment spec)
# ===========================================================================
CONFIG = dict(
    WINDOW=1024,            # sliding-window size (px, native scale, no resize)
    STRIDE=512,             # 50% overlap
    SAUVOLA_WS=51,          # Sauvola half-window (best val sweep: ws=51, k=0.1)
    SAUVOLA_K=0.1,
    MIN_BOX_AREA=20,        # min Sauvola component area (px) for a box prompt
    MAX_BOXES_PER_WINDOW=60,  # runtime guard: keep largest-K boxes (<1h target)
    PROB_THRESH=0.5,        # stitch threshold
    UPSCALE_FACTOR=2.0,     # run C upscale
    SMALL_MAX=30,           # object size classes (GT component area, px)
    MEDIUM_MAX=200,         #   small <30, medium 30-200, large >200
    OBJECT_IOU=0.5,         # object recall threshold
    CORNER_INSET=8,         # v2 fixed negative points inset from window corners
    DEVICE="cuda",          # "cuda" or "cpu" (falls back to cpu if no GPU)
    # 3 test images = first file of 3 unique hold-out scenes (pairs share masks)
    TEST_STEMS=["WD6mm_31", "WD6mm_33", "WD6mm_35"],
    SAM2_CKPT="models/sam2/sam2.1_hiera_large.pt",
    SAM2_CFG="models/sam2/sam2.1_hiera_large.yaml",
    SAM2_FT_CKPT="experiments/baselines/checkpoints/sam2_finetuned/best_model.pt",
    TRAIN_IMG_DIR="data/cloud/preprocessed/images",
    TRAIN_LBL_DIR="data/cloud/preprocessed/labels",
    HOLDOUT_DIR="data/cloud/preprocessed/hold-out",
    OUT_DIR="experiments/exp_native_sw",
    # 128-tile prior numbers (experiments/baselines/table2_draft.csv, per-tile
    # means over 192 test tiles) copied for the comparison table.
    PRIOR_128={
        "sam2_zero_shot": dict(Dice=0.5609, IoU=0.4776),
        "sam2_finetuned": dict(Dice=0.6734, IoU=0.5506),
    },
)

# ---------------------------------------------------------------------------
import argparse
import csv
import hashlib
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
log = logging.getLogger("exp_native_sw")

from src.baselines.sauvola import SauvolaThreshold  # noqa: E402
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper, _sem_to_rgb_numpy  # noqa: E402

C = CONFIG
OUT = Path(C["OUT_DIR"])
(OUT / "overlays").mkdir(parents=True, exist_ok=True)
(OUT / "probs").mkdir(parents=True, exist_ok=True)


# ===========================================================================
# I/O helpers
# ===========================================================================
def load_gray_u8(path):
    import tifffile
    a = tifffile.imread(str(path)).astype(np.float32)
    if a.max() <= 1.0:  # already normalised float
        a = a * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def load_mask_01(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 0).astype(np.uint8)


def unique_scenes(img_dir, lbl_dir):
    """Deduplicate whole images by mask md5 (SE2/InLens pairs share a mask).

    Returns list of (img_path, lbl_path, stem) with one entry per unique scene.
    """
    pairs, seen = [], set()
    for img in sorted(Path(img_dir).glob("*.tif")):
        stem = img.stem
        # label convention: <stem>_label.png (fallback: numeric-id match)
        lbl = Path(lbl_dir) / f"{stem}_label.png"
        if not lbl.exists():
            num = "".join(ch for ch in stem if ch.isdigit())
            cands = [p for p in Path(lbl_dir).glob("*.png") if p.stem.endswith(num)]
            lbl = cands[0] if cands else None
        if lbl is None or not lbl.exists():
            continue
        h = hashlib.md5(open(lbl, "rb").read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        pairs.append((img, lbl, stem))
    return pairs


def load_test_images():
    items = []
    for stem in C["TEST_STEMS"]:
        img = Path(C["HOLDOUT_DIR"]) / f"{stem}.tif"
        lbl = Path(C["HOLDOUT_DIR"]) / f"{stem}_label.png"
        items.append((stem, load_gray_u8(img), load_mask_01(lbl)))
    return items


# ===========================================================================
# Step 0 — scale diagnosis
# ===========================================================================
def cc_sizes(mask01):
    lab, n = ndimage.label(mask01 > 0)
    if n == 0:
        return np.array([], dtype=np.int64)
    return np.bincount(lab.ravel())[1:]


def step0_scale_stats():
    log.info("Step 0: scale diagnosis over unique train scenes …")
    scenes = unique_scenes(C["TRAIN_IMG_DIR"], C["TRAIN_LBL_DIR"])
    log.info("  unique train scenes: %d", len(scenes))
    dims, all_sizes, per_img = [], [], []
    for img_p, lbl_p, stem in scenes:
        img = load_gray_u8(img_p)
        m = load_mask_01(lbl_p)
        assert img.shape == m.shape, (stem, img.shape, m.shape)
        dims.append(img.shape)
        s = cc_sizes(m)
        all_sizes.append(s)
        per_img.append(dict(stem=stem, h=img.shape[0], w=img.shape[1],
                            n=s.size, frac=(m > 0).mean()))
    sizes = np.concatenate(all_sizes)
    Hs = np.array([d[0] for d in dims], dtype=float)
    Ws = np.array([d[1] for d in dims], dtype=float)

    # Protocol scale factors (area multipliers on native px areas).
    # (a) 128-tile = native crops, no resize  -> factor 1.
    # (b) full-image resize to 1024x1024      -> (1024*1024)/(H*W) per image.
    # (c) native 1024-window                  -> factor 1.
    # (d) 2x upscaled                         -> factor 4.
    f_b = (1024.0 * 1024.0) / (Hs * Ws)
    protos = {
        "a_128_tile": np.ones_like(f_b),
        "b_resize1024": f_b,
        "c_native_window": np.ones_like(f_b),
        "d_2x_upscaled": np.full_like(f_b, 4.0),
    }
    rows = [("protocol", "area_factor_mean", "frac_carbides_below_15px",
             "min_px", "median_px", "max_px")]
    frac_below = {}
    # per-image factors -> apply each image's factor to its own carbides
    for name, f in protos.items():
        scaled = np.concatenate([s * fi for s, fi in zip(all_sizes, f)])
        fb = float((scaled < 15).mean()) if scaled.size else 0.0
        frac_below[name] = fb
        rows.append((name, round(float(f.mean()), 4), round(fb, 4),
                     round(float(scaled.min()), 2) if scaled.size else 0.0,
                     round(float(np.median(scaled)), 2) if scaled.size else 0.0,
                     round(float(scaled.max()), 1) if scaled.size else 0.0))
    with open(OUT / "scale_stats.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["# per-image"])
        w.writerow(["stem", "H", "W", "n_carbides", "carbide_frac"])
        for r in per_img:
            w.writerow([r["stem"], r["h"], r["w"], r["n"], round(r["frac"], 5)])
        w.writerow(["# protocol summary"])
        w.writerow(list(rows[0]))
        for r in rows[1:]:
            w.writerow(list(r))

    md = ["# Step 0 — scale statistics", "",
          f"Unique train scenes: {len(scenes)} (deduped by mask md5; "
          "SE2/InLens pairs share a mask).",
          f"Image dims: {sorted(set(dims))} (H x W).",
          f"GT carbide components total: {sizes.size}; "
          f"area px min/med/max = {sizes.min()}/{np.median(sizes):.0f}/{sizes.max()}.",
          "",
          "| protocol | area factor (mean) | scaled min/med/max px | "
          "frac carbides < 15 px |",
          "|---|---|---|---|"]
    for r in rows[1:]:
        md.append(f"| {r[0]} | {r[1]} | {r[3]}/{r[4]}/{r[5]} | **{r[2]}** |")
    md += ["",
           "Notes:",
           "- (a) 128-tile = native 128x128 crops (no resize): px sizes unchanged, "
           "but each carbide covers a larger canvas fraction; failure mode is "
           "objectness/context, not px size.",
           "- (b) full-image resize to 1024x1024 shrinks areas by ~0.37x; "
           f"{frac_below['b_resize1024']:.1%} of carbides fall below 15 px — "
           "predicts failure before running anything.",
           "- (c) native window preserves px sizes exactly.",
           "- (d) 2x upscale quadruples areas; residual <15px fraction "
           f"{frac_below['d_2x_upscaled']:.1%} bounds the small-carbide problem."]
    (OUT / "scale_stats.md").write_text("\n".join(md) + "\n")
    log.info("  total carbides=%d min/med/max=%d/%.0f/%d", sizes.size,
             sizes.min(), np.median(sizes), sizes.max())
    for r in rows[1:]:
        log.info("  %-15s factor=%s frac<15px=%s", r[0], r[1], r[2])
    return {"n_scenes": len(scenes), "dims": sorted(set(dims)),
            "n": int(sizes.size), "min": int(sizes.min()),
            "median": float(np.median(sizes)), "max": int(sizes.max()),
            "frac_below_15": frac_below}


# ===========================================================================
# Sliding window + stitching
# ===========================================================================
def window_positions(H, W, win, stride):
    ys = list(range(0, max(H - win, 0) + 1, stride))
    xs = list(range(0, max(W - win, 0) + 1, stride))
    if ys[-1] + win < H:
        ys.append(H - win)
    if xs[-1] + win < W:
        xs.append(W - win)
    if H <= win:
        ys = [0]
    if W <= win:
        xs = [0]
    return [(y, x) for y in ys for x in xs]


def pad_reflect(img, win):
    """Pad by reflection if smaller than window; never downscale."""
    H, W = img.shape[:2]
    ph, pw = max(0, win - H), max(0, win - W)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    return img, (H, W)


# ===========================================================================
# Sauvola prompting
# ===========================================================================
_sauvola = SauvolaThreshold(window_size=C["SAUVOLA_WS"], k=C["SAUVOLA_K"])


def sauvola_boxes(window_u8):
    """Run Sauvola fallback on a window -> box prompts + component stats.

    INPUT SCALE (load-bearing detail): the repo's own Sauvola evaluation
    (scripts/baselines/evaluate_all.py:278,508) runs SauvolaThreshold(51,0.1)
    on in_channels=2 tiles, i.e. per-image z-scored input. Feeding raw
    [0,1]/[0,255] windows instead gives degenerate masks (all-empty at [0,1]
    due to the 255-scale threshold comparison; 96.8%-full background mask at
    [0,255], recall 0.987/precision 0.043). We therefore z-score the window
    with the loader's exact math (mean/std over the window, eps=1e-8 —
    cf. src/utils/data_loader.inference_2ch_from_merged) and pass that to the
    unmodified SauvolaThreshold. Probes on hold-out windows: z-scored Sauvola
    gives ~35% foreground at recall ~0.98 / Dice ~0.21, matching the repo's
    reported Sauvola numbers (table2_draft.csv).
    Safety: boxes covering >50% of the window (background blobs, not object
    prompts) are skipped and counted (expected ~never on z-scored input).
    """
    z = (window_u8.astype(np.float32) - float(window_u8.mean())) / (
        float(window_u8.std()) + 1e-8)
    t = torch.from_numpy(z).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        bin_m = _sauvola(t)[0, 0].numpy() > 0.5
    H, W = bin_m.shape
    lab, n = ndimage.label(bin_m)
    boxes, comps = [], []
    n_skipped_big = 0
    if n:
        areas = np.bincount(lab.ravel())[1:]
        for i, a in enumerate(areas, start=1):
            if a < C["MIN_BOX_AREA"]:
                continue
            ys, xs = np.where(lab == i)
            x0, y0, x1, y1 = (float(xs.min()), float(ys.min()),
                              float(xs.max()), float(ys.max()))
            if (x1 - x0) * (y1 - y0) > 0.5 * H * W:
                n_skipped_big += 1
                continue
            boxes.append([x0, y0, x1, y1])
            comps.append(dict(label=i, area=int(a),
                              cy=float(ys.mean()), cx=float(xs.mean()),
                              mean_int=float(window_u8[lab == i].mean())))
    order = sorted(range(len(boxes)),
                   key=lambda i: comps[i]["area"], reverse=True)
    keep = order[:C["MAX_BOXES_PER_WINDOW"]]
    return [boxes[i] for i in keep], [comps[i] for i in keep], bin_m


def negative_points(window_u8, comps, H, W):
    """v2 negatives: centroid of bg-like component + 4 fixed corners."""
    pts = []
    if comps:
        # background = mean intensity of pixels at/below the window mean
        # (robust for sparse carbides); pick the component closest to it.
        bg = float(window_u8[window_u8 <= window_u8.mean()].mean())
        best = min(comps, key=lambda c: abs(c["mean_int"] - bg))
        pts.append((best["cx"], best["cy"]))
    ins = C["CORNER_INSET"]
    pts += [(ins, ins), (W - ins, ins), (ins, H - ins), (W - ins, H - ins)]
    return np.array(pts, dtype=np.float32)


# ===========================================================================
# SAM2 per-window inference (wrapping sam2_wrapper, no edits)
# ===========================================================================
def make_wrapper(device, finetuned=False):
    w = SAM2Wrapper(checkpoint=C["SAM2_CKPT"], config_file=C["SAM2_CFG"],
                    device=device)
    if w.is_mock:
        raise RuntimeError("SAM2 mock mode — real weights required.")
    if finetuned:
        sd = torch.load(C["SAM2_FT_CKPT"], map_location="cpu")
        missing, unexpected = w._predictor.model.load_state_dict(sd, strict=False)
        log.info("  finetuned ckpt loaded (missing=%d unexpected=%d)",
                 len(missing), len(unexpected))
    w.eval()
    return w


@torch.no_grad()
def window_prob_v1(wrapper, window_u8):
    """Prompting v1: Sauvola boxes, best-mask-per-box, union by max."""
    boxes, _, _ = sauvola_boxes(window_u8)
    if not boxes:
        H, W = window_u8.shape
        return np.zeros((H, W), dtype=np.float32), 0
    t = torch.from_numpy(window_u8.astype(np.float32) / 255.0
                         ).unsqueeze(0).unsqueeze(0)
    res = wrapper.predict_multi_box(
        t, torch.tensor(boxes, dtype=torch.float32))
    return res.probs[0, 0].detach().cpu().numpy().astype(np.float32), len(boxes)


# Instrumentation: v2 boxes whose selected mask covers >50% of the window
# (degenerate full-window picks that poison the max-union).
V2_STATS = {"boxes": 0, "degenerate": 0}


@torch.no_grad()
def window_prob_v2(wrapper, window_u8):
    """Prompting v2: boxes + negatives (bg-like centroid + 4 corners).
    Uses the wrapper's underlying predictor directly (box AND points in one
    call — SAM2Wrapper.predict supports box OR point, so we wrap one level
    down; no modification to sam2_wrapper.py). Mask selection mirrors
    SAM2Wrapper._run_sam2_predict: highest predicted-IoU mask per box, union
    across boxes by elementwise maximum.
    """
    H, W = window_u8.shape
    boxes, comps, _ = sauvola_boxes(window_u8)
    if not boxes:
        return np.zeros((H, W), dtype=np.float32), 0
    neg = negative_points(window_u8, comps, H, W)
    pt_labels = np.zeros(len(neg), dtype=np.int32)
    rgb = _sem_to_rgb_numpy(
        torch.from_numpy(window_u8.astype(np.float32) / 255.0).unsqueeze(0),
        wrapper.device)
    wrapper._predictor.set_image(rgb)
    device = wrapper.device
    merged = None
    for b in boxes:
        masks, scores, logits = wrapper._predictor.predict(
            point_coords=neg.copy(), point_labels=pt_labels.copy(),
            box=np.array(b, dtype=np.float32), multimask_output=True)
        bi = int(np.argmax(scores))
        logit_t = torch.from_numpy(logits[bi].astype(np.float32)
                                   ).unsqueeze(0).unsqueeze(0)
        prob = F.interpolate(torch.sigmoid(logit_t), size=(H, W),
                             mode="bilinear", align_corners=True).to(device)
        if (prob[0, 0] >= 0.5).float().mean().item() > 0.5:
            V2_STATS["degenerate"] += 1
        V2_STATS["boxes"] += 1
        merged = prob if merged is None else torch.maximum(merged, prob)
    return merged[0, 0].detach().cpu().numpy().astype(np.float32), len(boxes)


def stitch_image(img_u8, fn, win, stride):
    """Sliding-window inference + average stitching of overlap zones."""
    padded, (H, W) = pad_reflect(img_u8, win)
    Hp, Wp = padded.shape
    acc = np.zeros((Hp, Wp), dtype=np.float64)
    cnt = np.zeros((Hp, Wp), dtype=np.float64)
    n_boxes = 0
    for y, x in window_positions(Hp, Wp, win, stride):
        crop = padded[y:y + win, x:x + win]
        assert crop.shape == (win, win), crop.shape
        p, nb = fn(crop)
        n_boxes += nb
        acc[y:y + win, x:x + win] += p.astype(np.float64)
        cnt[y:y + win, x:x + win] += 1.0
    prob = (acc / np.maximum(cnt, 1.0))[:H, :W].astype(np.float32)
    return prob, n_boxes


# ===========================================================================
# Metrics
# ===========================================================================
def dice_iou(pred01, gt01):
    p, g = pred01.astype(bool), gt01.astype(bool)
    inter = (p & g).sum()
    dice = 1.0 if (p.sum() + g.sum()) == 0 else 2 * inter / (p.sum() + g.sum())
    union = (p | g).sum()
    iou = 1.0 if union == 0 else inter / union
    return float(dice), float(iou)


def object_recall(pred01, gt01):
    """GT-component recall @ OBJECT_IOU, stratified by GT component size."""
    glab, gn = ndimage.label(gt01 > 0)
    plab, pn = ndimage.label(pred01 > 0)
    p_sizes = np.bincount(plab.ravel()) if pn else np.array([0])
    out = {}
    sizes = np.bincount(glab.ravel())[1:] if gn else np.array([])
    for cls, lo, hi in [("small", 0, C["SMALL_MAX"]),
                        ("medium", C["SMALL_MAX"], C["MEDIUM_MAX"]),
                        ("large", C["MEDIUM_MAX"], np.inf)]:
        idx = np.where((sizes >= lo) & (sizes < hi))[0] + 1
        hit = 0
        for gi in idx:
            gmask = glab == gi
            cand = plab[gmask]
            cand = cand[cand > 0]
            best = 0.0
            if cand.size:
                pi = np.bincount(cand, minlength=pn + 1)[1:]
                js = np.where(pi > 0)[0] + 1
                ga = gmask.sum()
                for pj in js:
                    inter = pi[pj - 1]
                    union = ga + p_sizes[pj] - inter
                    best = max(best, inter / union)
            hit += best >= C["OBJECT_IOU"]
        out[cls] = (hit, len(idx))
    tall, vall = out["small"], out["medium"]
    lall = out["large"]
    tot_hit = tall[0] + vall[0] + lall[0]
    tot_n = tall[1] + vall[1] + lall[1]
    return {"all": (tot_hit, tot_n), **out}


def save_overlay(img_u8, gt01, pred01, path):
    rgb = np.stack([img_u8] * 3, axis=-1)
    rgb = (rgb * 0.6).astype(np.float32)
    rgb[..., 1] = np.maximum(rgb[..., 1], (gt01 * 255).astype(np.float32))
    rgb[..., 0] = np.maximum(rgb[..., 0], (pred01 * 255).astype(np.float32))
    cv2.imwrite(str(path), cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8),
                                        cv2.COLOR_RGB2BGR))


# ===========================================================================
# Runs
# ===========================================================================
RUN_DEFS = {
    "A": dict(weights="zero_shot", prompt="v1", upscale=1.0),
    "B": dict(weights="zero_shot", prompt="v2", upscale=1.0),
    "C": dict(weights="zero_shot", prompt="v2", upscale=2.0),
    "D": dict(weights="finetuned", prompt="v2", upscale=1.0),
}


def run_all(runs, device):
    tests = load_test_images()
    log.info("Test images: %s", [s for s, _, _ in tests])
    wrappers = {}

    def get_wrapper(weights):
        if weights not in wrappers:
            log.info("Loading SAM2 (%s) …", weights)
            wrappers[weights] = make_wrapper(
                device, finetuned=(weights == "finetuned"))
        return wrappers[weights]

    rows = [("run", "image", "Dice", "IoU", "recall_all", "n_gt",
             "recall_small", "n_small", "recall_medium", "n_medium",
             "recall_large", "n_large", "n_boxes", "seconds")]
    for run in runs:
        spec = RUN_DEFS[run]
        w = get_wrapper(spec["weights"])
        V2_STATS["boxes"] = 0
        V2_STATS["degenerate"] = 0
        fn = window_prob_v1 if spec["prompt"] == "v1" else window_prob_v2
        if spec["prompt"] == "v2":
            base_fn = lambda crop, _w=w: window_prob_v2(_w, crop)  # noqa: E731
        else:
            base_fn = lambda crop, _w=w: window_prob_v1(_w, crop)  # noqa: E731
        for stem, img_u8, gt in tests:
            t0 = time.time()
            if spec["upscale"] != 1.0:
                H, W = img_u8.shape
                big = cv2.resize(img_u8, (int(W * spec["upscale"]),
                                          int(H * spec["upscale"])),
                                 interpolation=cv2.INTER_CUBIC)
                prob_big, nb = stitch_image(big, base_fn, C["WINDOW"], C["STRIDE"])
                prob = cv2.resize(prob_big, (W, H), interpolation=cv2.INTER_AREA)
            else:
                prob, nb = stitch_image(img_u8, base_fn, C["WINDOW"], C["STRIDE"])
            dt = time.time() - t0
            pred = (prob >= C["PROB_THRESH"]).astype(np.uint8)
            dice, iou = dice_iou(pred, gt)
            rec = object_recall(pred, gt)
            r = lambda k: (rec[k][0] / rec[k][1]) if rec[k][1] else float("nan")
            rows.append((run, stem, round(dice, 4), round(iou, 4),
                         round(r("all"), 4), rec["all"][1],
                         round(r("small"), 4), rec["small"][1],
                         round(r("medium"), 4), rec["medium"][1],
                         round(r("large"), 4), rec["large"][1],
                         nb, round(dt, 1)))
            np.save(OUT / "probs" / f"{run}_{stem}_prob.npy", prob)
            save_overlay(img_u8, gt, pred,
                         OUT / "overlays" / f"{run}_{stem}.png")
            log.info("  run %s %s: Dice=%.4f IoU=%.4f rec=%d/%d boxes=%d %.0fs",
                     run, stem, dice, iou, rec["all"][0], rec["all"][1], nb, dt)
            if device == "cuda":
                torch.cuda.empty_cache()
        if spec["prompt"] == "v2":
            log.info("  run %s v2 degenerate-box stats: %d/%d best-masks cover "
                     ">50%% of window", run, V2_STATS["degenerate"],
                     V2_STATS["boxes"])
    with open(OUT / "results.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    log.info("results.csv written (%d rows)", len(rows) - 1)


# ===========================================================================
# REPORT.md
# ===========================================================================
def write_report(scale, runs):
    import csv as _csv
    res = list(_csv.DictReader(open(OUT / "results.csv")))
    agg = {}
    for run in runs:
        rr = [r for r in res if r["run"] == run]

        def _m(k):
            v = np.array([float(r[k]) for r in rr])
            return round(float(np.nanmean(v)), 4) if np.isfinite(v).any() \
                else float("nan")

        agg[run] = {k: _m(k) for k in
                    ["Dice", "IoU", "recall_all", "recall_small",
                     "recall_medium", "recall_large"]}
        agg[run]["n"] = len(rr)
    p = C["PRIOR_128"]
    L = ["# EXPERIMENT-NATIVE-SW — Report", "",
         f"Test images (original resolution): {', '.join(C['TEST_STEMS'])}.",
         f"Window={C['WINDOW']} stride={C['STRIDE']} "
         f"Sauvola(ws={C['SAUVOLA_WS']},k={C['SAUVOLA_K']}) "
         f"minBox={C['MIN_BOX_AREA']} thr={C['PROB_THRESH']}.",
         "",
         "## Step 0 — scale diagnosis (see scale_stats.md)",
         f"Unique train scenes: {scale['n_scenes']}; dims {scale['dims']}; "
         f"carbide CC px min/med/max = {scale['min']}/{scale['median']:.0f}/{scale['max']}.",
         "",
         "| protocol | frac carbides < 15 px |",
         "|---|---|"]
    for k, v in scale["frac_below_15"].items():
        L.append(f"| {k} | **{v:.3f}** |")
    L += ["",
          "The <15px fraction predicts failure before inference: the 1024-resize "
          "protocol pushes a large share of carbides below the mask decoder's "
          "effective resolution, while native-window keeps them intact.",
          "",
          "## Per-run results (mean over 3 test images, ORIGINAL resolution)",
          "",
          "| run | Dice | IoU | recall_all | recall_small | recall_medium | "
          "recall_large |",
          "|---|---|---|---|---|---|---|"]
    for run in runs:
        a = agg[run]
        L.append(f"| {run} | {a['Dice']} | {a['IoU']} | {a['recall_all']} | "
                 f"{a['recall_small']} | {a['recall_medium']} | {a['recall_large']} |")
    L += ["",
          "## Comparison to prior protocols (128-tile per-tile means, 192 tiles)",
          "",
          "| protocol | Dice | IoU |",
          "|---|---|---|",
          f"| 128-tile sam2_zero_shot | {p['sam2_zero_shot']['Dice']} | "
          f"{p['sam2_zero_shot']['IoU']} |",
          f"| 128-tile sam2_finetuned | {p['sam2_finetuned']['Dice']} | "
          f"{p['sam2_finetuned']['IoU']} |",
          f"| native-window A (zero-shot+v1) | {agg['A']['Dice']} | {agg['A']['IoU']} |"
          if "A" in agg else "",
          f"| native-window B (zero-shot+v2) | {agg['B']['Dice']} | {agg['B']['IoU']} |"
          if "B" in agg else "",
          "NOTE: no EXPERIMENT-1024 results exist in this repo (no exp_1024 "
          "folder/CSVs found); the 1024-resize protocol is therefore represented "
          "by its Step-0 scale prediction, not by measured numbers. "
          "128-tile numbers are per-TILE means while native-window numbers are "
          "per-IMAGE means on full-resolution images — compare directionally, "
          "not as paired statistics.",
          "",
          "## Answers",
          "",
          "### (1) Does native-scale windowing beat both prior protocols?",
          "_[auto-filled below from the table above]_",
          "",
          "### (2) Which carbide size class drives remaining errors?",
          "_[small (<30px) vs medium vs large recall columns above]_",
          "",
          "### (3) Is the current fine-tuned checkpoint scale-locked?",
          "_[compare run D vs run B: a D<B gap at native scale after "
          "tile-scale fine-tuning indicates scale-lock]_",
          "",
          "### (4) Recommendation + is 2x upscale (run C) worth its compute?",
          "_[see go/no-go]_",
          "",
          "## Go / no-go",
          "_[TBD by operator from the numbers above]_"]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["A", "B", "C", "D"],
                    choices=["A", "B", "C", "D"])
    ap.add_argument("--scale-only", action="store_true")
    args = ap.parse_args()
    device = C["DEVICE"] if torch.cuda.is_available() else "cpu"
    if C["DEVICE"] == "cuda" and device == "cpu":
        log.warning("CUDA requested but unavailable — using CPU (slow).")
    log.info("device=%s runs=%s", device, args.runs)
    t0 = time.time()
    scale = step0_scale_stats()
    if args.scale_only:
        return
    run_all(args.runs, device)
    write_report(scale, args.runs)
    log.info("done in %.0fs. outputs in %s", time.time() - t0, OUT)


if __name__ == "__main__":
    main()
