"""B: full-image stitching eval for tile-trained baselines (USER-RUN GPU ~15-30min).
Sliding 128px / stride 96 windows over holdout full images, stitch mean-probs
(YOLO: max-union), threshold 0.5, T4 metrics. No retraining.
Seeds map to versioned checkpoints explicitly (never fixed paths).

Usage (validate first, seed 42 only):
  python analysis/stitch_full_image.py --device cuda --seeds 42 --limit 3
Then expand:
  python analysis/stitch_full_image.py --device cuda --seeds 0,1 --limit 3
Paste printed table back.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch

WS, STRIDE = 128, 96

# Seed-42 weights lost before versioning discipline began (tile RESULTS intact in
# results/*_summary.json + per_tile.csv — only the weights file is gone):
#  - attention_unet/42: overwritten by seed-0 run; no backup exists. SKIP by design.
# All other (baseline, seed) cells have versioned checkpoints (verified on disk).
LOST = {"attention_unet": [42]}

CKPTS = {
    "unet": {42: "experiments/checkpoints/unet_seed42/best_model.pt",
             0: "experiments/checkpoints/unet_seed0/best_model.pt",
             1: "experiments/checkpoints/unet_seed1/best_model.pt"},
    "attention_unet": {42: "experiments/baselines/checkpoints/attention_unet/best_model.pt",
                       0: "experiments/baselines/checkpoints/attention_unet_seed0/best_model.pt",
                       1: "experiments/baselines/checkpoints/attention_unet_seed1/best_model.pt"},
    "deeplabv3plus": {42: "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt",
                      0: "experiments/baselines/checkpoints/deeplabv3plus_seed0/best_model.pt",
                      1: "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt"},
    "yolo_seg": {42: "experiments/checkpoints/yolo_v2_seed42/yolov8n_carbide_best.pt",
                 0: "experiments/checkpoints/yolo_seed0_true/yolov8n_carbide_best.pt",
                 1: "experiments/checkpoints/yolo_seed1_true/yolov8n_carbide_best.pt"},
}


def windows(H, W):
    ys = list(range(0, max(H - WS + 1, 1), STRIDE))
    xs = list(range(0, max(W - WS + 1, 1), STRIDE))
    if ys[-1] + WS < H:
        ys.append(H - WS)
    if xs[-1] + WS < W:
        xs.append(W - WS)
    return [(y, x) for y in ys for x in xs]


def load_dense(baseline, ckpt, device):
    sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
    from evaluate_all import _detect_unet_arch
    from src.stage3_unet.model import UNet
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    state = sd.get("model_state_dict", sd)
    arch = _detect_unet_arch(state)
    if arch == "attention_unet":
        from src.baselines.attention_unet import AttentionUNet
        m = AttentionUNet(in_channels=2, out_channels=1).to(device)
    elif arch == "deeplabv3plus":
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        m = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=False).to(device)
    else:
        m = UNet(in_channels=2, out_channels=1).to(device)
    m.load_state_dict(state, strict=True)
    m.eval()
    import hashlib
    flat = torch.cat([p.detach().flatten()[:20000].cpu() for p in m.parameters()]).numpy().tobytes()
    fp = hashlib.sha1(flat).hexdigest()[:8]
    print(f"  loaded {baseline} <- {ckpt} fp={fp}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--baselines", default="unet,attention_unet,deeplabv3plus,sauvola,yolo_seg")
    a = ap.parse_args()
    device = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(",")]
    bases = [b.strip() for b in a.baselines.split(",") if b.strip()]

    from src.utils.data_loader import CarbideHoldOutDataset, inference_2ch_from_merged
    from src.utils.metrics import dice_score, iou_score, precision_score, recall_score
    try:
        from src.utils.metrics import hausdorff_distance, compactness_error
    except ImportError:
        hausdorff_distance, compactness_error = None, None
    from src.baselines.sauvola import SauvolaThreshold

    ds = CarbideHoldOutDataset(data_root="data")
    rows = []
    for b in bases:
        for s in seeds:
            if s in LOST.get(b, []):
                print(f"SKIP {b} seed {s}: weights superseded before versioning (tile result stands, see T5_1_core_metrics.md)")
                continue
            if b == "sauvola":
                model, yolo = SauvolaThreshold(window_size=51, k=0.1), None
            elif b == "yolo_seg":
                from ultralytics import YOLO
                model, _unused = YOLO(CKPTS[b][s]), None
            else:
                ck = str(ROOT / CKPTS[b][s])
                if not Path(ck).exists():
                    print(f"SKIP {b} seed {s}: missing {CKPTS[b][s]}")
                    continue
                model, yolo = load_dense(b, ck, device), None
            for idx in range(min(a.limit, len(ds))):
                image, gt_m, meta = ds[idx]
                img1 = image.unsqueeze(0) if image.ndim == 3 else image
                H, W = img1.shape[-2:]
                gt = gt_m.numpy().squeeze() if torch.is_tensor(gt_m) else np.asarray(gt_m).squeeze()
                if b == "sauvola":
                    # Classical method: apply directly to the full image (no windows;
                    # windowing would change its local statistics). Same 2ch z-scored
                    # representation as the tile eval (its forward averages channels;
                    # feeding [0,1] would trip its internal ×255 rescale into all-bg).
                    full2 = inference_2ch_from_merged(img1)
                    with torch.no_grad():
                        prob = model(full2).numpy().squeeze()
                    pred = (prob > 0.5).astype(np.float32)
                elif b == "yolo_seg":
                    canvas = np.zeros((H, W), np.float32)
                    arr = img1.squeeze().numpy() if torch.is_tensor(img1.squeeze()) else np.asarray(img1.squeeze())
                    for (y, x) in windows(H, W):
                        w = arr[y:y + WS, x:x + WS]
                        rgb = np.stack([w, w, w], -1)
                        rgb = ((rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8) * 255).astype(np.uint8)
                        res = model.predict(rgb, verbose=False, conf=0.25)[0]
                        if res.masks is not None and len(res.masks) > 0:
                            m = res.masks.data.cpu().numpy().max(axis=0).astype(np.float32)
                            if m.shape != (WS, WS):
                                import torch.nn.functional as F
                                m = F.interpolate(torch.from_numpy(m)[None, None].float(),
                                                  size=(WS, WS), mode="nearest")[0, 0].numpy()
                            canvas[y:y + WS, x:x + WS] = np.maximum(canvas[y:y + WS, x:x + WS], (m > 0.5).astype(np.float32))
                    pred = canvas
                else:
                    full2 = inference_2ch_from_merged(img1)
                    acc, cnt = np.zeros((H, W), np.float64), np.zeros((H, W), np.float64)
                    with torch.no_grad():
                        for (y, x) in windows(H, W):
                            patch = full2[:, :, y:y + WS, x:x + WS].to(device)
                            if patch.shape[-2:] != (WS, WS):
                                continue
                            pr = torch.sigmoid(model(patch)).cpu().numpy()[0, 0]
                            acc[y:y + WS, x:x + WS] += pr
                            cnt[y:y + WS, x:x + WS] += 1
                    pred = ((acc / np.maximum(cnt, 1)) > 0.5).astype(np.float32)
                d = dice_score(pred[None, None], gt[None, None])
                io = iou_score(pred[None, None], gt[None, None])
                pr = precision_score(pred[None, None], gt[None, None])
                rc = recall_score(pred[None, None], gt[None, None])
                rows.append((b, s, meta["stem"], round(float(d), 4), round(float(io), 4),
                             round(float(pr), 4), round(float(rc), 4)))
                print(rows[-1])
    (ROOT / "analysis" / "outputs").mkdir(exist_ok=True)
    (ROOT / "analysis" / "outputs" / "stitch_full_image.json").write_text(json.dumps(rows, indent=2))
    print("DONE — paste table back.")


if __name__ == "__main__":
    main()
