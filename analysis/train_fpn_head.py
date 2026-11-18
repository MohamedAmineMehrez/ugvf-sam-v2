"""Train FPN head (USER-RUN GPU 1-2h). Same Sensoy loss/guards as train_evid.
Usage:
  python analysis/train_fpn_head.py --device cuda --epochs 100
Paste last 5 lines + best val Dice back. Saves to evidential_stage2_fpn/.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.optim as optim
from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
from src.stage2_sam2.fpn_head import FPNEvidentialHead
from src.stage2_sam2.evidential_loss import SensoyEvidentialLoss
from src.utils.data_loader import CarbideTileDataset
from train_evid import load_image_and_mask, check_gt_usable

def main(device="cuda", epochs=100, lr=1e-3, seed=42):
    dev = torch.device(device)
    w = SAM2Wrapper(device=device, mock_mode=False, rgb_mode="minmax")
    w.eval()
    tr = CarbideTileDataset(str(ROOT / "data"), split="train", augment=False, seed=seed)
    va = CarbideTileDataset(str(ROOT / "data"), split="val", augment=False, seed=seed)

    def prep(ds, tag):
        F, Y, skipped = [], [], []
        for i in range(len(ds)):
            ip, lp = (Path(p) for p in ds.pairs[i])
            try:
                ino, gno = load_image_and_mask(ip, lp)
            except (FileNotFoundError, OSError):
                skipped.append(ip.stem)
                continue
            if not check_gt_usable(ip.stem, gno, skipped):
                continue
            it = torch.from_numpy(ino).float()
            # rebuild 1ch tensor [1,H,W] (loader already merged; keep minmax RGB in wrapper)
            it = it.unsqueeze(0).unsqueeze(0) if it.ndim == 2 else it[:1].unsqueeze(0)
            gt = torch.from_numpy(gno).float().unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                F.append({k: v.cpu() for k, v in w.encode_all(it.to(dev)).items()})
            Y.append(torch.cat([1 - gt, gt], dim=1))
        print(f"[{tag}] usable={len(F)} skipped={len(skipped)}")
        return F, Y

    print("Encoding (frozen, once)...")
    trF, trY = prep(tr, "train")
    vaF, vaY = prep(va, "val")
    head = FPNEvidentialHead().to(dev)
    opt = optim.Adam(head.parameters(), lr=lr, weight_decay=1e-5)
    crit = SensoyEvidentialLoss(n_classes=2, kl_weight=0.2, dice_weight=1.0, t_warmup=20)
    HW = (128, 128)
    best, be, hist = 0.0, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        head.train()
        tot, nb = 0.0, 0
        for s in rng.permutation(len(trF)):
            f = {k: v.to(dev) for k, v in trF[s].items()}
            yb = trY[s].to(dev)
            opt.zero_grad()
            ab = head.upsample(head(f), HW)
            loss, _ = crit(ab, yb, epoch=ep)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        head.eval()
        vd = 0.0
        with torch.no_grad():
            for i in range(len(vaF)):
                f = {k: v.to(dev) for k, v in vaF[i].items()}
                ab = head.upsample(head(f), HW)
                p = ab[:, 1:2] / ab.sum(dim=1, keepdim=True)
                b = (p >= 0.5).float()
                g = vaY[i].to(dev)[:, 1:2]
                vd += float((2 * (b * g).sum() + 1e-6) / (b.sum() + g.sum() + 1e-6))
        vd /= max(len(vaF), 1)
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_dice": vd})
        if vd > best:
            best, be = vd, ep
            out = ROOT / "experiments/checkpoints/evidential_stage2_fpn"
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": head.state_dict(), "config": head.get_config(),
                        "epoch": ep, "val_dice": vd}, out / "best_head.pt")
        print(f"Epoch {ep:03d}/{epochs} loss={tot/max(nb,1):.4f} val={vd:.4f} best={best:.4f}@{be}", flush=True)
    (ROOT / "analysis/outputs").mkdir(exist_ok=True)
    (ROOT / "analysis/outputs/fpn_history.json").write_text(json.dumps(hist, indent=2))
    print(f"Done best val Dice={best:.4f} @{be} (baseline 8x8 v2 was 0.8829 tile-val)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    main(ap.parse_args().device, ap.parse_args().epochs, ap.parse_args().lr)
