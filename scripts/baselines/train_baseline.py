"""
scripts/baselines/train_baseline.py
====================================
Unified training script for all UGVF-SEM baselines.

Trains Attention U-Net, DeepLabV3+, and (optionally) the Standard U-Net
with identical budget, seed, and data splits.

Usage
-----
    # Attention U-Net
    python scripts/baselines/train_baseline.py --model attention_unet --data-root data

    # DeepLabV3+
    python scripts/baselines/train_baseline.py --model deeplabv3plus --data-root data

    # Standard U-Net (retrain under unified budget)
    python scripts/baselines/train_baseline.py --model unet --data-root data

    # Sauvola parameter sweep (no training, just param selection on val split)
    python scripts/baselines/train_baseline.py --model sauvola --data-root data

    # Dry run (1 epoch, synthetic data)
    python scripts/baselines/train_baseline.py --model attention_unet --dry-run
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, PROJECT_ROOT)

from src.baselines.common import BaselineTrainConfig, train_baseline, UNIFIED_SEED
from src.utils.data_loader import get_tile_loaders

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def main():
    parser = argparse.ArgumentParser(description="Train UGVF-SEM baselines")
    parser.add_argument("--model", type=str, required=True,
                        choices=["unet", "attention_unet", "deeplabv3plus", "sauvola"],
                        help="Baseline model to train")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=UNIFIED_SEED)
    parser.add_argument("--save-dir", type=str, default="experiments/baselines/checkpoints")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run 1 epoch on synthetic data for smoke testing")
    args = parser.parse_args()

    config = BaselineTrainConfig(
        data_root=args.data_root,
        batch_size=args.batch_size,
        seed=args.seed,
        in_channels=2,
        lr=args.lr,
        es_patience=args.patience,
        max_epochs=1 if args.dry_run else args.epochs,
        save_dir=args.save_dir,
        device=args.device,
    )

    if args.model == "sauvola":
        _train_sauvola(config)
    else:
        _train_neural(config, args.model, dry_run=args.dry_run)


def _train_sauvola(config: BaselineTrainConfig):
    """Run Sauvola parameter sweep on val split."""
    from src.baselines.sauvola import SauvolaThreshold

    log.info("=" * 60)
    log.info("Sauvola parameter sweep (val split only)")
    log.info("=" * 60)

    _, val_loader, _ = get_tile_loaders(
        config.data_root, batch_size=config.batch_size,
        seed=config.seed, in_channels=config.in_channels, num_workers=0,
    )

    best_ws, best_k, results = SauvolaThreshold.sweep_parameters(val_loader)

    log.info(f"\nBest parameters: window_size={best_ws}, k={best_k}")
    log.info("All results:")
    for (ws, k), dice in sorted(results.items()):
        log.info(f"  ws={ws:3d}, k={k:.1f} → Dice={dice:.4f}")

    # Save results
    import json
    save_dir = Path(config.save_dir) / "sauvola"
    save_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "best_window_size": best_ws,
        "best_k": best_k,
        "val_dice": results[(best_ws, best_k)],
        "all_results": {f"ws{ws}_k{k}": v for (ws, k), v in results.items()},
    }
    with open(save_dir / "sweep_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Saved to {save_dir / 'sweep_results.json'}")


def _train_neural(config: BaselineTrainConfig, model_name: str, dry_run: bool = False):
    """Train a neural baseline."""
    log.info("=" * 60)
    log.info(f"Training: {model_name} (max_epochs={config.max_epochs}, "
             f"patience={config.es_patience}, seed={config.seed})")
    log.info("=" * 60)

    # Create model
    if model_name == "unet":
        from src.stage3_unet.model import UNet
        model = UNet(in_channels=2, out_channels=1)
    elif model_name == "attention_unet":
        from src.baselines.attention_unet import AttentionUNet
        model = AttentionUNet(in_channels=2, out_channels=1)
    elif model_name == "deeplabv3plus":
        from src.baselines.deeplabv3plus import DeepLabV3Plus
        model = DeepLabV3Plus(in_channels=2, out_channels=1, pretrained=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Parameters: {n_params:,}")

    # Data
    if dry_run:
        # Synthetic data for smoke test
        from torch.utils.data import DataLoader
        class _FakeDS(torch.utils.data.Dataset):
            def __init__(self, n=32):
                self.n = n
            def __len__(self): return self.n
            def __getitem__(self, i):
                img = torch.randn(2, 128, 128)
                m = (torch.rand(1, 128, 128) > 0.96).float()
                return img, m, {"idx": i}
        ds = _FakeDS(32)
        train_loader = DataLoader(ds, batch_size=8, shuffle=True)
        val_loader = DataLoader(ds, batch_size=8)
    else:
        train_loader, val_loader, _ = get_tile_loaders(
            config.data_root, batch_size=config.batch_size,
            seed=config.seed, in_channels=config.in_channels, num_workers=0,
        )

    # Train
    summary = train_baseline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        model_name=model_name,
    )

    log.info(f"\n{'='*60}")
    log.info(f"Training complete: {model_name}")
    log.info(f"  Best val Dice: {summary['best_val_dice']:.4f}")
    log.info(f"  Best epoch:    {summary['best_epoch']}")
    log.info(f"  Total epochs:  {summary['total_epochs']}")
    log.info(f"  Wall clock:    {summary['wall_clock_s']:.1f}s")
    log.info(f"  Parameters:    {summary['n_params']:,}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
