"""
train.py
=========
UGVF-SEM training entry point.

Two training modes:

  Mode 1 — YOLO only (Stage 1 fine-tuning):
      python train.py --stage yolo --data-root data

  Mode 2 — Full UGVF-SEM pipeline (Stages 2-4):
      python train.py --config config/training_config.yaml

  Mode 3 — U-Net baseline only (reproduces CARDE, Ablation A1):
      python train.py --stage unet --data-root data

Run order (first time):
  1.  python download_rodare.py
  2.  python preprocess.py
  3.  python download_models.py
  4.  python scripts/compute_c0.py --data-root data
  5.  python train.py --stage yolo       (fine-tune YOLO, ~20 min)
  6.  python train.py --stage unet       (reproduce CARDE baseline)
  7.  python train.py                    (full UGVF-SEM pipeline)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


# ─────────────────────────────────────────────────────────────────────────────
# Stage selectors
# ─────────────────────────────────────────────────────────────────────────────

def train_yolo_stage(args):
    """Fine-tune YOLOv8n-seg on carbide tiles (Stage 1)."""
    from src.stage1_yolo.train import prepare_yolo_dataset, train_yolo

    log.info("── Stage 1: YOLO fine-tuning ─────────────────────────────")
    yaml_path = prepare_yolo_dataset(
        data_root = args.data_root,
        overwrite = args.overwrite,
    )
    results = train_yolo(
        dataset_yaml = yaml_path,
        weights      = args.yolo_weights,
        save_dir     = args.yolo_save_dir,
        epochs       = args.yolo_epochs,
        batch        = args.yolo_batch,
        imgsz        = 128,
        device_str   = args.device,
        seed         = args.seed,
    )
    log.info("YOLO training complete.")
    log.info("  mAP@0.5     : %.4f", results["final_map50"])
    log.info("  Best weights: %s",   results["best_weights"])
    return results


def train_unet_stage(args):
    """Train U-Net baseline — reproduces CARDE (Ablation A1)."""
    from src.stage3_unet.train import train_unet

    log.info("── Stage 3: U-Net baseline (CARDE reproduction) ─────────")
    results = train_unet(
        data_root   = args.data_root,
        save_dir    = args.unet_save_dir,
        log_dir     = str(Path(args.unet_save_dir).parent / "logs" / "unet"),
        epochs      = args.unet_epochs,
        batch_size  = args.batch_size,
        lr          = args.unet_lr,
        loss_fn     = "dice",
        seed        = args.seed,
        device_str  = args.device,
        num_workers = args.num_workers,
    )
    log.info("U-Net training complete.")
    log.info("  Best val Dice : %.4f  (epoch %d)",
             results["best_dice"], results["best_epoch"])
    log.info("  Test Dice     : %.4f",
             results["test_results"].get("dice", float("nan")))
    log.info("  Checkpoint    : %s", results["checkpoint_path"])
    return results


def train_pipeline_stage(args):
    """Train full UGVF-SEM pipeline (Stages 2-4 + routing)."""
    import yaml
    from src.pipeline import build_pipeline, PipelineConfig

    # ── Load config ───────────────────────────────────────────────────────────
    if args.config and Path(args.config).exists():
        with open(args.config) as f:
            cfg_dict = yaml.safe_load(f)
        config = PipelineConfig()
        for k, v in cfg_dict.items():
            if hasattr(config, k):
                setattr(config, k, v)
        log.info("Config loaded from: %s", args.config)
    else:
        config = PipelineConfig()
        log.info("Using default PipelineConfig")

    # ── CLI overrides ─────────────────────────────────────────────────────────
    if args.data_root:     config.data_root    = args.data_root
    if args.device:        config.device       = args.device
    if args.batch_size:    config.batch_size   = args.batch_size
    if args.num_workers:   config.num_workers  = args.num_workers
    if args.seed:          config.seed         = args.seed
    if args.sam2_mock:     config.sam2_mock    = True
    if args.no_yolo:       config.use_yolo     = False
    if args.resume:        pass  # handled below

    # ── Optional: warm-start U-Net from CARDE weights ─────────────────────────
    carde_path = Path(args.unet_save_dir) / "best_model.pt"
    if carde_path.exists() and not config.carde_weights:
        config.carde_weights = str(carde_path)
        log.info("Using CARDE pre-trained weights: %s", carde_path)

    log.info("── Full UGVF-SEM Pipeline Training ───────────────────────")
    log.info("  Device      : %s", config.device)
    log.info("  Cycles      : %d × %d epochs",
             config.n_cycles, config.epochs_per_cycle)
    log.info("  SAM2 mock   : %s", config.sam2_mock)
    log.info("  YOLO        : %s", config.use_yolo)

    pipeline = build_pipeline(config)

    # ── Optional resume ───────────────────────────────────────────────────────
    if args.resume:
        ckpt = Path(args.resume)
        if ckpt.exists():
            pipeline.load_checkpoint(str(ckpt))
            log.info("Resumed from: %s", ckpt)
        else:
            log.warning("Resume path not found: %s — starting fresh", ckpt)

    results = pipeline.train()

    log.info("\nPipeline training complete.")
    log.info("  Best val Dice : %.4f  (epoch %d)",
             results.best_dice, results.best_epoch)
    log.info("  Checkpoint    : %s", results.checkpoint_path)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train UGVF-SEM models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Stage selector
    p.add_argument(
        "--stage", default="pipeline",
        choices=["yolo", "unet", "pipeline", "bilevel", "all"],
        help=(
            "Which stage to train:\n"
            "  yolo     — fine-tune YOLOv8n-seg (Stage 1)\n"
            "  unet     — U-Net baseline, reproduces CARDE (Ablation A1)\n"
            "  pipeline — full UGVF-SEM (Stages 2-4 + routing)\n"
            "  bilevel  - T3.2 hyperparameter search over (beta, lambda)\n"
            "  all      — yolo → unet → pipeline in sequence"
        ),
    )

    # Global
    p.add_argument("--config",      default="config/training_config.yaml",
                   help="Path to training_config.yaml")
    p.add_argument("--data-root",   default="data")
    p.add_argument("--device",      default="auto")
    p.add_argument("--batch-size",  type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--resume",      default=None,
                   help="Path to pipeline checkpoint to resume from.")

    # YOLO-specific
    p.add_argument("--yolo-weights",   default="models/yolo/yolov8n-seg.pt")
    p.add_argument("--yolo-save-dir",  default="experiments/checkpoints/yolo")
    p.add_argument("--yolo-epochs",    type=int, default=100)
    p.add_argument("--yolo-batch",     type=int, default=4)
    p.add_argument("--overwrite",      action="store_true",
                   help="Overwrite existing YOLO dataset preparation.")

    # U-Net-specific
    p.add_argument("--unet-save-dir",  default="experiments/checkpoints/unet")
    p.add_argument("--unet-epochs",    type=int, default=200)
    p.add_argument("--unet-lr",        type=float, default=2e-4)

    # Pipeline flags
    p.add_argument("--sam2-mock",  action="store_true",
                   help="Run SAM2 in mock mode (for testing without SAM2).")
    p.add_argument("--no-yolo",    action="store_true",
                   help="Disable YOLO Stage 1 in pipeline.")

    # Bilevel (T3.2) flags — smoke/dry-run defaults ON; real search needs --no-smoke
    p.add_argument("--smoke", dest="smoke", action="store_true", default=True,
                   help="Bilevel dry-run: 2 inner steps x <=3 grid points (default ON).")
    p.add_argument("--no-smoke", dest="smoke", action="store_false",
                   help="Bilevel real search over the full grid (user runs later).")
    p.add_argument("--max-candidates", type=int, default=3,
                   help="Cap outer candidates in dry-run mode.")

    return p


def train_bilevel_stage(args):
    """T3.2 bilevel search over (beta, lambda1..3) from the bilevel: config section."""
    import yaml
    from src.pipeline.bilevel import BilevelOptimizer, InnerLoopTrainer, OuterLoopSearch

    log.info("── T3.2: Bilevel optimization (dry_run=%s) ─────────────", args.smoke)
    with open(args.config) as f:
        cfg_dict = yaml.safe_load(f) or {}
    bi = cfg_dict.get("bilevel", {}) or {}
    grid = bi.get("grid", {"beta": [0.5, 1.0, 2.0],
                           "lambda1": [0.01], "lambda2": [0.001],
                           "lambda3": [0.1]})
    outer = OuterLoopSearch(
        param_grid       = grid,
        strategy         = bi.get("strategy", "grid"),
        seed             = int(args.seed),
        smoke_inner_steps= int(bi.get("smoke_inner_steps", 2)),
        tracking_uri     = bi.get("mlflow_tracking_uri",
                                  "sqlite:///experiments/mlruns.db"),
        experiment       = bi.get("mlflow_experiment", "ugvf-bilevel"),
        tile_cache_dir   = bi.get("tile_cache_dir", None),
        inner_steps      = int(bi.get("inner_steps", 30)),
        u_temperature    = float(bi.get("u_temperature", 0.5)),
    )
    # Thin placeholder: evaluate_candidate builds frozen smoke trainers;
    # the real-data inner wiring runs later (user-owned training).
    inner = InnerLoopTrainer(None, None, None, config=cfg_dict)
    opt = BilevelOptimizer(inner=inner, outer=outer,
                           config={"smoke_max_candidates": args.max_candidates})
    summary = opt.run(dry_run=bool(args.smoke),
                      max_candidates=args.max_candidates,
                      seed=int(args.seed),
                      inner_steps=int(bi.get("inner_steps", 30)))
    log.info("Bilevel search complete: evaluated=%d dry_run=%s",
             summary["n_evaluated"], summary["dry_run"])
    log.info("  Selected (beta, lambda): %s", summary["best_candidate"])
    log.info("  Val metric (Dice)      : %.4f", summary["best_val_dice"])
    out_path = Path("experiments/results/bilevel_search_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"best_candidate": summary["best_candidate"],
                   "best_val_dice": summary["best_val_dice"],
                   "n_evaluated": summary["n_evaluated"],
                   "dry_run": summary["dry_run"],
                   "candidates": opt.outer.results}, f, indent=2)
    log.info("Search summary saved: %s", out_path)
    return summary


def main():
    args = build_parser().parse_args()

    log.info("=" * 58)
    log.info("UGVF-SEM Training — stage: %s", args.stage)
    log.info("=" * 58)

    if args.stage == "yolo":
        train_yolo_stage(args)

    elif args.stage == "unet":
        train_unet_stage(args)

    elif args.stage == "pipeline":
        train_pipeline_stage(args)

    elif args.stage == "bilevel":
        train_bilevel_stage(args)

    elif args.stage == "all":
        log.info("Running all stages in sequence …")
        train_yolo_stage(args)
        train_unet_stage(args)
        train_pipeline_stage(args)

    log.info("\nDone. ✓")


if __name__ == "__main__":
    main()
