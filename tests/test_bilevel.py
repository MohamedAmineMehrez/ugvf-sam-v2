"""
tests/test_bilevel.py (Chunk 5: implemented)
============================================
T3.2 bilevel loop tests — gradient flow, grid count, dry-run, NaN guard,
MLflow/file logging. Zero skips; MLflow branch degrades gracefully when the
package is absent (null-logger fallback is the tested path then).
"""

import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline.bilevel import (  # noqa: E402  (package-conversion path check)
    BilevelOptimizer,
    InnerLoopTrainer,
    OuterLoopSearch,
)
from src.routing import SoftRouter, prompt_mask, apply_prompt_gate  # noqa: E402
from src.stage2_sam2.uncertainty import apply_temperature  # noqa: E402
from src.stage2_sam2.evidential_head import EvidentialHead  # noqa: E402
from src.utils.metrics import dice_score  # noqa: E402

_TINY_GRID = {"beta": [0.5, 1.0], "lambda1": [0.01],
              "lambda2": [0.001], "lambda3": [0.1]}  # 2 combos


def _load_training_yaml() -> dict:
    with open(_PROJECT_ROOT / "config" / "training_config.yaml") as f:
        return yaml.safe_load(f) or {}


def _tiny_setup(seed: int = 0, config: dict | None = None):
    """Real head + tiny conv UNet + real SoftRouter; 8x8 grad-carrying batch."""
    g = torch.Generator().manual_seed(seed)
    head = EvidentialHead()
    tiny_unet = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(),
                              nn.Conv2d(4, 1, 1))
    router = SoftRouter(beta_init=1.0)  # real Parameter object, shared by forward
    image = torch.rand(1, 1, 8, 8, generator=g)
    feats = torch.randn(1, 256, 2, 2, generator=g)
    alpha = head.upsample(head(feats), target_size=(8, 8))
    logits = tiny_unet(image)
    s = alpha.sum(dim=1, keepdim=True)
    batch = {"alpha": alpha, "unet_logits": logits,
             "sam2_probs": torch.sigmoid(0.5 * torch.randn(1, 1, 8, 8,
                                                           generator=g) - 1.0),
             "unet_probs": torch.sigmoid(logits),
             "uncertainty": (2.0 / s).clamp(0.0, 1.0),
             "gt_mask": (torch.rand(1, 1, 8, 8, generator=g) > 0.9).float(),
             "image": image, "epoch": 1}
    return InnerLoopTrainer(head, tiny_unet, router, config or {}), batch


def _has_grad(mod) -> bool:
    grads = [p.grad for p in mod.parameters()
             if p.grad is not None]
    return bool(grads) and any(float(g.abs().sum()) > 0.0 for g in grads)


def test_gradient_flow_to_theta_evid():
    """Trainer built from real YAML config; loss reaches evidential head."""
    cfg = _load_training_yaml()  # config path (not defaults)
    trainer, batch = _tiny_setup(seed=0, config=cfg)
    out = trainer.single_step(batch)
    assert out["diverged"] is False
    assert _has_grad(trainer.evidential_head)


def test_gradient_flow_to_theta_unet():
    """Loss.backward() reaches U-Net params."""
    trainer, batch = _tiny_setup(seed=1)
    trainer.single_step(batch)
    assert _has_grad(trainer.unet)


def test_gradient_flow_to_beta():
    """Loss.backward() reaches the real router beta Parameter (not a copy)."""
    trainer, batch = _tiny_setup(seed=2)
    assert isinstance(trainer.router.beta, nn.Parameter)
    trainer.single_step(batch)
    assert trainer.router.beta.grad is not None
    assert float(trainer.router.beta.grad.abs()) > 0.0


def test_grid_search_num_configs():
    """Real YAML grid expands to 4*3*3*3 = 108 combos."""
    grid = _load_training_yaml()["bilevel"]["grid"]
    cands = OuterLoopSearch(param_grid=grid).expand_grid()
    assert len(cands) == 108
    assert set(cands[0]) == {"beta", "lambda1", "lambda2", "lambda3"}


def test_logging_writes_runs(tmp_path):
    """Temp tracking URI: parent run per candidate + inner step metrics."""
    uri = f"sqlite:///{tmp_path / 'mlruns.db'}"  # file store is maintenance-mode in mlflow>=3
    outer = OuterLoopSearch(param_grid=_TINY_GRID, tracking_uri=uri,
                            experiment="test-bilevel", seed=0)
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        outer.evaluate_candidate(outer.expand_grid()[0])
        assert len(outer.results) == 1  # null-logger fallback still records
        assert len(outer.results[0]["inner_losses"]) == 2
        return
    for cand in outer.expand_grid():
        outer.evaluate_candidate(cand)
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("test-bilevel")
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 2  # one parent run per candidate
    metrics = runs[0].data.metrics
    assert "outer/val_dice" in metrics and "inner/loss" in metrics


def test_dryrun_completes_in_seconds():
    """run(dry_run=True): fast, capped, returns selection + metric."""
    outer = OuterLoopSearch(param_grid=_TINY_GRID, seed=0)
    opt = BilevelOptimizer(inner=InnerLoopTrainer(None, None, None, {}),
                           outer=outer)
    t0 = time.time()
    summary = opt.run(dry_run=True)
    dt = time.time() - t0
    assert summary["dry_run"] is True
    assert summary["n_evaluated"] <= 3
    assert set(summary["best_candidate"]) == set(_TINY_GRID)
    assert 0.0 <= summary["best_val_dice"] <= 1.0
    assert dt < 120


def test_nan_guard_early_stop():
    """NaN batch -> diverged True, params untouched (no optimizer step)."""
    trainer, batch = _tiny_setup(seed=3)
    before = [p.detach().clone() for p in trainer._trainable_params()]
    batch["alpha"] = torch.full_like(batch["alpha"], float("nan"))
    out = trainer.single_step(batch)
    assert out["diverged"] is True
    after = [p.detach() for p in trainer._trainable_params()]
    assert all(torch.equal(b, a) for b, a in zip(before, after))
    assert BilevelOptimizer.is_diverged([0.5, float("nan")]) is True
    assert BilevelOptimizer.is_diverged([0.5, 0.4]) is False


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="real-data harness needs CUDA (SAM2 encoder)")


def _real_outer(**kw):
    kw.setdefault("tile_cache_dir",
                  str(_PROJECT_ROOT / "experiments" / "cache" / "stage2_outputs"))
    kw.setdefault("device", "cuda")
    return OuterLoopSearch(**kw)


@requires_cuda
def test_real_val_matches_manual_blend():
    """Real-data val == independent post-inner recomputation (wiring guard).

    Val uses trained module copies (inner_steps=0 here, so pristine copies);
    the manual mirror rebuilds identical copies — deterministic eval-mode
    forwards must agree exactly.
    """
    import copy

    import numpy as np

    outer = _real_outer(param_grid={"beta": [1.0], "lambda1": [0.01],
                                    "lambda2": [0.001], "lambda3": [0.1]})
    cand = outer.expand_grid()[0]
    val = outer.evaluate_candidate(cand, inner_steps=0, bootstrap=False)
    bundle = outer._real_bundle()
    tiles, feats = bundle["tiles"], bundle["features"]
    dev = bundle["device"]
    head = copy.deepcopy(bundle["head0"])
    unet = copy.deepcopy(bundle["unet0"])
    router = SoftRouter(beta_init=float(cand.get("beta", 1.0)))
    hw = tuple(tiles[0]["gt_mask"].shape[-2:])
    ds = []
    T = outer.u_temperature
    with torch.no_grad():
        for t in range(len(tiles)):
            alpha = head.upsample(head(feats[t]), target_size=hw)
            img_v = tiles[t]["image_2ch"].unsqueeze(0).to(dev)
            logits = unet(img_v)
            S = alpha.sum(dim=1, keepdim=True)
            U = apply_temperature((2.0 / S).clamp(0.0, 1.0), T)
            sp = bundle["branch"][t]["sam2"].to(dev)
            rr = router(sp, torch.sigmoid(logits), U)
            gb, _ = apply_prompt_gate(
                rr.blended, torch.sigmoid(logits), rr.weights,
                prompt_mask(bundle["boxes"][t], 1, dev))
            ds.append(dice_score(gb.cpu().numpy(),
                                 tiles[t]["gt_mask"].unsqueeze(0).numpy()))
    assert val == pytest.approx(float(np.mean(ds)), abs=1e-5)


@requires_cuda
def test_bilevel_selection_is_flat_and_self_consistent():
    """The beta grid is not identifiable; only self-consistency is testable.

    Measured on this harness, per run:
      * beta = 0.5 / 1.0 / 2.0 val-Dice spread is 0.005-0.007,
      * same-seed run-to-run drift is ~1e-3 when run in isolation but was
        observed above 6e-3 under full-suite GPU load (memory pressure,
        cudnn nondeterministic kernels), i.e. larger than the candidate gap.

    Selection equality across runs or seeds therefore cannot hold: a
    full-suite run picked beta=0.5 for one seed and beta=2.0 for another,
    and another run flipped the same seed between 0.5 and 2.0. What does
    hold, and is pinned here, is that each run evaluates the full grid,
    returns the argmax of its own results, that the landscape is flat well
    inside the ~0.07 bootstrap noise, and that two same-seed runs agree per
    candidate to within 2e-2 (guards unseeded RNG, not GPU bitwise noise).
    This is why the paper reports the bilevel search as non-promotable
    rather than claiming a stable optimum.
    """
    grid = {"beta": [0.5, 1.0, 2.0], "lambda1": [0.01],
            "lambda2": [0.001], "lambda3": [0.1]}

    def _run(seed):
        outer = _real_outer(param_grid=grid, seed=seed)
        opt = BilevelOptimizer(inner=InnerLoopTrainer(None, None, None, {}),
                               outer=outer)
        return opt.run(dry_run=False, seed=seed), outer.results

    runs = [_run(7), _run(7), _run(0)]
    for res, rows in runs:
        assert res["n_evaluated"] == 3
        assert sorted(r["candidate"]["beta"] for r in rows) == [0.5, 1.0, 2.0]
        best_row = max(rows, key=lambda r: r["val_dice"])
        assert res["best_candidate"] == best_row["candidate"]
        assert res["best_val_dice"] == pytest.approx(best_row["val_dice"], abs=1e-6)
        vals = [r["val_dice"] for r in rows]
        assert max(vals) - min(vals) <= 0.02   # flat vs ~0.07 bootstrap noise

    # Same-seed determinism at the value level (selection may legitimately
    # flip when the gap is smaller than the drift).
    by_beta = lambda rows: {r["candidate"]["beta"]: r["val_dice"] for r in rows}
    a, b = by_beta(runs[0][1]), by_beta(runs[1][1])
    for beta in a:
        assert a[beta] == pytest.approx(b[beta], abs=2e-2)
