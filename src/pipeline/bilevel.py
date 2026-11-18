"""
src/bilevel.py (equivalent of src/pipeline/bilevel.py)
======================================================
Bilevel optimization loop — Algorithm 2 (Chunk 1: skeleton only).

NOTE: requested path src/pipeline/bilevel.py conflicts with existing
src/pipeline.py (file-vs-package). This equivalent module is used until
Chunk 4 package conversion is confirmed. No training code runs here.

Classes:
  InnerLoopTrainer — SGD over Theta_evid, Theta_UNet, beta (stub).
  OuterLoopSearch  — grid search over (beta, l1, l2, l3), Bayes stub (stub).
  BilevelOptimizer — orchestration + divergence guard R3 (stub).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Reused stage losses — no duplication (Chunk 2):
from src.routing import (SoftRouter, UncertaintyWeightedLoss,
                         prompt_mask, apply_prompt_gate)
from src.stage2_sam2.uncertainty import apply_temperature
from src.stage2_sam2.evidential_head import EvidentialHead
from src.stage4_levelset.energy_functional import (
    CarbideEnergyFunctional,
    init_phi_from_mask,
)
from src.utils.metrics import DiceLoss, EvidentialLoss, dice_score

__all__ = ["InnerLoopTrainer", "OuterLoopSearch", "BilevelOptimizer"]


class InnerLoopTrainer:
    """Inner loop (Chunk 2: implemented).

    One SGD step over Theta_evid, Theta_UNet, beta using the
    routing-blended loss:
      L = w_evid*L_evid + w_unet*L_unet + w_route*L_route + w_energy*E(φ).
    Losses reused via import: EvidentialLoss, DiceLoss,
    UncertaintyWeightedLoss, CarbideEnergyFunctional. R3 NaN guard included.
    """

    def __init__(self, evidential_head: Any, unet: Any,
                 router: Any, config: Dict[str, Any] | None = None) -> None:
        """Store module refs, build reused losses + Adam (per-group LRs)."""
        self.evidential_head = evidential_head
        self.unet = unet
        self.router = router
        self.config = dict(config or {})
        cfg = self.config
        self.w_evid = float(cfg.get("w_evid", 0.3))
        self.w_unet = float(cfg.get("w_unet", 0.5))
        self.w_route = float(cfg.get("w_route", 0.2))
        self.w_energy = float(cfg.get("w_energy", 0.1))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
        self.phi_scale = float(cfg.get("phi_scale", 5.0))
        self._step_count = 0
        self.criterion_evid = EvidentialLoss(
            n_classes=int(cfg.get("n_classes", 2)),
            t_warmup=int(cfg.get("evid_t_warmup", 20)),
        )
        self.criterion_unet = DiceLoss(apply_sigmoid=True)
        self.criterion_route = UncertaintyWeightedLoss(
            gamma=float(cfg.get("route_gamma", 1.0)),
            pos_weight=float(cfg.get("pos_weight", 22.3)),
        )
        self.functional = CarbideEnergyFunctional(
            C0=float(cfg.get("levelset_C0", 1.3)),
            lambda1=float(cfg.get("lambda1", 0.01)),
            lambda2=float(cfg.get("lambda2", 0.001)),
            lambda3=float(cfg.get("lambda3", 0.1)),
            mu=float(cfg.get("levelset_mu", 0.2)),
        )
        self.optimizer = self._build_optimizer()

    def _trainable_params(self) -> List[Any]:
        """Collect requires_grad params from evid head, UNet, router."""
        params: List[Any] = []
        for mod in (self.evidential_head, self.unet, self.router):
            if mod is not None and hasattr(mod, "parameters"):
                params.extend([p for p in mod.parameters() if p.requires_grad])
        return params

    def _build_optimizer(self) -> Any:
        """Adam with per-group LRs (head/UNet/beta); None if no params."""
        cfg = self.config
        groups = []
        for mod, key, default in (
            (self.evidential_head, "lr_head", 1e-5),
            (self.unet, "lr_unet", 2e-4),
            (self.router, "lr_beta", 1e-3),
        ):
            if mod is not None and hasattr(mod, "parameters"):
                ps = [p for p in mod.parameters() if p.requires_grad]
                if ps:
                    groups.append({"params": ps,
                                   "lr": float(cfg.get(key, default))})
        if not groups:
            return None
        return torch.optim.Adam(groups,
                                weight_decay=float(cfg.get("weight_decay", 1e-5)))

    def single_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Forward, NaN-guard, backward, clip, optimizer step.

        batch keys: alpha[B,2,H,W], unet_logits/unet_probs/sam2_probs/
        uncertainty/gt_mask/image [B,1,H,W], epoch int.
        alpha/logits must carry grad_fn from real modules for grad flow.
        Returns {loss, l_evid, l_unet, l_route, l_energy, grad_norm,
        diverged}. Diverged=True skips the step (R3).
        """
        required = ("alpha", "unet_logits", "sam2_probs", "unet_probs",
                    "uncertainty", "gt_mask", "image")
        for k in required:
            if k not in batch:
                raise KeyError(f"single_step batch missing key: {k}")
        epoch = int(batch.get("epoch", 0))
        alpha = batch["alpha"]
        unet_logits = batch["unet_logits"]
        sam2_probs = batch["sam2_probs"]
        unet_probs = batch["unet_probs"]
        uncertainty = batch["uncertainty"]
        gt = batch["gt_mask"]
        image = batch["image"]

        if self.router is not None:
            routing = self.router(sam2_probs, unet_probs, uncertainty)
            blended, w = routing.blended, routing.weights
        else:
            blended, w = unet_probs, torch.zeros_like(unet_probs)

        y_oh = torch.cat([1.0 - gt, gt], dim=1)
        l_evid, _ = self.criterion_evid(alpha, y_oh, epoch=epoch)
        l_unet = self.criterion_unet(unet_logits, gt)
        l_route = self.criterion_route(unet_logits, gt, w)
        self._step_count += 1
        every = max(1, int(self.config.get("energy_eval_every_n_steps", 1)))
        phi0 = init_phi_from_mask(blended, threshold=0.5,
                                  scale=self.phi_scale)
        if self._step_count % every == 0:
            l_energy = self.functional(phi0, image).total
        else:
            l_energy = phi0.new_zeros(())
        total = (self.w_evid * l_evid + self.w_unet * l_unet
                 + self.w_route * l_route + self.w_energy * l_energy)

        def _finite(t: Any) -> bool:
            return bool(torch.isfinite(t).all())
        if not (_finite(total) and _finite(l_evid) and _finite(l_unet)
                and _finite(l_route) and _finite(l_energy)):
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            return {"loss": float("nan"), "l_evid": float("nan"),
                    "l_unet": float("nan"), "l_route": float("nan"),
                    "l_energy": float("nan"), "grad_norm": 0.0,
                    "diverged": True}

        params = self._trainable_params()
        if self.optimizer is not None:
            self.optimizer.zero_grad()
        total.backward()
        grad_norm = 0.0
        if params:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                params, max_norm=self.max_grad_norm))
        if self.optimizer is not None:
            self.optimizer.step()
        return {"loss": float(total.detach().item()),
                "l_evid": float(l_evid.detach().item()),
                "l_unet": float(l_unet.detach().item()),
                "l_route": float(l_route.detach().item()),
                "l_energy": float(l_energy.detach().item()),
                "grad_norm": grad_norm, "diverged": False}


class OuterLoopSearch:
    """Outer loop (Chunk 3: grid live; bayes flagged, default grid)."""

    def __init__(self, param_grid: Dict[str, List[Any]], strategy: str = "grid",
                 seed: int = 42, smoke_inner_steps: int = 2,
                 tracking_uri: str = "sqlite:///experiments/mlruns.db",
                 experiment: str = "ugvf-bilevel",
                 tile_cache_dir: str | None = None,
                 device: str = "auto",
                 head_ckpt: str | None = None,
                 unet_ckpt: str | None = None,
                 inner_steps: int = 30,
                 u_temperature: float = 1.0) -> None:
        """Store grid + MLflow location. Bayes accepted but flagged (R3).

        tile_cache_dir=None keeps the legacy synthetic smoke path (fast unit
        tests). Set it to a directory of cached stage2 .pt tiles to evaluate
        on real data (Priority 2 wiring). inner_steps = real-length inner
        budget per candidate (lambda needs ~1e2 updates to separate).
        u_temperature = production U calibration (1.0 = off).
        """
        if strategy not in ("grid", "bayes"):
            raise ValueError(f"strategy must be 'grid'|'bayes', got {strategy!r}")
        self.param_grid = dict(param_grid)
        self.strategy = strategy
        self.seed = seed
        self.smoke_inner_steps = int(smoke_inner_steps)
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.tile_cache_dir = tile_cache_dir
        self.device = device
        self.head_ckpt = head_ckpt or str(
            _PROJECT_ROOT / "experiments" / "checkpoints"
            / "evidential_stage2_v2" / "best_head.pt")
        self.unet_ckpt = unet_ckpt or str(
            _PROJECT_ROOT / "experiments" / "checkpoints"
            / "unet" / "best_model.pt")
        self._bundle: Dict[str, Any] | None = None
        self.results: List[Dict[str, Any]] = []
        self.inner_steps = int(inner_steps)
        self.u_temperature = float(u_temperature)

    def expand_grid(self) -> List[Dict[str, Any]]:
        """Cartesian product over sorted keys; len == prod(len(v))."""
        import itertools
        keys = sorted(self.param_grid)
        return [dict(zip(keys, combo)) for combo in
                itertools.product(*(self.param_grid[k] for k in keys))]

    def suggest_bayes(self, n_suggest: int = 8) -> List[Dict[str, Any]]:
        """Bayesian interface (flagged): grid first, revisit after (R3)."""
        raise NotImplementedError(
            "Bayes behind flag; run strategy='grid' first, revisit choice "
            "after grid results (Risk R3: oscillation).")

    def _mlflow(self) -> Any:
        """Lazy MLflow handle or None (null-logger fallback)."""
        try:
            import mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment)
            return mlflow
        except Exception as exc:
            log.warning("MLflow backend unavailable (%s) — null logger; "
                        "results still recorded in outer.results.", exc)
            return None

    def _smoke_setup(self, candidate: Dict[str, Any],
                     seed: int) -> Any:
        """Frozen tiny smoke trainer + fresh-batch factory (CPU, seconds).

        Modules are built once; make_batch(step) re-runs their forwards so
        every inner step gets a fresh autograd graph — mirroring a real
        DataLoader. Reusing one batch across steps would backward twice
        through the same graph (torch forbids this).
        """
        import torch.nn as nn
        head = EvidentialHead()
        tiny_unet = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(4, 1, 1))
        router = SoftRouter(beta_init=float(candidate.get("beta", 1.0)))
        cfg = {"lambda1": float(candidate.get("lambda1", 0.01)),
               "lambda2": float(candidate.get("lambda2", 0.001)),
               "lambda3": float(candidate.get("lambda3", 0.1))}

        def make_batch(step: int = 0) -> Dict[str, Any]:
            g = torch.Generator().manual_seed(seed + step)
            image = torch.rand(1, 1, 8, 8, generator=g)
            feats = torch.randn(1, 256, 2, 2, generator=g)
            alpha = head.upsample(head(feats), target_size=(8, 8))
            logits = tiny_unet(image)
            s = alpha.sum(dim=1, keepdim=True)
            return {"alpha": alpha, "unet_logits": logits,
                    "sam2_probs": torch.sigmoid(torch.randn(1, 1, 8, 8,
                                                             generator=g)),
                    "unet_probs": torch.sigmoid(logits),
                    "uncertainty": (2.0 / s).clamp(0.0, 1.0),
                    "gt_mask": (torch.rand(1, 1, 8, 8,
                                            generator=g) > 0.95).float(),
                    "image": image}

        return InnerLoopTrainer(head, tiny_unet, router, cfg), make_batch

    def evaluate_candidate(self, candidate: Dict[str, Any],
                           inner_steps: int | None = None,
                           seed: int | None = None,
                           bootstrap: bool = True) -> float:
        """One outer iter -> val Dice (real cached tiles if configured).

        Real mode (tile_cache_dir): val = router blend Dice on bootstrap
        resample of cached tiles (paired across candidates when seed is
        fixed); inner steps run real module forwards for grad proof.
        Legacy synthetic smoke path otherwise. seed=None -> self.seed.
        """
        steps = self.smoke_inner_steps if inner_steps is None else int(inner_steps)
        tag = len(self.results)
        seed = self.seed if seed is None else int(seed)
        mlf = self._mlflow()
        if mlf is not None:
            mlf.start_run(run_name=f"outer_{tag:03d}")
        try:
            if self.tile_cache_dir is None:
                dice, losses = self._evaluate_synthetic(
                    candidate, steps, seed + tag, mlf)
            else:
                dice, losses = self._evaluate_real(
                    candidate, steps, seed, bootstrap, mlf)
            if mlf is not None:
                mlf.log_params({k: float(v) for k, v in candidate.items()})
                mlf.log_metric("outer/val_dice", dice)
            self.results.append({"candidate": dict(candidate),
                                 "val_dice": dice, "inner_losses": losses})
            return dice
        finally:
            if mlf is not None:
                mlf.end_run()

    def _evaluate_synthetic(self, candidate: Dict[str, Any], steps: int,
                            seed: int, mlf: Any) -> Any:
        """Legacy frozen-tiny smoke path (fast unit tests, no real data)."""
        trainer, make_batch = self._smoke_setup(candidate, seed)
        losses = []
        for j in range(steps):
            out = trainer.single_step({**make_batch(j), "epoch": j})
            losses.append(out["loss"])
            if mlf is not None:
                for k in ("loss", "l_evid", "l_unet", "l_route", "l_energy"):
                    v = out[k]
                    if v == v:
                        mlf.log_metric(f"inner/{k}", v, step=j)
        with torch.no_grad():
            vb = make_batch(steps)
            r = trainer.router(vb["sam2_probs"],
                               torch.sigmoid(vb["unet_logits"]),
                               vb["uncertainty"])
            dice = dice_score(r.blended.cpu().numpy(),
                              vb["gt_mask"].cpu().numpy())
        return dice, losses

    def _real_bundle(self) -> Dict[str, Any]:
        """Shared real-data bundle: tiles + YOLO boxes + box-prompted branches.

        Built once per search; per-candidate module copies keep evaluations
        independent. SAM2 branch outputs are recomputed with real YOLO boxes
        (grid fallback where box=None); head/UNet copies carry grad through
        recomputed forwards (fresh graph per inner step). Box-vs-GT overlap
        is logged per tile as a prompt-quality diagnostic (no filtering —
        filtering by GT would bias the search).
        """
        if self._bundle is not None:
            return self._bundle
        from src.stage1_yolo.inference import YOLODetector
        from src.stage2_sam2.sam2_wrapper import SAM2Wrapper
        from src.stage3_unet.model import UNet, load_carde_weights
        if not self.tile_cache_dir:
            raise ValueError("tile_cache_dir is not set (real-data path)")
        paths = sorted(Path(self.tile_cache_dir).glob("*.pt"))
        if not paths:
            raise FileNotFoundError(
                f"No cached tiles in {self.tile_cache_dir}")
        dev = self.device if self.device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu")
        tiles = [torch.load(str(p), weights_only=False) for p in paths]
        wrapper = SAM2Wrapper(
            checkpoint=str(_PROJECT_ROOT / "models" / "sam2"
                           / "sam2.1_hiera_large.pt"),
            config_file=str(_PROJECT_ROOT / "models" / "sam2"
                            / "sam2.1_hiera_large.yaml"),
            device=dev, mock_mode=False)
        if Path(self.head_ckpt).exists():
            wrapper.load_head(self.head_ckpt)
        unet = UNet(in_channels=2, out_channels=1).to(dev)
        if Path(self.unet_ckpt).exists():
            unet = load_carde_weights(unet, self.unet_ckpt, device=dev)
        wrapper.eval()
        unet.eval()  # eval mode: BN/dropout fixed => deterministic evals
        try:
            detector = YOLODetector(device=dev)
        except Exception as exc:
            log.warning("YOLO unavailable in harness (%s) — all bypass.", exc)
            detector = None
        feats, boxes, branch = [], [], []
        with torch.no_grad():
            for t in tiles:
                img1 = t["image"].unsqueeze(0).to(dev)
                img2 = t["image_2ch"].unsqueeze(0).to(dev)
                feats.append(wrapper.encode(img1))
                box = None
                if detector is not None:
                    try:
                        box = detector.detect(img1).best_box
                    except Exception:
                        box = None
                r = wrapper.predict(img1, box=box)
                up = torch.sigmoid(unet(img2))
                boxes.append(None if box is None else box.detach().cpu())
                branch.append({
                    "sam2": r.probs.detach().cpu(),
                    "unet": up.detach().cpu(),
                    "U": r.u_composite.detach().cpu(),
                    "gt": t["gt_mask"].detach().cpu(),
                })
                gtn = (t["gt_mask"].numpy() > 0.5)[0]
                H, W = gtn.shape
                if box is None:
                    log.info("  tile %s: box=None (gate bypass)", t["stem"])
                else:
                    x0, y0, x1, y1 = (max(int(round(float(v))), 0)
                                      for v in box.view(-1).tolist())
                    x1, y1 = min(x1, W), min(y1, H)
                    inside = gtn[y0:y1, x0:x1]
                    log.info("  tile %s: box=%s GTfrac-in-box=%.3f (tile %.3f)",
                             t["stem"],
                             [round(float(v), 1) for v in box.view(-1).tolist()],
                             float(inside.mean()) if inside.size else 0.0,
                             float(gtn.mean()))
        self._bundle = {"tiles": tiles, "features": feats, "device": dev,
                        "boxes": boxes, "branch": branch,
                        "head0": wrapper.evidential_head, "unet0": unet}
        return self._bundle

    def _evaluate_real(self, candidate: Dict[str, Any], steps: int,
                       seed: int, bootstrap: bool, mlf: Any) -> Any:
        """Real-data evaluation: inner steps on real tiles, val on resample."""
        import copy
        bundle = self._real_bundle()
        tiles, feats = bundle["tiles"], bundle["features"]
        dev, n = bundle["device"], len(tiles)
        head = copy.deepcopy(bundle["head0"])
        unet = copy.deepcopy(bundle["unet0"])
        router = SoftRouter(beta_init=float(candidate.get("beta", 1.0)))
        cfg = {"lambda1": float(candidate.get("lambda1", 0.01)),
               "lambda2": float(candidate.get("lambda2", 0.001)),
               "lambda3": float(candidate.get("lambda3", 0.1))}
        trainer = InnerLoopTrainer(head, unet, router, cfg)
        hw = tuple(tiles[0]["gt_mask"].shape[-2:])
        losses, epoch = [], 0
        for j in range(steps):
            for t in range(n):
                img2 = tiles[t]["image_2ch"].unsqueeze(0).to(dev)
                gt = tiles[t]["gt_mask"].unsqueeze(0).to(dev).float()
                sp = bundle["branch"][t]["sam2"].to(dev)
                alpha = head.upsample(head(feats[t]), target_size=hw)
                logits = unet(img2)
                S = alpha.sum(dim=1, keepdim=True)
                U = apply_temperature((2.0 / S).clamp(0.0, 1.0),
                                      self.u_temperature)
                out = trainer.single_step({
                    "alpha": alpha, "unet_logits": logits,
                    "sam2_probs": sp, "unet_probs": torch.sigmoid(logits),
                    "uncertainty": U, "gt_mask": gt,
                    "image": img2.mean(dim=1, keepdim=True), "epoch": epoch})
                epoch += 1
                losses.append(out["loss"])
                if mlf is not None and out["loss"] == out["loss"]:
                    mlf.log_metric("inner/loss", out["loss"], step=epoch)
        rng = np.random.default_rng(seed)  # fixed seed => paired comparisons
        idx = rng.integers(0, n, n) if bootstrap else np.arange(n)
        dices = []
        with torch.no_grad():
            # Validate the POST-INNER state (trained copies): bilevel-correct.
            # Validating frozen branch outputs instead would make inner
            # training provably irrelevant to selection (caught 2026-09).
            for t in idx:
                ti = int(t)
                alpha_v = head.upsample(head(feats[ti]), target_size=hw)
                img_v = tiles[ti]["image_2ch"].unsqueeze(0).to(dev)
                logits_v = unet(img_v)
                Sv = alpha_v.sum(dim=1, keepdim=True)
                Uv = apply_temperature((2.0 / Sv).clamp(0.0, 1.0),
                                       self.u_temperature)
                sp_v = bundle["branch"][ti]["sam2"].to(dev)
                up_v = torch.sigmoid(logits_v)
                rr = trainer.router(sp_v, up_v, Uv)
                gb, _gw = apply_prompt_gate(
                    rr.blended, up_v, rr.weights,
                    prompt_mask(bundle["boxes"][ti], 1, dev))
                dices.append(dice_score(
                    gb.cpu().numpy(),
                    tiles[ti]["gt_mask"].unsqueeze(0).numpy()))
        return float(np.mean(dices)), losses

    def best(self) -> Dict[str, Any] | None:
        """Selected (beta, lambda) tuple + val metric that selected it."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: r["val_dice"])


class BilevelOptimizer:
    """Thin orchestration (Chunk 4): outer search, best tracking, R3 guard."""

    def __init__(self, inner: InnerLoopTrainer,
                 outer: OuterLoopSearch,
                 config: Dict[str, Any] | None = None) -> None:
        """Store inner/outer + config. `inner` reserved for real-data path."""
        self.inner = inner
        self.outer = outer
        self.config = dict(config or {})

    def run(self, dry_run: bool = True,
            max_candidates: int | None = None,
            seed: int | None = None,
            inner_steps: int | None = None) -> Dict[str, Any]:
        """Run outer candidates; dry_run caps to smoke subset (default 3).

        Each candidate logs one MLflow parent run via
        OuterLoopSearch.evaluate_candidate. Stops early on R3 divergence.
        seed=None -> outer.seed (fixed seed pairs bootstrap comparisons).
        Returns {best_candidate, best_val_dice, n_evaluated, dry_run}.
        """
        cands = self.outer.expand_grid()
        if dry_run:
            cap = int(max_candidates or self.config.get("smoke_max_candidates", 3))
            cands = cands[:cap]
        if inner_steps is None:
            inner_steps = (self.outer.smoke_inner_steps if dry_run
                           else self.outer.inner_steps)
        n = 0
        for cand in cands:
            self.outer.evaluate_candidate(cand, inner_steps=inner_steps,
                                          seed=seed)
            n += 1
            last = self.outer.results[-1]["inner_losses"]
            if self.is_diverged(last):
                break
        best = self.outer.best()
        return {"best_candidate": (best["candidate"] if best else None),
                "best_val_dice": (best["val_dice"] if best else float("nan")),
                "n_evaluated": n, "dry_run": bool(dry_run)}

    @staticmethod
    def is_diverged(loss_history: List[float]) -> bool:
        """R3: True on NaN/Inf or last > 3x first (explosion)."""
        if not loss_history:
            return False
        xs = [float(v) for v in loss_history]
        if any(v != v or v in (float("inf"), float("-inf")) for v in xs):
            return True
        first = xs[0]
        if first == first and abs(first) > 1e-12:
            if xs[-1] / (abs(first) + 1e-12) > 3.0:
                return True
        return False
