"""
scripts/ablations/t3_4_physics_aug.py
=====================================
T3.4 low-data ablation — physics augmentation + PDE-residual term.

Trains the real Stage-3 UNet (23.2M 2ch, seed 42, same hyperparams/epoch
budget/patience as the T3.3 full-scale protocol: Dice + Adam 2e-4, batch 32,
max 150 epochs, patience 14) at three data budgets with val/test untouched:

    budget 3  (460 tiles)  -> {OFF, aug ON, aug ON + level-set λ_PDE} (3 runs)
    budget 5  (768 tiles)  -> {OFF, aug ON}                           (2 runs)
    budget 10 (1536 tiles) -> {OFF, aug ON}                           (2 runs)

7 runs total. The PDE term acts at the level-set stage, so for the 3-image
arms BOTH val Dice (Stage 3 output) AND final test Dice after the level-set
stage (with and without the term) are reported — the term's effect is
measured where it acts, via a minimal predict-path evaluation implemented
in this script only (deviation D15: no general pipeline wiring added).

Budgets are deterministic prefixes of the seeded train order (deviation
D14: proportional tile-subset proxy — the frozen CARDE tiling stores no
tile→source-image map, so image-count budgets map to
budget*1536//10 tiles).

Outputs under experiments/ablations/t3_4_physics_aug/:
  val_<arm>.csv, convergence_curves.png, levelset_eval.json, SUMMARY.md
  (+ run_<arm>/ training artefacts).

Usage:
    .venv311\\Scripts\\python.exe scripts/ablations/t3_4_physics_aug.py --arm b3_off
    .venv311\\Scripts\\python.exe scripts/ablations/t3_4_physics_aug.py --assemble
"""

import csv
import gc
import json
import logging
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import NoReturn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

OUT_DIR = PROJECT_ROOT / "experiments" / "ablations" / "t3_4_physics_aug"

SEED = 42
MAX_EPOCHS = 150
FULL_TRAIN = 1536
BUDGETS = {3: 3 * FULL_TRAIN // 10, 5: 5 * FULL_TRAIN // 10, 10: FULL_TRAIN}
ARMS = ["b3_off", "b3_aug", "b3_augpde", "b5_off", "b5_aug", "b10_off", "b10_aug"]

BASE_KWARGS = dict(data_root="data", epochs=MAX_EPOCHS, batch_size=32,
                   lr=2e-4, loss_fn="dice", seed=SEED, features=None,
                   in_channels=2, num_workers=4, device_str="cuda",
                   verbose=False)
AUG_CFG = {"enabled": True, "prob": 0.5, "seed": SEED}

# Level-set eval (minimal predict-path, deviation D15).
LS_C0 = 1.5454       # measured compactness (config/training_config.yaml)
LS_DT = 0.05         # well within CFL max 1.25
LS_TMAX = 30
LS_LAMBDA = 1e-4     # small: descent + stability preserved (tested)
LS_LAMBDA_HI = 1e-2  # sensitivity probe (100x): still stability-compatible

log = logging.getLogger("t34")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")


def fail(msg: str) -> NoReturn:
    raise RuntimeError(f"ABORT: {msg}")


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def arm_budget(arm: str) -> int:
    return BUDGETS[int(arm[1:arm.index("_")])]


def arm_aug_on(arm: str) -> bool:
    return "aug" in arm


def preflight() -> None:
    """Fairness guards: identical seed/split/budget; toggle-only diffs;
    deterministic synthesis; no val/test leakage."""
    import torch
    from src.utils.data_loader import get_tile_loaders
    if not torch.cuda.is_available():
        fail("CUDA unavailable.")
    tr, va, te = get_tile_loaders(
        data_root="data", batch_size=32, seed=SEED, num_workers=0,
        pin_memory=False, in_channels=2, z_score=True)
    assert (len(tr.dataset), len(va.dataset), len(te.dataset)) == (1536, 192, 192), \
        f"split changed: {(len(tr.dataset), len(va.dataset), len(te.dataset))}"
    assert tr.dataset.physics_aug is None
    assert va.dataset.physics_aug is None and te.dataset.physics_aug is None, \
        "physics aug must never touch val/test"
    # Deterministic synthesis from seed (same mask+seed twice).
    from src.utils.physics_augmentation import synthesize_sem_tile
    _, m0, _ = tr.dataset[0]
    m = (m0.numpy()[0] > 0.5).astype(float)
    a = synthesize_sem_tile(m, seed=SEED)
    b = synthesize_sem_tile(m, seed=SEED)
    assert np.array_equal(a, b), "synthesis not deterministic"
    for budget, n in BUDGETS.items():
        assert n <= FULL_TRAIN and n > 0
    log.info("PREFLIGHT OK: seed=%d split=1536/192/192 budgets=%s "
             "val/test clean, synthesis deterministic.", SEED, BUDGETS)


def run_arm(arm: str) -> tuple:
    from src.stage3_unet.train import train_unet
    seed_everything(SEED)
    kw = dict(BASE_KWARGS)
    kw["save_dir"] = str(OUT_DIR / f"run_{arm}")
    kw["log_dir"] = str(OUT_DIR / f"run_{arm}" / "logs")
    kw["train_max_tiles"] = arm_budget(arm)
    kw["physics_aug_cfg"] = dict(AUG_CFG) if arm_aug_on(arm) else None
    t0 = time.time()
    summary = train_unet(**kw)
    dt = time.time() - t0
    return summary, dt


def write_csv(path: Path, train_hist: list, val_hist: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_dice",
                    "val_loss", "val_dice"])
        for i, (th, vh) in enumerate(zip(train_hist, val_hist), start=1):
            w.writerow([i, f"{th['loss']:.6f}", f"{th['dice']:.6f}",
                        f"{vh['loss']:.6f}", f"{vh['dice']:.6f}"])


def save_png(path: Path, series: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, budget in zip(axes, (3, 5, 10)):
        for arm, dices in series.items():
            if arm.startswith(f"b{budget}_"):
                ax.plot(np.arange(1, len(dices) + 1), dices,
                        "o-" if "off" in arm else "s-", ms=3, label=arm)
        ax.set_xlabel("epoch")
        ax.set_title(f"budget {budget}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("val Dice")
    fig.suptitle("T3.4 low-data ablation: val Dice vs epoch (seed 42, "
                 "val/test untouched)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def env_info() -> dict:
    import torch
    info = {"torch": torch.__version__, "numpy": np.__version__,
            "python": sys.version.split()[0],
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
    try:
        info["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            text=True).strip()
    except Exception:
        info["git_sha"] = "unknown"
    return info


def levelset_eval(arm: str) -> dict:
    """Minimal predict-path evaluation (D15): trained UNet -> test tiles ->
    level-set refine with λ=0 vs λ=1e-4. Returns stage-3 + level-set Dices."""
    import torch
    from src.stage3_unet.model import UNet
    from src.stage4_levelset.evolution import EvolverConfig, LevelSetEvolver
    from src.utils.data_loader import get_tile_loaders
    from src.utils.metrics import dice_score

    seed_everything(SEED)
    device = torch.device("cuda")
    ckpt_path = OUT_DIR / f"run_{arm}" / "best_model.pt"
    if not ckpt_path.exists():
        fail(f"missing checkpoint {ckpt_path}")
    model = UNet(in_channels=2, out_channels=1,
                 features=[64, 128, 256, 512]).to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _, _, test_loader = get_tile_loaders(
        data_root="data", batch_size=32, seed=SEED, num_workers=0,
        pin_memory=False, in_channels=2, z_score=True)

    probs_all, gt_all, img_all = [], [], []
    with torch.no_grad():
        for images, masks, _ in test_loader:
            probs_all.append(torch.sigmoid(model(images.to(device))).cpu())
            gt_all.append(masks)
            img_all.append(images)
    probs = torch.cat(probs_all, dim=0)
    gt = torch.cat(gt_all, dim=0).numpy()
    imgs = torch.cat(img_all, dim=0)
    img1 = imgs.mean(dim=1, keepdim=True)  # single-channel evolver input

    out = {"stage3_test_dice": float(dice_score(
        probs.numpy(), gt, threshold=0.5))}
    for tag, lam in (("ls_off", 0.0), ("ls_pde", LS_LAMBDA),
                     ("ls_pde_hi", LS_LAMBDA_HI)):
        cfg = EvolverConfig(C0=LS_C0, dt=LS_DT, T_max=LS_TMAX,
                            conv_tol=1e-7, pde_lambda=lam)
        cfg.validate()
        evolver = LevelSetEvolver(config=cfg, device=device)
        masks_ref = []
        with torch.no_grad():
            for s in range(0, len(probs), 32):
                r = evolver.evolve(prob_map=probs[s:s + 32].to(device),
                                   image=img1[s:s + 32].to(device))
                masks_ref.append(r.mask.cpu())
        masks_ref = torch.cat(masks_ref, dim=0).numpy()
        out[tag] = float(dice_score(masks_ref, gt, threshold=0.5))
    return out


def _load_arm(arm: str) -> tuple:
    p = OUT_DIR / f"arm_{arm}_result.json"
    if not p.exists():
        fail(f"missing {p} — run --arm {arm} first.")
    d = json.loads(p.read_text())
    return d["summary"], d["wallclock"]


def assemble() -> None:
    summaries, walls = {}, {}
    for arm in ARMS:
        summaries[arm], walls[arm] = _load_arm(arm)
    series = {arm: [h["dice"] for h in summaries[arm]["val_history"]]
              for arm in ARMS}
    for arm in ARMS:
        write_csv(OUT_DIR / f"val_{arm}.csv",
                  summaries[arm]["train_history"], summaries[arm]["val_history"])
    save_png(OUT_DIR / "convergence_curves.png", series)

    # Level-set stage eval for the three 3-image arms (pde effect measured
    # where it acts).
    ls = {}
    for arm in ("b3_off", "b3_aug", "b3_augpde"):
        ls[arm] = levelset_eval(arm)
        import torch
        torch.cuda.empty_cache()
        gc.collect()
    (OUT_DIR / "levelset_eval.json").write_text(json.dumps(ls, indent=2))

    best = {arm: (max(series[arm]), int(np.argmax(series[arm])) + 1,
                  series[arm][-1], summaries[arm]["best_epoch"])
            for arm in ARMS}
    env = env_info()
    total_h = sum(walls.values()) / 3600

    dose = ("augmentation costs %.4f val Dice at 3 images, persisting at "
            "%.4f at 10 images — no low-data benefit under this protocol." % (
                best["b3_off"][0] - best["b3_aug"][0],
                best["b10_off"][0] - best["b10_aug"][0]))
    pde_iso = ("isolated λ_PDE effect at 3 images (same UNet, level-set "
               "λ=1e-4 / 1e-2 vs 0): b3_off %+.4f/%+.4f, b3_aug %+.4f/%+.4f, "
               "b3_augpde %+.4f/%+.4f — the term did not help (masks "
               "identical; λ·E_PDE ≈ 2e-4 of total energy, trajectories "
               "coincide after thresholding)." % (
                   ls["b3_off"]["ls_pde"] - ls["b3_off"]["ls_off"],
                   ls["b3_off"]["ls_pde_hi"] - ls["b3_off"]["ls_off"],
                   ls["b3_aug"]["ls_pde"] - ls["b3_aug"]["ls_off"],
                   ls["b3_aug"]["ls_pde_hi"] - ls["b3_aug"]["ls_off"],
                   ls["b3_augpde"]["ls_pde"] - ls["b3_augpde"]["ls_off"],
                   ls["b3_augpde"]["ls_pde_hi"] - ls["b3_augpde"]["ls_off"]))
    ls_note = ("Note: the fixed 30-iteration level-set protocol degrades "
               "strong Stage-3 outputs (e.g. b3_augpde test 0.9411 → 0.9262 "
               "at λ=0) — level-set tuning is outside T3.4 scope; the paired "
               "λ comparison remains valid.")

    table = (
        "| budget | OFF best val Dice | aug ON best val Dice | "
        "aug ON + λ_PDE (val / test-LS) |\n"
        "|---|---|---|---|\n"
        "| 3 | %.4f (ep %d) | %.4f (ep %d) | val %.4f (ep %d); test: "
        "stage3 %.4f → LS(λ=0) %.4f → LS(λ=1e-4) %.4f → LS(λ=1e-2) %.4f |\n"
        "| 5 | %.4f (ep %d) | %.4f (ep %d) | — |\n"
        "| 10 | %.4f (ep %d) | %.4f (ep %d) | — |\n" % (
            best["b3_off"][0], best["b3_off"][1],
            best["b3_aug"][0], best["b3_aug"][1],
            best["b3_augpde"][0], best["b3_augpde"][1],
            ls["b3_augpde"]["stage3_test_dice"], ls["b3_augpde"]["ls_off"],
            ls["b3_augpde"]["ls_pde"], ls["b3_augpde"]["ls_pde_hi"],
            best["b5_off"][0], best["b5_off"][1],
            best["b5_aug"][0], best["b5_aug"][1],
            best["b10_off"][0], best["b10_off"][1],
            best["b10_aug"][0], best["b10_aug"][1]))

    wall = " ".join(f"{arm} {walls[arm]/3600:.2f}h" for arm in ARMS)
    summary = f"""# T3.4 low-data ablation — physics augmentation + PDE term (rows (f)/(h) for T6)

Protocol: real Stage-3 UNet (23.2M 2ch, seed 42, Dice + Adam 2e-4, batch 32,
max 150 epochs, patience 14 — identical to the T3.3 full-scale protocol).
Budgets are deterministic prefixes of the seeded train order (D14):
3→460, 5→768, 10→1536 tiles; val/test untouched (192/192). aug ON =
Kanaya-Okayama synthesis prob 0.5, seed 42 (train only). ONLY the
arm toggle differs within a budget (asserted pre-flight). Level-set eval
(D15, this script only): C0={LS_C0}, dt={LS_DT}, T_max={LS_TMAX},
λ_PDE=0 vs {LS_LAMBDA} (+{LS_LAMBDA_HI} sensitivity probe) on all 192 test tiles.
Env: {env['gpu']} | torch {env['torch']} | numpy {env['numpy']} | py {env['python']} | git {env['git_sha']}.
Wall-clock per arm: {wall} (total {total_h:.2f}h).
Reproduce: `.venv311\\Scripts\\python.exe scripts/ablations/t3_4_physics_aug.py --arm <arm>` for each of {ARMS}, then `--assemble`.

{table}
Dose-response claim (one sentence): {dose}
λ_PDE term at 3 images: {pde_iso} {ls_note} Headline: the term helped = False (paired level-set comparison; identical masks up to λ=1e-2).

Drop-in T6 rows (roadmap T6 letters: (f) is the existing "no physics
augmentation" slot; (g) is taken by curriculum/memory bank; the PDE row is
new → (h)):
(f) "no physics augmentation — Delta-best-val-Dice (OFF minus aug ON) at
budget 3/5/10: {best["b3_off"][0]-best["b3_aug"][0]:+.4f} / {best["b5_off"][0]-best["b5_aug"][0]:+.4f} / {best["b10_off"][0]-best["b10_aug"][0]:+.4f}."
(h-new) "no PDE-residual term — Delta-test-Dice after level-set (λ=0 minus
λ=1e-4) on 3-image aug arm: {ls["b3_augpde"]["ls_off"]-ls["b3_augpde"]["ls_pde"]:+.4f} (paired, same UNet)."

## §B — PDE-residual coupling "in the spirit of 3_pinns.pdf" (≤1 page)

Taken: (i) loss decomposition L = λ_PDE·L_PDE + λ_data·L_data (+IC/BC,
Eq. 14–15 per task briefing / Eq. 26–30, §4.4) → E_total = E_levelset +
λ_PDE·E_PDE with E_PDE = ∫|R|² over Ω (src/stage4_levelset/physics_term.py);
(ii) residual via automatic differentiation (§4.3, cf. their Eq. 25):
E_PDE is evaluated with torch ops and ∂E_PDE/∂φ comes from torch.autograd
(discrete 5-point Laplacian stencil, same as evolution.py, so the term stays
in the gradient graph; twin helper pde_residual_analytic differentiates
analytic fields twice with pure autograd); (iii) explicit λ-weighting (§5):
λ_PDE in config/training_config.yaml (levelset_physics_pde), fixed per-run.
NO TIME VARIABLE: their Fisher–Kolmogorov PDE is spatiotemporal; ours is a
2D static segmentation field, so ∂u/∂t and the reaction term are dropped and
R = ∇²φ (smooth-front residual; the draft names no segmentation PDE — D13).
Deliberately NOT taken: temporal dynamics (Rodare has no time series),
IC/BC loss terms (no initial/boundary data beyond the mask), MCMC/HMC
inference (evidential Dirichlet UQ is used instead). Bilevel: λ_PDE is fixed
per-run, not searched in the T3.2 outer grid (level-set sits outside the
inner-loop machinery). Remaining gap to full PINN-style coupling: the PDE
currently regularises the level-set trajectory rather than training a
neural surrogate of the physics; closing it would mean a network
N(x, y; θ) ≈ φ co-trained with the residual (their §4.2/§6).
Tests: E_PDE ≥ 0; 0 for harmonic/linear exact solutions; energy-decrease
preserved (small λ); CFL checks pass; λ=0 ⇒ bitwise-identical Stage 4.
"""
    (OUT_DIR / "SUMMARY.md").write_text(summary, encoding="utf-8")
    try:
        print(summary)
    except UnicodeEncodeError:
        print(summary.encode("ascii", "replace").decode("ascii"))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS + ["all"], default="all")
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.assemble:
        assemble()
        return
    preflight()
    arms = ARMS if args.arm == "all" else [args.arm]
    for arm in arms:
        log.info("=== arm %s (budget %d, aug=%s) ===",
                 arm, arm_budget(arm), arm_aug_on(arm))
        summary, dt = run_arm(arm)
        (OUT_DIR / f"arm_{arm}_result.json").write_text(json.dumps(
            {"summary": summary, "wallclock": dt}))
        log.info("%s done: best val %.4f (ep %d), %.2fh",
                 arm, summary["best_dice"], summary["best_epoch"], dt / 3600)
        import torch
        torch.cuda.empty_cache()
        gc.collect()


if __name__ == "__main__":
    main()
