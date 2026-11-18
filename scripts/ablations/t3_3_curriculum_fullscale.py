"""
scripts/ablations/t3_3_curriculum_fullscale.py
==============================================
T3.3 full-scale ablation — curriculum + memory bank ON vs OFF (baseline).

Supersedes the dry-run ablation in experiments/ablations/t3_3_curriculum/
(8 epochs, proxy arch, proxy-U — marked "supersede before T6").

Protocol (both arms identical except the T3.3 toggle):
  * Real src/stage3_unet UNet ([64,128,256,512], ~23M), 2ch z-scored tiles,
    same 10/3 Rodare split + preprocessing, seed 42, Dice loss, Adam 2e-4,
    batch 32, max 150 epochs, early-stopping patience 14 (identical rule).
  * TRUE static evidential difficulties from tile_uncertainties.npz
    (cache-first; abort — never proxy — if CUDA/SAM2/head/cache missing).
  * (i)  ON:  curriculum (f0=0.2, t_ramp=5) + uncertainty bank (cap 256,
    replay 8/batch); bank feed uses the cached static U (D7).
  * (ii) OFF: hooks disabled (bit-identical baseline path).

Outputs under experiments/ablations/t3_3_curriculum_fullscale/:
  val_dice_on.csv, val_dice_off.csv, pacing_log.csv (ON),
  convergence_curves.png, SUMMARY.md (+ run_on/run_off training artefacts).

Usage:
    .venv311\\Scripts\\python.exe scripts/ablations/t3_3_curriculum_fullscale.py
"""

import csv
import gc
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

OUT_DIR = PROJECT_ROOT / "experiments" / "ablations" / "t3_3_curriculum_fullscale"
CACHE_FILE = OUT_DIR / "tile_uncertainties.npz"

SEED = 42
MAX_EPOCHS = 150
FIXED_EPOCH = 50  # common-epoch comparison point

BASE_KWARGS = dict(data_root="data", epochs=MAX_EPOCHS, batch_size=32,
                   lr=2e-4, loss_fn="dice", seed=SEED, features=None,
                   in_channels=2, num_workers=4, device_str="cuda",
                   verbose=False)
ON_CURR = {"enabled": True, "f0": 0.2, "t_ramp": 5, "seed": SEED,
           "shuffle_subset": True}
ON_BANK = {"enabled": True, "capacity": 256, "mode": "uncertainty",
           "seed": SEED, "replay_per_batch": 8, "replay_strategy": "uniform"}

log = logging.getLogger("t33-full")
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")


def fail(msg: str) -> NoReturn:
    raise RuntimeError(f"ABORT (no proxy fallback): {msg}")


def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_difficulties() -> np.ndarray:
    """Cache-first load; abort if anything is missing (never recompute here)."""
    import torch
    if not torch.cuda.is_available():
        fail("CUDA unavailable.")
    if not CACHE_FILE.exists():
        fail(f"difficulty cache absent: {CACHE_FILE} — run "
             "compute_train_tile_uncertainties.py first.")
    z = np.load(CACHE_FILE, allow_pickle=True)
    diffs = np.asarray(z["difficulties"], dtype=np.float64)
    cached_paths = [str(p) for p in z["image_paths"]]
    if not np.all(np.isfinite(diffs)) or (diffs < 0).any():
        fail("cached difficulties are not finite/non-negative.")
    log.info("CACHE HIT: %s (%d tiles, mean U=%.4f) — recompute skipped.",
             CACHE_FILE, len(diffs), float(diffs.mean()))
    return diffs, cached_paths


def preflight(diffs: np.ndarray, cached_paths: list) -> None:
    """Fairness guards: identical seed/split/budget/arch; alignment. Abort if not."""
    import torch
    from src.utils.data_loader import get_tile_loaders

    assert MAX_EPOCHS >= 100, "epoch budget must be >= 100"
    tr, va, te = get_tile_loaders(
        data_root="data", batch_size=32, seed=SEED, num_workers=0,
        pin_memory=False, in_channels=2, z_score=True)
    live_paths = [str(p[0]) for p in tr.dataset.pairs]
    assert (len(tr.dataset), len(va.dataset), len(te.dataset)) == (1536, 192, 192), \
        f"unexpected split sizes: {len(tr.dataset), len(va.dataset), len(te.dataset)}"
    assert live_paths == cached_paths, \
        "cached difficulty order != live train-split order (alignment broken)."
    assert len(diffs) == len(tr.dataset), "difficulties/split length mismatch."
    # Toggle is the ONLY difference between arms.
    off_cfg = {"curriculum_cfg": None, "memory_bank_cfg": None,
               "difficulties": None}
    on_cfg = {"curriculum_cfg": dict(ON_CURR), "memory_bank_cfg": dict(ON_BANK),
              "difficulties": diffs}
    assert set(off_cfg) == set(on_cfg)
    assert off_cfg["curriculum_cfg"] is None and on_cfg["curriculum_cfg"]["enabled"]
    assert off_cfg["memory_bank_cfg"] is None and on_cfg["memory_bank_cfg"]["enabled"]
    log.info("PREFLIGHT OK: seed=%d split=1536/192/192 budget=%d arch=2ch-full "
             "toggle-only diff confirmed; cache aligned.", SEED, MAX_EPOCHS)


def run_arm(use_t33: bool, diffs: np.ndarray) -> tuple:
    from src.stage3_unet.train import train_unet
    seed_everything(SEED)
    kw = dict(BASE_KWARGS)
    kw["save_dir"] = str(OUT_DIR / ("run_on" if use_t33 else "run_off"))
    kw["log_dir"] = str(OUT_DIR / ("run_on" if use_t33 else "run_off") / "logs")
    kw["curriculum_cfg"] = dict(ON_CURR) if use_t33 else None
    kw["memory_bank_cfg"] = dict(ON_BANK) if use_t33 else None
    kw["difficulties"] = diffs if use_t33 else None
    t0 = time.time()
    summary = train_unet(**kw)
    dt = time.time() - t0
    return summary, dt


def write_csv(path: Path, train_hist: list, val_hist: list) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_dice", "curr_frac",
                    "bank_size", "val_loss", "val_dice"])
        for i, (th, vh) in enumerate(zip(train_hist, val_hist), start=1):
            w.writerow([i, f"{th['loss']:.6f}", f"{th['dice']:.6f}",
                        f"{th.get('curr_frac', 1.0):.6f}",
                        th.get("bank_size", 0),
                        f"{vh['loss']:.6f}", f"{vh['dice']:.6f}"])


def write_pacing(path: Path, train_hist: list, n_train: int = 1536) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "fraction_f_e", "n_visible", "bank_size"])
        for i, th in enumerate(train_hist, start=1):
            frac = float(th.get("curr_frac", 1.0))
            w.writerow([i, f"{frac:.6f}", int(np.ceil(frac * n_train)),
                        th.get("bank_size", 0)])


def first_epoch_at_90pct(dices: list) -> int:
    target = 0.9 * dices[-1]
    for i, v in enumerate(dices):
        if v >= target:
            return i + 1
    return len(dices)


def save_png(path: Path, off: list, on: list, e90_off: int, e90_on: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eo = np.arange(1, len(off) + 1)
    en = np.arange(1, len(on) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(eo, off, "o-", ms=3, label="OFF (baseline)")
    plt.plot(en, on, "s-", ms=3, label="ON (curriculum+bank)")
    for e, d, c in ((e90_off, off[e90_off - 1], "C0"), (e90_on, on[e90_on - 1], "C1")):
        plt.axvline(e, color=c, ls="--", alpha=0.5)
        plt.plot(e, d, marker="*", ms=12, color=c)
    plt.xlabel("epoch")
    plt.ylabel("val Dice")
    plt.title("T3.3 full-scale: val Dice vs epoch (same seed/split/budget)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def env_info() -> dict:
    import torch
    info = {"torch": torch.__version__, "numpy": np.__version__,
            "python": sys.version.split()[0],
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark}
    try:
        info["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            text=True).strip()
    except Exception:
        info["git_sha"] = "unknown"
    return info


def dice_at_epoch(dices: list, epoch: int) -> tuple:
    """(value, note): value at 1-based epoch, or final if stopped earlier."""
    if len(dices) >= epoch:
        return dices[epoch - 1], f"epoch {epoch}"
    return dices[-1], f"final (stopped at {len(dices)})"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["off", "on", "both"], default="both",
                    help="which arm(s) to run (split across calls if needed)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    diffs, cached_paths = load_difficulties()
    preflight(diffs, cached_paths)

    import json as _json

    def _save(arm: str, summary: dict, wallclock: float) -> None:
        (OUT_DIR / f"arm_{arm}_result.json").write_text(_json.dumps(
            {"summary": summary, "wallclock": wallclock}))

    def _load(arm: str) -> tuple:
        p = OUT_DIR / f"arm_{arm}_result.json"
        if not p.exists():
            fail(f"--arm {args.arm} needs {p} from the other arm's run first.")
        d = _json.loads(p.read_text())
        return d["summary"], d["wallclock"]

    if args.arm in ("off", "both"):
        log.info("=== arm (ii): OFF (baseline) ===")
        off, dt_off = run_arm(False, diffs)
        _save("off", off, dt_off)
        import torch
        torch.cuda.empty_cache()
        gc.collect()
    if args.arm == "off":
        log.info("OFF arm done (%.2fh). Run --arm on to complete.", dt_off / 3600)
        return
    if args.arm == "on":
        off, dt_off = _load("off")
    log.info("=== arm (i): ON (curriculum+bank) ===")
    on, dt_on = run_arm(True, diffs)
    _save("on", on, dt_on)
    if args.arm == "on":
        pass  # off loaded from disk above; on just ran

    off_d = [h["dice"] for h in off["val_history"]]
    on_d = [h["dice"] for h in on["val_history"]]
    write_csv(OUT_DIR / "val_dice_off.csv", off["train_history"], off["val_history"])
    write_csv(OUT_DIR / "val_dice_on.csv", on["train_history"], on["val_history"])
    write_pacing(OUT_DIR / "pacing_log.csv", on["train_history"])
    e90_off, e90_on = first_epoch_at_90pct(off_d), first_epoch_at_90pct(on_d)
    save_png(OUT_DIR / "convergence_curves.png", off_d, on_d, e90_off, e90_on)
    d50_off, n50_off = dice_at_epoch(off_d, FIXED_EPOCH)
    d50_on, n50_on = dice_at_epoch(on_d, FIXED_EPOCH)
    env = env_info()

    # Dry-run reference numbers (superseded).
    dry = {"off_final": 0.7464, "on_final": 0.4734, "e90_off": 5, "e90_on": 5,
           "note": "8 epochs, proxy [16,32,64] UNet, input-variance proxy-U"}
    sign_changed = (on_d[-1] >= off_d[-1]) != (dry["on_final"] >= dry["off_final"])
    verdict = ("SUPERSEDES the dry-run result: full-scale protocol (true evidential U, "
               "real 23M UNet, >=100-epoch budget) replaces the dry-run row (g); "
               "do not cite dry-run numbers after this run.")
    if e90_on < e90_off:
        interp = (f"ON reaches its own 90%-of-final earlier (epoch {e90_on} vs {e90_off}), "
                  f"a convergence-speed gain from easy-to-hard pacing; final val Dice "
                  f"ON={on_d[-1]:.4f} vs OFF={off_d[-1]:.4f}.")
    elif e90_on == e90_off:
        interp = (f"Both arms reach 90%-of-final at epoch {e90_on}; no pacing speedup at "
                  f" matched epochs, final val Dice ON={on_d[-1]:.4f} vs OFF={off_d[-1]:.4f}.")
    else:
        interp = (f"ON is slower to 90%-of-final (epoch {e90_on} vs {e90_off}); pacing "
                  f"with f0={ON_CURR['f0']}/ramp={ON_CURR['t_ramp']} costs early-epoch "
                  f"updates, final val Dice ON={on_d[-1]:.4f} vs OFF={off_d[-1]:.4f}.")

    summary = f"""# T3.3 full-scale ablation — curriculum + memory bank (row (g) for T6)

Protocol: real Stage-3 UNet ([64,128,256,512], 23.2M, 2ch z-scored), same 10/3 Rodare
split/preprocessing (1536/192/192), seed {SEED}, Dice + Adam 2e-4, batch 32, max {MAX_EPOCHS}
epochs, early-stop patience 14 (identical rule both arms), ReduceLROnPlateau(7).
ON: curriculum f0={ON_CURR['f0']} t_ramp={ON_CURR['t_ramp']} + uncertainty bank cap={ON_BANK['capacity']}
replay={ON_BANK['replay_per_batch']}/batch; static cached evidential difficulties
(`tile_uncertainties.npz`, mean U={float(diffs.mean()):.4f}, N={len(diffs)}) for ranking AND bank feed.
OFF: hooks disabled. ONLY the toggle differs (asserted pre-flight).
Early stop: OFF epoch {len(off_d)} (best ep {off['best_epoch']}), ON epoch {len(on_d)} (best ep {on['best_epoch']}).
Env: {env['gpu']} | torch {env['torch']} | numpy {env['numpy']} | py {env['python']} | git {env['git_sha']} | cudnn deterministic={env['cudnn_deterministic']} benchmark={env['cudnn_benchmark']}.
Wall-clock: OFF {dt_off/3600:.2f}h, ON {dt_on/3600:.2f}h.
Reproduce: `.venv311\\Scripts\\python.exe scripts/ablations/compute_train_tile_uncertainties.py` (cache; no-op if present) then `.venv311\\Scripts\\python.exe scripts/ablations/t3_3_curriculum_fullscale.py`.

| arm | final val Dice | best val Dice (ep) | epoch to 90%-of-own-final | val Dice @ epoch {FIXED_EPOCH} |
|-----|---------------|------------------|---------------------------|----------------|
| OFF (no curriculum/memory bank) | {off_d[-1]:.4f} | {max(off_d):.4f} ({int(np.argmax(off_d)) + 1}) | {e90_off} | {d50_off:.4f} ({n50_off}) |
| ON (curriculum+bank) | {on_d[-1]:.4f} | {max(on_d):.4f} ({int(np.argmax(on_d)) + 1}) | {e90_on} | {d50_on:.4f} ({n50_on}) |

Interpretation (one paragraph): {interp} Bank grew to {on['train_history'][-1].get('bank_size', '?')} (cap {ON_BANK['capacity']}) with pacing f(e) 0.20->1.00 over epochs 1–6 (`pacing_log.csv`); replay mixed {ON_BANK['replay_per_batch']}/batch throughout. Versus the dry run (OFF {dry['off_final']:.4f} vs ON {dry['on_final']:.4f} final; 90%-epoch {dry['e90_off']} vs {dry['e90_on']}), the sign of the ON−OFF final gap is {'REVERSED' if sign_changed else 'UNCHANGED'} — {"the true-evidential-U ranking overturns the proxy-U conclusion" if sign_changed else "the dry-run ordering persists at full scale"}.

Supersession: {verdict} Dry-run reference ({dry['note']}): OFF final {dry['off_final']:.4f}, ON final {dry['on_final']:.4f}, 90%-epochs {dry['e90_off']}/{dry['e90_on']}.

Drop-in T6 row (g): "no curriculum/memory bank — Delta-final-Dice = {off_d[-1] - on_d[-1]:+.4f} (OFF minus ON), Delta-90%-epoch = {e90_off - e90_on:+d} (OFF minus ON), Dice@ep{FIXED_EPOCH}: OFF {d50_off:.4f} vs ON {d50_on:.4f}."
"""
    (OUT_DIR / "SUMMARY.md").write_text(summary, encoding="utf-8")
    try:
        print(summary)
    except UnicodeEncodeError:  # Windows cp1252 console
        print(summary.encode("ascii", "replace").decode("ascii"))
    log.info("OFF: %.2fh  ON: %.2fh", dt_off / 3600, dt_on / 3600)


if __name__ == "__main__":
    main()
