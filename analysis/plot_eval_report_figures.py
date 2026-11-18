"""
analysis/plot_eval_report_figures.py
====================================
CPU-only figure generation for the "fuller evaluation" section of
reports/UGVF_SEM_task_report.md (Part B). Uses ONLY existing per-epoch
logs; no training, no simulation, no invented data.

Inputs (existing artifacts):
  experiments/ablations/t3_4_physics_aug/val_<arm>.csv      (7 arms)
  experiments/ablations/t3_3_curriculum_fullscale/val_dice_{off,on}.csv
  analysis/outputs/t6_be_ablation.json                      (lambda3 sweep)

Outputs:
  analysis/outputs/figures_eval_report/fig_b1_t34_loss_curves.png
  analysis/outputs/figures_eval_report/fig_b2_curriculum_curves.png
  analysis/outputs/figures_eval_report/fig_b3_val_dice_vs_epoch.png
  analysis/outputs/eval_report_tables.json   (Table B1 / B3 numbers)

Run:
    .venv311\\Scripts\\python.exe analysis/plot_eval_report_figures.py
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
T34 = ROOT / "experiments" / "ablations" / "t3_4_physics_aug"
CURR = ROOT / "experiments" / "ablations" / "t3_3_curriculum_fullscale"
FIG_DIR = ROOT / "analysis" / "outputs" / "figures_eval_report"
OUT_JSON = ROOT / "analysis" / "outputs" / "eval_report_tables.json"

ARMS = ["b3_off", "b3_aug", "b3_augpde", "b5_off", "b5_aug", "b10_off", "b10_aug"]
ARM_BUDGET = {"b3": 3, "b5": 5, "b10": 10}
ARM_TILES = {"b3": 460, "b5": 768, "b10": 1536}
OL = {"off": "-", "aug": "--", "augpde": "-."}
ARM_COLORS = {"b3_off": ("#1f77b4", "-"), "b3_aug": ("#2ca02c", "--"),
              "b3_augpde": ("#9467bd", "-."), "b5_off": ("#17becf", "-"),
              "b5_aug": ("#ff7f0e", "--"), "b10_off": ("#8c564b", "-"),
              "b10_aug": ("#d62728", "--")}


def arm_style(arm):
    return ARM_COLORS[arm]

plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white",
                     "axes.grid": True, "grid.alpha": 0.3})


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def arm_series(arm):
    rows = read_csv(T34 / f"val_{arm}.csv")
    conv = lambda k: [float(r[k]) for r in rows]
    return {"epoch": [int(r["epoch"]) for r in rows], "train_loss": conv("train_loss"),
            "train_dice": conv("train_dice"), "val_loss": conv("val_loss"),
            "val_dice": conv("val_dice")}


def arm_stats(s):
    ep, vd, vl, td = s["epoch"], s["val_dice"], s["val_loss"], s["train_dice"]
    b = max(range(len(vd)), key=lambda i: vd[i])
    sat = next((i for i, v in enumerate(vd) if v >= vd[b] - 0.005), None)
    return {"epochs": len(ep), "best_epoch": ep[b], "best_val_dice": round(vd[b], 4),
            "final_val_dice": round(vd[-1], 4), "val_loss_at_best": round(vl[b], 4),
            "gap_at_best": round(td[b] - vd[b], 4),   # train - val Dice (negative => val higher)
            "first_epoch_within_0.005": (ep[sat] if sat is not None else None)}


# ---------------------------------------------------------------- Fig B1 ----
def fig_b1(series):
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 5.4))
    for ax, arm in zip(axes.flat, ARMS):
        s = series[arm]
        color, ls = arm_style(arm)
        ax.plot(s["epoch"], s["train_loss"], color=color, alpha=0.35, ls=ls,
                lw=1.2, label="train loss")
        ax.plot(s["epoch"], s["val_loss"], color=color, ls=ls, lw=1.6,
                label="val loss")
        b = int(arm_stats(s)["best_epoch"])
        ax.axvline(b, color="gray", ls=":", lw=1)
        budget = int(arm[1:arm.index("_")])
        ax.set_title(f"{arm} (ep {b})", fontsize=6.5)
        ax.set_xlabel("epoch", fontsize=7)
        ax.tick_params(labelsize=6)
    last = axes.flat[-1]
    for arm in ARMS:
        s = series[arm]
        color, ls = arm_style(arm)
        last.plot(s["epoch"], s["val_loss"], ls=ls, lw=1.2, color=color,
                  alpha=0.85, label=f"{arm} (ep{arm_stats(s)['best_epoch']})")
    last.set_title("all arms: val loss overlay", fontsize=6.5)
    last.legend(fontsize=4.8, ncol=2, loc="upper right", framealpha=0.9)
    for ax in axes[:, 0]:
        ax.set_ylabel("loss (Dice loss)", fontsize=7)
    fig.suptitle("Fig B1 - T3.4 physics-augmentation ablation: train and "
                 "validation loss per epoch (seed 42, val untouched)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_DIR / "fig_b1_t34_loss_curves.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Fig B2 ----
def fig_b2():
    off = read_csv(CURR / "val_dice_off.csv")
    on = read_csv(CURR / "val_dice_on.csv")
    conv = lambda rows, k: [float(r[k]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.9))
    idx = lambda rows: [int(r["epoch"]) for r in rows]
    axes[0].plot(idx(off), conv(off, "val_dice"), color="tab:blue", lw=1.6, label="OFF")
    axes[0].plot(idx(on), conv(on, "val_dice"), color="tab:orange", lw=1.6, label="ON")
    axes[0].set_title("val Dice")
    axes[0].set_ylabel("val Dice")
    axes[1].plot(idx(off), conv(off, "train_loss"), color="tab:blue", lw=1.4, label="OFF")
    axes[1].plot(idx(on), conv(on, "train_loss"), color="tab:orange", lw=1.4, label="ON")
    axes[1].set_title("train loss")
    axes[2].plot(idx(off), conv(off, "val_loss"), color="tab:blue", lw=1.4, label="OFF")
    axes[2].plot(idx(on), conv(on, "val_loss"), color="tab:orange", lw=1.4, label="ON")
    axes[2].set_title("val loss")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend()
    # annotate best epochs on val-Dice panel
    for rows, color in ((off, "tab:blue"), (on, "tab:orange")):
        vd = conv(rows, "val_dice")
        b = max(range(len(vd)), key=lambda i: vd[i])
        axes[0].plot(int(rows[b]["epoch"]), vd[b], "*", ms=10, color=color)
    fig.suptitle("Fig B2 - T3.3 curriculum + memory bank (full-scale): training "
                 "curves OFF vs ON (seed 42)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "fig_b2_curriculum_curves.png", dpi=150)
    plt.close(fig)
    stats = {}
    for name, rows in (("off", off), ("on", on)):
        vd = conv(rows, "val_dice")
        b = max(range(len(vd)), key=lambda i: vd[i])
        stats[name] = {"epochs": len(rows), "best_epoch": int(rows[b]["epoch"]),
                       "best_val_dice": round(vd[b], 4),
                       "final_val_dice": round(vd[-1], 4),
                       "mean_val_dice_ep1_5": round(sum(vd[:5]) / 5, 4),
                       "mean_val_dice_ep1_5_off": None}
    stats["on"]["curr_frac_final"] = float(on[-1]["curr_frac"])
    stats["on"]["bank_size_final"] = int(float(on[-1]["bank_size"]))
    return stats


# ---------------------------------------------------------------- Fig B3 ----
def fig_b3(series):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2))
    for ax, budget in zip(axes, (3, 5, 10)):
        arms = [a for a in ARMS if a.startswith(f"b{budget}_")]
        for arm in arms:
            s = series[arm]
            color, ls = arm_style(arm)
            ax.plot(s["epoch"], s["val_dice"], marker="o", ms=2.5, lw=1.4,
                    color=color, ls=ls, label=f"{arm}")
            st = arm_stats(s)
            ax.plot(st["best_epoch"], st["best_val_dice"], "*", ms=12,
                    color=color)
            ax.annotate(f"best {st['best_val_dice']:.4f}\n@ep {st['best_epoch']}",
                        (st["best_epoch"], st["best_val_dice"]), fontsize=5.5,
                        xytext=(5, -10), textcoords="offset points")
        ax.set_title(f"budget {budget} ({ARM_TILES[f'b{budget}']} tiles)",
                     fontsize=8.5)
        ax.set_xlabel("epoch", fontsize=8)
        ax.set_ylabel("val Dice", fontsize=8)
        ax.legend(fontsize=6)
        ax.margins(y=0.07)
    fig.suptitle("Fig B3 - T3.4 ablation: validation Dice vs epoch per budget "
                 "(stars = best epoch), seed 42", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "fig_b3_val_dice_vs_epoch.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------- Table B3 aggregates ------
def table3_rows():
    d = json.loads((ROOT / "analysis" / "outputs" / "t6_be_ablation.json").read_text())
    tags = [("ls_noprior_l3_0", 0.0), ("ls_deploy_l3_0.1", 0.1),
            ("ls_sens_l3_1", 1.0), ("ls_sens_l3_10", 10.0)]
    rows = []
    base = None
    for tag, lam in tags:
        dice = [p[tag]["dice"] for p in d["per_image"]]
        comp = [p[tag]["compactness_pred"] for p in d["per_image"]]
        err_gt = [p[tag]["compactness_err_vs_gt"] for p in d["per_image"]]
        it = [p[tag]["iterations"] for p in d["per_image"]]
        conv = all(p[tag]["converged"] for p in d["per_image"])
        mean_d = sum(dice) / len(dice)
        if lam == 0.0:
            base = mean_d
        rows.append({"lambda3": lam, "tag": tag, "mean_dice": round(mean_d, 4),
                     "dice_delta_vs_l3_0": round(mean_d - base, 4),
                     "mean_compactness_pred": round(sum(comp) / len(comp), 1),
                     "mean_compactness_err_vs_gt": round(
                         sum(err_gt) / len(err_gt), 1),
                     "iterations": it[0], "converged_all_images": conv,
                     "n_images": len(dice)})
    return rows


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    series = {arm: arm_series(arm) for arm in ARMS}
    table_b1 = {arm: arm_stats(s) for arm, s in series.items()}
    fig_b1(series)
    curr_stats = fig_b2()
    fig_b3(series)
    out = {"protocol": {
               "source_csvs": [f"experiments/ablations/t3_4_physics_aug/val_{a}.csv"
                               for a in ARMS]
               + ["experiments/ablations/t3_3_curriculum_fullscale/val_dice_off.csv",
                  "experiments/ablations/t3_3_curriculum_fullscale/val_dice_on.csv"],
               "budget_tiles": ARM_TILES, "seed": 42,
               "gap_at_best": "train Dice - val Dice at the best-val epoch"},
           "table_b1": table_b1, "table_b1_curr": curr_stats,
           "table_b3_rows": table3_rows()}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print("figures ->", FIG_DIR)
    print("tables  ->", OUT_JSON)
    for arm, st in table_b1.items():
        print(f"{arm}: best ep {st['best_epoch']} val {st['best_val_dice']}"
              f" final {st['final_val_dice']} gap {st['gap_at_best']}")
    print("curriculum:", {k: {kk: vv for kk, vv in v.items() if vv is not None}
                          for k, v in curr_stats.items()})
    print("lambda3 rows:")
    for r in table3_rows():
        print("  ", r)


if __name__ == "__main__":
    main()
