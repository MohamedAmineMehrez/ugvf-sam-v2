# T3.3 convergence ablation — curriculum + memory bank (row (g) for T6)

Protocol: Stage 3 U-Net trained twice, SAME seed (42), SAME 10/3 Rodare
split/preprocessing (1536/192/192 tiles), SAME epoch budget (8), SAME lightweight arch
([16, 32, 64], 365k params, CPU, Dice loss, lr 2e-4). Only difference: (i) curriculum+bank ON
(f0=0.2, t_ramp=5, bank capacity=128, mode=uncertainty, replay=8/batch) vs (ii) OFF baseline.
Difficulties: deterministic input-ambiguity proxy for mean U_total — mean local intensity
variance per tile, min-max normalised (see script PROXY NOTE / D6 in PROGRESS.md).
Reproduce: `.venv311\Scripts\python.exe scripts/ablations/t3_3_curriculum_ablation.py --epochs 8 --seed 42`

Val Dice vs. epoch (from `val_dice_on.csv` / `val_dice_off.csv`, plotted in `convergence_curves.png`):

| epoch | OFF val Dice | ON val Dice |
|-------|-------------|-------------|
| 1 | 0.1485 | 0.0671 |
| 2 | 0.2432 | 0.1202 |
| 3 | 0.3922 | 0.1453 |
| 4 | 0.6021 | 0.2502 |
| 5 | 0.6870 | 0.4426 |
| 6 | 0.6014 | 0.5404 |
| 7 | 0.5974 | 0.2867 |
| 8 | 0.7464 | 0.4734 |

| arm | final val Dice | best val Dice (ep) | epoch at 90%-of-final |
|-----|---------------|------------------|------------------------|
| OFF (no curriculum/memory bank) | 0.7464 | 0.7464 (8) | 5 |
| ON (curriculum+bank) | 0.4734 | 0.5404 (6) | 5 |

Conclusion (one paragraph): No convergence speedup observed at this budget: ON reaches its own
90%-of-final in epoch 5, identical to OFF (epoch 5), while its final val Dice trails
(ON=0.4734 vs OFF=0.7464, best 0.5404 vs 0.7464). The mechanism is visible in the curves —
with f0=0.2/t_ramp=5 the ON arm trains on only ~20–68% of the data during epochs 1–4 plus
replay from a cold bank fed with loss-proxy uncertainties, so per-epoch it performs strictly
fewer informative updates than the full-data baseline; it never recovers within 8 epochs.
This is an honest small-budget negative result, not a method refutation: it bounds the
claim to "curriculum pacing costs early-epoch speed at short budgets" and sets up the T6
follow-up (longer budget ≥30 epochs, gentler pacing f0=0.5/t_ramp=3, and true evidential
U_total difficulties once Stage-2 SAM2 features are cached). Drop-in T6 row (g): "no
curriculum/memory bank — Delta-final-Dice = +0.2730 (OFF minus ON), Delta-90%-epoch = +0
(5 vs 5; lower favours ON)".
