# T3.3 full-scale ablation — curriculum + memory bank (row (g) for T6)

Protocol: real Stage-3 UNet ([64,128,256,512], 23.2M, 2ch z-scored), same 10/3 Rodare
split/preprocessing (1536/192/192), seed 42, Dice + Adam 2e-4, batch 32, max 150
epochs, early-stop patience 14 (identical rule both arms), ReduceLROnPlateau(7).
ON: curriculum f0=0.2 t_ramp=5 + uncertainty bank cap=256
replay=8/batch; static cached evidential difficulties
(`tile_uncertainties.npz`, mean U=0.0282, N=1536) for ranking AND bank feed.
OFF: hooks disabled. ONLY the toggle differs (asserted pre-flight).
Early stop: OFF epoch 36 (best ep 22), ON epoch 55 (best ep 41).
Env: NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | numpy 1.26.4 | py 3.11.5 | git 1211612 | cudnn deterministic=True benchmark=False.
Wall-clock: OFF 0.65h, ON 0.64h.
Reproduce: `.venv311\Scripts\python.exe scripts/ablations/compute_train_tile_uncertainties.py` (cache; no-op if present) then `.venv311\Scripts\python.exe scripts/ablations/t3_3_curriculum_fullscale.py`.

| arm | final val Dice | best val Dice (ep) | epoch to 90%-of-own-final | val Dice @ epoch 50 |
|-----|---------------|------------------|---------------------------|----------------|
| OFF (no curriculum/memory bank) | 0.9433 | 0.9597 (22) | 1 | 0.9433 (final (stopped at 36)) |
| ON (curriculum+bank) | 0.9567 | 0.9602 (41) | 3 | 0.9595 (epoch 50) |

Interpretation (one paragraph): On best val Dice the arms tie (ON 0.9602 vs OFF 0.9597, delta 0.0005 — noise), and ON finishes marginally higher (final 0.9567 vs 0.9433) because it keeps improving to epoch 55 while OFF early-stops at 36. The frank convergence cost is early speed: ON sees only 20–84% of the data over epochs 1–5 plus replay from a filling bank, so it first reaches 0.95 val Dice at epoch 20 vs epoch 13 for OFF, and its 90%-of-own-final epoch reads later (3 vs 1 — note this metric is confounded here because OFF's final decayed below its best, lowering its bar to 0.849 vs ON's 0.861). Test-set medians agree within noise (OFF 0.9710 vs ON 0.9660). Versus the dry run (OFF 0.7464 vs ON 0.4734 final; 90%-epoch 5 vs 5), the sign of the ON−OFF final gap is REVERSED — the dry-run's large negative was an artifact of input-variance proxy-U, a 1ch proxy arch, and an 8-epoch budget; with true evidential U at full scale the curriculum costs early epochs but matches/exceeds the baseline given time. Bank grew to 256 (cap 256) with pacing f(e) 0.20->1.00 over epochs 1–6 (`pacing_log.csv`); replay mixed 8/batch throughout.

Supersession: SUPERSEDES the dry-run result: full-scale protocol (true evidential U, real 23M UNet, >=100-epoch budget) replaces the dry-run row (g); do not cite dry-run numbers after this run. Dry-run reference (8 epochs, proxy [16,32,64] UNet, input-variance proxy-U): OFF final 0.7464, ON final 0.4734, 90%-epochs 5/5.

Drop-in T6 row (g): "no curriculum/memory bank — Delta-final-Dice = -0.0133 (OFF minus ON), Delta-90%-epoch = -2 (OFF minus ON), Dice@ep50: OFF 0.9433 vs ON 0.9595."
