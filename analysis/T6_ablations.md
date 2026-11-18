# T6 — Ablation study (complete table, rows (a)-(h))

Status: **CLOSED** (2026-10-28). Rows (b) and (e) measured this session with
`analysis/ablation_t6_be.py` + `analysis/outputs/t6_be_ablation.json`; rows
(a), (c), (d), (f), (g), (h) consolidate previously recorded sources (cited
per row). Cascade-level rows use the 3 holdout images (WD6mm_31/32/33).

## 0. Harness protocol (rows (b)/(e), this session)

Mirrors `scripts/trace_stage_metrics.py` exactly: YOLO-v2 (`conf 0.25`,
`detect_auto`, best box as prompt), SAM2 large + `evidential_stage2_v2` head
(u_temperature 1.0, `top_k=0` = all YOLO boxes), fixed-path U-Net
`experiments/checkpoints/unet/best_model.pt` (seed 1),
SoftRouter beta_init=16, level-set from `config/level_set_params.yaml` with
T_max=10 and lambda=(0.01, 0.001, 0.1).

Anchors and reproduction:
- U-Net fingerprint `7df20fd0` = seed-1 as recorded. No drift.
- **SAM2 branch reproduces the recorded trace bit-exact**: per-image
  0.7407 / 0.6384 / 0.7518, mean 0.7103 (recorded: identical).
- U-Net branch differs from the recorded trace (0.8946/0.9061/0.9296,
  mean 0.9101 vs recorded 0.9178): the recorded T3.2 run predates the P5-era
  canonical 2-channel z-score preprocessing. The trace JSON on disk is kept as
  the historical anchor; all (b)/(e) comparisons below are internally paired
  within one run, so the conclusions are unaffected.
- Prompt gate: all three holdout images have YOLO boxes (`has_yolo_box=true`),
  so the no-box fallback path is inactive in this run.
- SoftRouter `beta_max=10` clamps the passed beta=16; the recorded runs had the
  same behavior (recorded JSON reports routing_beta 16.0 with this module).

Trace-vs-run means for orientation (P5 canonical pipeline vs recorded T3.2):

| stage | recorded trace | this run |
|---|---|---|
| sam2 | 0.7103 | **0.7103 (exact)** |
| unet | 0.9178 | 0.9101 |
| blended | 0.7898 | 0.8182 |
| level-set | 0.7926 | 0.8169 (l3=0.1) |

## 1. T6(b) — hard-threshold routing vs soft sigmoid

Deployment question: does the *differentiable* soft routing matter, or is a
SegSEM-style hard fallback equally good? Variants: soft blend
`w = sig(beta.z(U))` (beta=16, deployed) vs hard `w = 1[z(U) > tau]` with the
identical per-image z-normalization (tau=0 is the beta->inf limit and gives
exactly the same `w>0.5` pixel set as the soft run).

Blend-stage Dice (no level-set), per image:

| image | soft b16 | hard t=0 (d) | hard t=0.1 (d) | hard t=0.3 (d) | hard t=0.5 (d) |
|---|---|---|---|---|---|
| WD6mm_31 | 0.8187 | 0.8106 (-0.0081) | 0.8069 (-0.0118) | 0.8005 (-0.0183) | 0.7943 (-0.0244) |
| WD6mm_32 | 0.7886 | 0.7813 (-0.0073) | 0.7733 (-0.0153) | 0.7609 (-0.0278) | 0.7503 (-0.0384) |
| WD6mm_33 | 0.8474 | 0.8381 (-0.0092) | 0.8324 (-0.0149) | 0.8233 (-0.0241) | 0.8156 (-0.0317) |
| **mean** | **0.8182** | **0.8100 (-0.0082)** | **0.8042 (-0.0140)** | **0.7949 (-0.0234)** | **0.7867 (-0.0315)** |

Deltas are hard minus soft on the same image (paired; same SAM2/U-Net branches).

Diagnostics (soft run): fallback rate (w>0.5) 0.3073/0.2830/0.2886; the graded
transition band (0.05 < w < 0.95) covers 11.4-11.9% of pixels. The
tau=0 hardening preserves the fallback rate exactly (as it must) yet still
loses -0.0082 mean Dice -- i.e. the *graded* blending itself carries value,
beyond binary assignment.

Findings:
1. **Soft routing beats every hard threshold, on every image**; the loss grows
   monotonically with tau (-0.008 -> -0.0315 mean). Higher tau routes fewer
   pixels to the U-Net (0.31 -> 0.21 fallback), shifting the blend toward the
   weaker branch (full-image SAM2 0.7103).
2. Paper claim: the differentiable blend is not decoration -- at its best
   operating point (tau=0) hard routing still costs ~0.8 Dice points, and
   SegSEM-style fallbacks additionally lose the graded band. This directly
   supports the "soft vs SegSEM hard fallback" differentiator in the intro.
3. Variant note for the record: hard tau=0 and the soft run agree on binary
   pixel assignment (identical fallback rate); the 0.008 gap is purely the
   contribution of intermediate weights inside the ~12%-pixel transition band.

## 2. T6(e) — no-prior level-set (lambda3 = 0) + dose-response

Level-set on the deployed soft blend (to match the recorded cascade), fresh
evolver per run, T_max=10, lambda1/lambda2 fixed (0.01/0.001):

| image | LS l3=0.1 (deployed) | LS l3=0 (no-prior) | delta | iters/deploy | iters/no-prior |
|---|---|---|---|---|---|
| WD6mm_31 | 0.8173 | 0.8173 | -0.0000030 | 1 (converged) | 1 (converged) |
| WD6mm_32 | 0.7876 | 0.7876 | -0.0000029 | 1 (converged) | 1 (converged) |
| WD6mm_33 | 0.8459 | 0.8459 | +0.0 | 1 (converged) | 1 (converged) |
| **mean** | **0.8169** | **0.8169** | **~0 (-3e-6)** | 1 | 1 |

HD95 identical in both arms (13.42 / 13.04 / 3.61 px). Compactness
(P^2/(4*pi*A), whole-image estimator): pred 520.9/536.8/511.9 vs same-image GT
496.1/496.1/560.9; pred-err 24.8/40.7/49.0 -> 24.8/40.7/49.0 (no change).

Dose-response (sensitivity, out-of-deployment weights):

| lambda3 | mean Dice | per-image comp-err (pred vs GT) | converged |
|---|---|---|---|
| 0.1 (deployed) | 0.8169 | 24.8 / 40.7 / 49.0 | 1 iter, yes (all) |
| 0 | 0.8169 | 24.8 / 40.7 / 49.0 | 1 iter, yes (all) |
| 1.0 | 0.8172 (+0.0003) | 24.5 / 39.2 / 49.7 | 10 iters, no |
| 10.0 | 0.8198 (+0.0029) | 14.5 / 29.2 / 54.3 | 10 iters, no |

Findings:
1. **At the deployed lambda3=0.1 the compactness prior is empirically inert**
   on the holdout cascade (delta ~ 3e-6; masks numerically identical; the
   level-set converges after 1 iteration with RMS(phi) delta < 1e-4). T6(e)
   verdict: removing the prior does not degrade the cascade -- an honest
   negative that pairs with T6(d) (stage neutrality) and T3.4 (lambda_PDE = 0
   effect, identical masks).
2. The prior CAN act only at ~100x the deployed weight (lambda3=10): masks
   move toward more compact shapes (pred compactness 520.9->510.6 etc.) and
   Dice rises +0.0029 -- but GT-facing compactness error improves on 2/3
   images and worsens on WD6mm_33 (49.0 -> 54.3), i.e. this is a small,
   not-prior-quality-aware regularization effect at an out-of-deployment
   hyperparameter, not evidence that the deployed prior does useful work.
3. **Implementation caveat (say it in the paper): the prior is scale-mismatched
   at full-image operation.** E_prior = (C - C0)^2 with C0 = 1.5454 fitted as a
   per-particle constant on training tiles, while the whole-image C is ~500
   (hundreds of truncated particles at image borders). A meaningful prior
   would need a per-connected-component reformulation. Recorded here as a
   limitation, not fixed silently.

## 3. T6(d) — level-set stage neutrality (updated consolidation)

| pipeline | blend | LS | delta |
|---|---|---|---|
| recorded T3.2 trace | 0.7898 | 0.7926 | +0.0028 |
| this session | 0.8182 | 0.8169 | -0.0013 |

Both deltas are within a +-0.003 noise band over 3 images: the level-set stage
is Dice-neutral at the cascade level under the deployed T_max=10. (Do not cite
"+LS improves"; the tile-scale T3.4 finding that LS *degrades* strong Stage-3
outputs at 30 iterations remains the sharper result.)

## 4. Consolidated T6 table

| row | what is ablated | numbers (source) |
|---|---|---|
| (a) | bypass / component-drop: U-Net-bypass deployment vs YOLO->SAM2 cascade (research vehicle) | bypass unet 0.9178 (recorded) / 0.9101 (this run) vs blend 0.7898 / 0.8182. Accounting: full-image stage stds: unet 0.0096 vs sam2 0.0515; routing probe (T3.2) = oracle ceiling only +0.04 over U-Net; P7 fork (drop YOLO tiling / sliding-window dense SAM2) NOT triggered: YOLO tiled worse than bypass (overlap 0-0.045), adopt-if->0.02-at-<3x rule failed (see PROGRESS T3.2, `analysis/SAM_CONTEXT.md`, `analysis/FIXES_APPLIED.md`) |
| (b) | soft routing vs hard-threshold fallback (NEW) | soft 0.8182 mean; hard tau=0 -0.0082, tau=0.1 -0.0140, tau=0.3 -0.0234, tau=0.5 -0.0315 (`analysis/outputs/t6_be_ablation.json`) |
| (c) | SAM2-only (no routing / no U-Net branch) | sam2 0.7103 (mean 3 images; reproduced exactly this session). Routing to U-Net adds +0.0795 (recorded pairing) / +0.1079 (this-run pairing) |
| (d) | level-set stage | neutral: +0.0028 recorded, -0.0013 this run (section 3) |
| (e) | compactness prior lambda3 (NEW) | deployed lambda3=0.1 vs 0: delta ~ -3e-6 (inert); dose-response lambda3=1 +0.0003 / 10 +0.0029; scale-mismatch caveat (section 2) |
| (f) | no physics augmentation (KO synthesis) | OFF - aug best-val Dice at budget 3/5/10: +0.0103 / +0.0134 / +0.0100 -- augmentation HURTS under the protocol (`experiments/ablations/t3_4_physics_aug/SUMMARY.md`) |
| (g) | curriculum + memory bank | full-scale rerun (supersedes dry-run): OFF final 0.9433 vs ON final 0.9567 (+0.0134 given 55 vs 36 ep), but ON costs early epochs (best 0.9602@41 vs 0.9597@22; test medians 0.9660 vs 0.9710; Dice@50 0.9595 vs 0.9433). Marginal/mixed -- report both directions (`experiments/ablations/t3_3_curriculum_fullscale/SUMMARY.md`, PROGRESS T3.3) |
| (h) | PDE-residual term (new letter, T3.4) | lambda_PDE paired test: +0.0000 (masks identical up to lambda=1e-2) (`experiments/ablations/t3_4_physics_aug/SUMMARY.md` section (h)) |

## 5. Paper-facing claims (T7.1 can cite these directly)

1. **The soft uncertainty-guided router outperforms hard-threshold fallback at
   every tested operating point** (0.8-3.2 Dice points over tau in {0, 0.1,
   0.3, 0.5}, paired per image, 3/3 holdout images) -- the differentiable
   blend, including its graded transition band (~12% of pixels), is load-bearing.
2. **The level-set stage contributes a Dice-neutral refinement** (+-0.003) and
   its compactness prior is inert at the deployed weight (lambda3 0.1 vs 0:
   ~1e-6); it acts only at 100x weight (+0.003, mixed GT-facing error) --
   claimed as a limitation with the scale-mismatch explanation, not hidden.
3. **Ablations of the remaining components are each honest**: SAM2-only
   0.7103 (cascade needs the U-Net branch), physics aug negative (-0.010 to
   -0.013), PDE term zero, curriculum marginal with direction depending on
   budget -- the "we measured everything and report signs honestly"
   positioning holds.

Do NOT claim: significance tests for rows (b)/(e) (3 images, paired deltas,
no n to test); "prior improves compactness" (2/3 mixed); "curriculum better"
(superseded dry-run said yes, full-scale says marginal with early-epoch cost).

## 6. Reproduce

```
.venv311\Scripts\python.exe analysis\ablation_t6_be.py --device cuda           (rows b/e)
.venv311\Scripts\python.exe analysis\ablation_t6_be.py --device cuda --limit 1 (smoke)
scripts/trace_stage_metrics.py ...   (recorded T3.2 anchors)
scripts/ablations/t3_4_physics_aug.py --assemble   (rows f/h)
compute_train_tile_uncertainties.py + t3_3_curriculum_fullscale.py (row g)
```

Artifacts: `analysis/outputs/t6_be_ablation.json` (raw), this file (record),
`analysis/ablation_t6_be.py` (harness), historical anchors
`experiments/results/T3.2_baseline_diagnostics.json`.
