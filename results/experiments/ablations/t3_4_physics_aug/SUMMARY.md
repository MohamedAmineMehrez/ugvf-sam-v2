# T3.4 low-data ablation — physics augmentation + PDE term (rows (f)/(h) for T6)

Protocol: real Stage-3 UNet (23.2M 2ch, seed 42, Dice + Adam 2e-4, batch 32,
max 150 epochs, patience 14 — identical to the T3.3 full-scale protocol).
Budgets are deterministic prefixes of the seeded train order (D14):
3→460, 5→768, 10→1536 tiles; val/test untouched (192/192). aug ON =
Kanaya-Okayama synthesis prob 0.5, seed 42 (train only). ONLY the
arm toggle differs within a budget (asserted pre-flight). Level-set eval
(D15, this script only): C0=1.5454, dt=0.05, T_max=30,
λ_PDE=0 vs 0.0001 (+0.01 sensitivity probe) on all 192 test tiles.
Env: NVIDIA GeForce RTX 3060 | torch 2.6.0+cu124 | numpy 1.26.4 | py 3.11.5 | git 1211612.
Wall-clock per arm: b3_off 0.20h b3_aug 0.23h b3_augpde 0.13h b5_off 0.32h b5_aug 0.38h b10_off 0.44h b10_aug 0.36h (total 2.07h).
Reproduce: `.venv311\Scripts\python.exe scripts/ablations/t3_4_physics_aug.py --arm <arm>` for each of ['b3_off', 'b3_aug', 'b3_augpde', 'b5_off', 'b5_aug', 'b10_off', 'b10_aug'], then `--assemble`.

| budget | OFF best val Dice | aug ON best val Dice | aug ON + λ_PDE (val / test-LS) |
|---|---|---|---|
| 3 | 0.9590 (ep 70) | 0.9487 (ep 75) | val 0.9455 (ep 38); test: stage3 0.9411 → LS(λ=0) 0.9262 → LS(λ=1e-4) 0.9262 → LS(λ=1e-2) 0.9262 |
| 5 | 0.9638 (ep 67) | 0.9505 (ep 78) | — |
| 10 | 0.9632 (ep 44) | 0.9532 (ep 32) | — |

Dose-response claim (one sentence): augmentation costs 0.0103 val Dice at 3 images, persisting at 0.0100 at 10 images — no low-data benefit under this protocol.
λ_PDE term at 3 images: isolated λ_PDE effect at 3 images (same UNet, level-set λ=1e-4 / 1e-2 vs 0): b3_off +0.0000/+0.0000, b3_aug +0.0000/+0.0000, b3_augpde +0.0000/+0.0000 — the term did not help (masks identical; λ·E_PDE ≈ 2e-4 of total energy, trajectories coincide after thresholding). Note: the fixed 30-iteration level-set protocol degrades strong Stage-3 outputs (e.g. b3_augpde test 0.9411 → 0.9262 at λ=0) — level-set tuning is outside T3.4 scope; the paired λ comparison remains valid. Headline: the term helped = False (paired level-set comparison; identical masks up to λ=1e-2).

Drop-in T6 rows (roadmap T6 letters: (f) is the existing "no physics
augmentation" slot; (g) is taken by curriculum/memory bank; the PDE row is
new → (h)):
(f) "no physics augmentation — Delta-best-val-Dice (OFF minus aug ON) at
budget 3/5/10: +0.0103 / +0.0134 / +0.0100."
(h-new) "no PDE-residual term — Delta-test-Dice after level-set (λ=0 minus
λ=1e-4) on 3-image aug arm: +0.0000 (paired, same UNet)."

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
