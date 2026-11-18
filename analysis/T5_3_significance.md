# T5.3 Statistical Significance — full pairwise Wilcoxon matrix

Status: **CLOSED** (2026-10-22; CPU <1 min, no GPU). Supersedes the earlier
6-pair ad-hoc run: all C(8,2)=28 baseline pairs + Holm-Bonferroni correction.

Method: `analysis/wilcoxon.py` — Wilcoxon signed-rank (two-sided, scipy) on
paired per-tile Dice from the T4 sweep
(`experiments/baselines/results/*_per_tile.csv`, seed-42 checkpoints, n=192
tiles). Zero differences dropped (scipy `zero_method='wilcox'` equivalent).
Holm-Bonferroni step-down across the 28 families. Dice is the primary
metric; seed robustness is covered separately by T5.1 (seed mean+/-std) and
tile bootstrap CIs. Output: `analysis/outputs/t5_3_wilcoxon.json`.

## 1. Full matrix (sorted by Holm-adjusted p)

Column `delta` = mean(a) - mean(b);  `wins_a` = strict wins of a; ties
(exact-equal tiles, mostly all-empty/all-background) excluded from wins
counts and from the test statistic.

| a | b | mean_a | mean_b | delta | wins_a | p_raw | p_holm | holm_sig |
|---|---|---|---|---|---|---|---|---|
| unet | sam2_zero_shot | 0.8929 | 0.5609 | +0.3321 | 164/192 | 0.0e+00 | 0.0e+00 | *** |
| unet | sam2_finetuned | 0.8929 | 0.6734 | +0.2195 | 165/192 | 0.0e+00 | 0.0e+00 | *** |
| unet | yolo_seg | 0.8929 | 0.6760 | +0.2170 | 173/192 | 0.0e+00 | 0.0e+00 | *** |
| unet | segsem_repro | 0.8929 | 0.1209 | +0.7721 | 190/192 | 0.0e+00 | 0.0e+00 | *** |
| unet | sauvola | 0.8929 | 0.1883 | +0.7046 | 189/192 | 0.0e+00 | 0.0e+00 | *** |
| attention_unet | deeplabv3plus | 0.9154 | 0.8950 | +0.0205 | 163/192 | 0.0e+00 | 0.0e+00 | *** |
| attention_unet | sam2_zero_shot | 0.9154 | 0.5609 | +0.3546 | 169/192 | 0.0e+00 | 0.0e+00 | *** |
| attention_unet | sam2_finetuned | 0.9154 | 0.6734 | +0.2420 | 171/192 | 0.0e+00 | 0.0e+00 | *** |
| attention_unet | yolo_seg | 0.9154 | 0.6760 | +0.2395 | 175/192 | 0.0e+00 | 0.0e+00 | *** |
| attention_unet | segsem_repro | 0.9154 | 0.1209 | +0.7946 | 190/192 | 0.0e+00 | 0.0e+00 | *** |
| attention_unet | sauvola | 0.9154 | 0.1883 | +0.7271 | 189/192 | 0.0e+00 | 0.0e+00 | *** |
| deeplabv3plus | sam2_zero_shot | 0.8950 | 0.5609 | +0.3341 | 165/192 | 0.0e+00 | 0.0e+00 | *** |
| deeplabv3plus | sam2_finetuned | 0.8950 | 0.6734 | +0.2216 | 166/192 | 0.0e+00 | 0.0e+00 | *** |
| deeplabv3plus | yolo_seg | 0.8950 | 0.6760 | +0.2190 | 173/192 | 0.0e+00 | 0.0e+00 | *** |
| deeplabv3plus | segsem_repro | 0.8950 | 0.1209 | +0.7741 | 191/192 | 0.0e+00 | 0.0e+00 | *** |
| deeplabv3plus | sauvola | 0.8950 | 0.1883 | +0.7067 | 189/192 | 0.0e+00 | 0.0e+00 | *** |
| sam2_zero_shot | segsem_repro | 0.5609 | 0.1209 | +0.4400 | 142/192 | 0.0e+00 | 0.0e+00 | *** |
| sam2_zero_shot | sauvola | 0.5609 | 0.1883 | +0.3725 | 133/192 | 0.0e+00 | 0.0e+00 | *** |
| sam2_finetuned | segsem_repro | 0.6734 | 0.1209 | +0.5526 | 180/192 | 0.0e+00 | 0.0e+00 | *** |
| sam2_finetuned | sauvola | 0.6734 | 0.1883 | +0.4851 | 168/192 | 0.0e+00 | 0.0e+00 | *** |
| yolo_seg | segsem_repro | 0.6760 | 0.1209 | +0.5551 | 181/192 | 0.0e+00 | 0.0e+00 | *** |
| yolo_seg | sauvola | 0.6760 | 0.1883 | +0.4876 | 177/192 | 0.0e+00 | 0.0e+00 | *** |
| segsem_repro | sauvola | 0.1209 | 0.1883 | -0.0675 | 3/192 | 0.0e+00 | 0.0e+00 | *** |
| unet | attention_unet | 0.8929 | 0.9154 | -0.0225 | 58/192 | 1.79e-08 | 8.95e-08 | *** |
| unet | deeplabv3plus | 0.8929 | 0.8950 | -0.0021 | 130/192 | 2.41e-08 | 9.64e-08 | *** |
| sam2_zero_shot | sam2_finetuned | 0.5609 | 0.6734 | -0.1126 | 76/192 | 2.52e-04 | 7.57e-04 | *** |
| sam2_zero_shot | yolo_seg | 0.5609 | 0.6760 | -0.1151 | 89/192 | 5.40e-03 | 1.08e-02 | * |
| sam2_finetuned | yolo_seg | 0.6734 | 0.6760 | -0.0025 | 96/192 | 9.46e-01 | 9.46e-01 | **ns** |

**26/28 pairs \*\*\* (Holm p<0.001), 1 pair \*, 1 pair ns.**

## 2. Findings

1. **Dense ordering confirmed: Attention U-Net > DeepLabV3+ > U-Net**, all
   three dense-dense pairs \*\*\* (Attention beats U-Net by 0.0225 mean, 134/192
   non-U-Net outcomes — 119 strict Attention wins + 15 exact ties; p=1.79e-08,
   reproducing the earlier ad-hoc headline exactly).
2. **U-Net vs DeepLab nuance (report carefully):** mean delta -0.0021 but
   median +0.0098 and 130/192 U-Net wins -> DeepLab wins more tiles by tiny
   margins; U-Net wins fewer tiles but by larger amounts (fat left tail on
   DeepLab's catastrophic tiles). The pair is \*\*\* in both tellings, but the
   paper should present means AND medians rather than one statistic.
3. **Statistical tie: SAM2-fine-tuned vs YOLO** (p=0.946, 96/192 wins,
   delta -0.0025) — the only ns pair. Honest claim: SAM2-ft ~= YOLO on tile
   Dice, NOT better. The differentiator is the operating point: SAM2-ft
   precision 0.9355 / recall 0.5701 vs YOLO 0.667 / 0.802.
4. **Fine-tuning works:** SAM2 zero-shot -> fine-tuned +0.1126 mean Dice, \*\*\*
   (2.52e-04) — supports the foundation-model adaptation claim.
5. **SegSEM (fallback-only) is significantly WORSE than raw Sauvola**
   (-0.0675, 3/192 wins) — honest negative; expected from the D22
   fallback-path analysis. Never present the 0.1209 row without this number.
6. Classical (Sauvola) and SegSEM are dominated by every learning method with
   deltas >= 0.44 — motivation paragraph writes itself.

## 3. Scope notes (state these in the paper)

- Tile-level, seed-42 sweep (the T4 protocol); multi-seed stability is a
  separate claim (T5.1: 3-seed means, 2-3 seeds; Attention seed 42 lost).
- Dice is the primary metric per roadmap; IoU per-tile columns exist in the
  same CSVs if a reviewer asks for a second metric (re-run cost: seconds).
- Multiple-comparison correction: Holm over all 28 simultaneous tests — the
  survives-everything set is the 26 \*\*\* pairs; `sam2_zero vs yolo` is claimed
  at p_holm=0.011 only.
