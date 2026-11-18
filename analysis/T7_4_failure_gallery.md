# T7.4 Failure Gallery — draft captions (from measured per-tile worst lists)

Source: `experiments/baselines/results/*_per_tile.csv` bottom-5 via `analysis/pick_failures.py`
(19 non-empty + empty tiles; GT fracs verified with test loader seed 42:
104=67px edge fragments, 168=0px EMPTY, 50=98px tiny, 155=621px normal, 77=0px EMPTY).
Gallery PNGs: `experiments/baselines/qualitative/tile_<id>_<baseline>.png`
(RERUN required after mislabel fix — see command below).

## The 5 gallery tiles (one per mode)

1. **Tile 104 — edge-truncated micro-carbide miss (all dense models + YOLO worst).**
   GT 67px (0.4%) as edge-touching fragments at top border (tiling artifact).
   UNet verified all-background (prob_mean 0.0, recomputed Dice 0.0000 = CSV 1.5e-08).
   Caption: "Sub-threshold edge fragments lost to tiling; all models predict background.
   Argues for overlap-tiling or edge-instance filtering at deployment."
2. **Tile 168 — empty-matrix false-positive test (shared worst).**
   GT 0px. Any predicted pixel → Dice 0.0, HD inf. Caption: "Pure-matrix tile;
   precision probe — surviving FP speckles show background-texture sensitivity."
3. **Tile 50 — faint/small miss by conservative SAM2-ft (its #1 worst, Dice 0.0 HD 57.5)
   while UNet scores 0.89 here.** GT 98px. Caption: "SAM2 fine-tuned operating point
   (P 0.94 / R 0.57) drops faint carbides the dense baselines catch."
4. **Tile 155 — SAM2 zero-shot coverage failure on a NORMAL tile (GT 621px, Dice 0.0 HD 37.7).**
   Caption: "Grid prompts miss entirely; GT-box multibox recovers — prompt coverage, not encoder."
5. **Tile 77 — second empty tile (GT 0px, shared dense+YOLO worst).**
   Caption: "Companion background-precision probe (pair with 168)."

## Status

- `analysis/pick_failures.py` lists are CORRECT (CSV verified against loader).
- Old 40 PNGs (tiles 104,168,50,155,77) are MISLABELLED (content in loader
  order, filenames in listed order — off-by-permutation; e.g. file tile_104 held row 50).
  Fixed in `scripts/baselines/dump_qualitative.py` (`--tile-ids` now tracks true row j;
  22 baseline tests green; spot-check tile_104 now correctly Dice=0.000).
- REQUIRED: re-run the 5-tile heavy dump to overwrite with correctly labelled overlays.
