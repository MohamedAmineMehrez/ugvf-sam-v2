"""
scripts/compute_c0.py
======================
Compute the compactness prior C0 from training carbide masks.

C0 is the mean compactness P²/(4πA) of carbides in the training set.
It must be computed ONCE before training and saved to
config/level_set_params.yaml.

Usage
-----
    python scripts/compute_c0.py --data-root data
    python scripts/compute_c0.py --data-root data --update-yaml
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tqdm import tqdm

def compute_c0(data_root: str, update_yaml: bool = False) -> float:
    from src.utils.data_loader import CarbideTileDataset
    from src.utils.metrics     import compute_dataset_compactness

    print("Loading training masks …")
    ds    = CarbideTileDataset(data_root, split="train", augment=False)
    masks = []
    for i in tqdm(range(len(ds)), desc="Reading masks"):
        _, mask, _ = ds[i]
        masks.append(mask.numpy())

    C0 = compute_dataset_compactness(masks)
    print(f"\n  C0 = {C0:.4f}  (mean carbide compactness over {len(masks)} tiles)")

    if update_yaml:
        import yaml
        yaml_path = Path("config/level_set_params.yaml")
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        cfg["level_set"]["C0"] = round(C0, 4)
        with open(yaml_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"  Updated config/level_set_params.yaml with C0={C0:.4f} ✓")

    return C0

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compute C0 compactness prior.")
    p.add_argument("--data-root",    default="data")
    p.add_argument("--update-yaml",  action="store_true",
                   help="Write C0 into config/level_set_params.yaml")
    args = p.parse_args()
    compute_c0(args.data_root, update_yaml=args.update_yaml)
