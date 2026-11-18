"""
analysis/make_weights_manifest.py
=================================
T7.5 — Reproducibility package: machine-verified weights manifest.

Read-only over checkpoints. For every U-Net-family checkpoint used by the
paper it computes the SAME model-level fingerprint as T5.2
(`analysis/eval_calibration_full.py::fingerprint`: sha1 over the first
20,000 flattened parameters, first 8 hex chars), so the manifest fps can be
diffed directly against the recorded T5_2 values
(unet 42=66d8a53d, 0=f9e41e60, 1=7df20fd0; attention 0=98e04e0a, 1=b2ecd59c;
deeplab 42=5fba7a7b, 0=94027c6c, 1=3bd6af55).
For non-torch-module artifacts (YOLO, SAM2 fine-tuned, evidential head) it
records the file SHA-256 + size. It also flags duplicate files between
"plain" deployment paths and seed-versioned paths (e.g.
checkpoints/unet/best_model.pt vs checkpoints/unet_seed1/best_model.pt).

Outputs:
  analysis/outputs/weights_manifest.md
  analysis/outputs/weights_manifest.json

Run:  .venv311\\Scripts\\python.exe analysis/make_weights_manifest.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

OUT_MD = ROOT / "analysis/outputs/weights_manifest.md"
OUT_JSON = ROOT / "analysis/outputs/weights_manifest.json"

# T5.2 recorded fingerprints (analysis/T5_2_calibration.md) for cross-checking
EXPECTED_FP = {
    "experiments/checkpoints/unet_seed42/best_model.pt": ("66d8a53d", "T5_2"),
    "experiments/checkpoints/unet_seed0/best_model.pt": ("f9e41e60", "T5_2"),
    "experiments/checkpoints/unet_seed1/best_model.pt": ("7df20fd0", "T5_2"),
    "experiments/baselines/checkpoints/attention_unet_seed0/best_model.pt": ("98e04e0a", "T5_2"),
    "experiments/baselines/checkpoints/attention_unet_seed1/best_model.pt": ("b2ecd59c", "T5_2"),
    "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt": ("5fba7a7b", "T5_2"),
    "experiments/baselines/checkpoints/deeplabv3plus_seed0/best_model.pt": ("94027c6c", "T5_2"),
    "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt": ("3bd6af55", "T5_2"),
}

# (label, relpath, used_by, note)
UNET_FAMILY = [
    ("U-Net seed 42", "experiments/checkpoints/unet_seed42/best_model.pt",
     "Table 2 tile row; Table 3 seed col.; Fig. 2 gallery; Sec. 5.1 repro", ""),
    ("U-Net seed 0", "experiments/checkpoints/unet_seed0/best_model.pt",
     "Table 3 seed col.; calibration T5.2", ""),
    ("U-Net seed 1", "experiments/checkpoints/unet_seed1/best_model.pt",
     "Table 3 seed col.; calibration T5.2", ""),
    ("U-Net deployment", "experiments/checkpoints/unet/best_model.pt",
     "Cascade tracer (T6 ablations a-e); full-image cascade rows",
     "currently seed-1 weights (verified below); NOT the Table-2 seed-42 row"),
    ("Attention U-Net seed 0", "experiments/baselines/checkpoints/attention_unet_seed0/best_model.pt",
     "Table 3 seed col.; calibration T5.2", "seed-42 weights lost pre-versioning (T5_1/T5_2)"),
    ("Attention U-Net seed 1", "experiments/baselines/checkpoints/attention_unet_seed1/best_model.pt",
     "Table 3 seed col.; calibration T5.2", ""),
    ("Attention U-Net plain", "experiments/baselines/checkpoints/attention_unet/best_model.pt",
     "legacy path", "dedupe check below"),
    ("DeepLabV3+ seed 42", "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt",
     "Table 2 tile row; Table 3 seed col.; Fig. 2 gallery", ""),
    ("DeepLabV3+ seed 0", "experiments/baselines/checkpoints/deeplabv3plus_seed0/best_model.pt",
     "Table 3 seed col.; calibration T5.2", ""),
    ("DeepLabV3+ seed 1", "experiments/baselines/checkpoints/deeplabv3plus_seed1/best_model.pt",
     "Table 3 seed col.; calibration T5.2", ""),
    ("DeepLabV3+ plain", "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt",
     "legacy path", "dedupe check below"),
    ("DeepLabV3+ seed1 attempt1", "experiments/baselines/checkpoints/deeplabv3plus_seed1_attempt1/best_model.pt",
     "none (superseded)", "kept for provenance"),
]

OTHER = [
    ("YOLO-seg v2", "experiments/checkpoints/yolo_v2/yolov8n_carbide_best.pt",
     "Table 2 YOLO row; cascade tracer (YOLO stage)", "file-sha256 only (Ultralytics ckpt)"),
    ("SAM2 fine-tuned", "experiments/baselines/checkpoints/sam2_finetuned/best_model.pt",
     "Table 2 SAM2-ft row", "file-sha256 only (full SAM2 state); dedupe vs seed-42 below"),
    ("SAM2 fine-tuned seed 42", "experiments/baselines/checkpoints/sam2_finetuned_seed42/best_model.pt",
     "seed-table SAM2-ft col.", "file-sha256 only"),
    ("SAM2 fine-tuned seed 0", "experiments/baselines/checkpoints/sam2_finetuned_seed0/best_model.pt",
     "seed-table SAM2-ft col.", "file-sha256 only"),
    ("SAM2 fine-tuned seed 1", "experiments/baselines/checkpoints/sam2_finetuned_seed1/best_model.pt",
     "seed-table SAM2-ft col.", "file-sha256 only"),
    ("Evidential head v2", "experiments/checkpoints/evidential_stage2_v2/best_head.pt",
     "UQ Table 4; Fig. 2 U maps; cascade tracer", "file-sha256 only (lightweight head)"),
    ("SAM2 ViT-H base (3rd party)", "models/sam2/sam2.1_hiera_large.pt",
     "frozen encoder everywhere", "downloaded, NOT re-released (Meta license)"),
    ("YOLO COCO base (3rd party)", "models/yolo/yolov8n-seg.pt",
     "YOLO training init", "downloaded, NOT re-released (AGPL, Ultralytics)"),
]

DEDUPE_PAIRS = [
    ("U-Net deployment", "experiments/checkpoints/unet/best_model.pt",
     "U-Net seed 1", "experiments/checkpoints/unet_seed1/best_model.pt"),
    ("Attention plain", "experiments/baselines/checkpoints/attention_unet/best_model.pt",
     "Attention seed 0", "experiments/baselines/checkpoints/attention_unet_seed0/best_model.pt"),
    ("Attention plain", "experiments/baselines/checkpoints/attention_unet/best_model.pt",
     "Attention seed 1", "experiments/baselines/checkpoints/attention_unet_seed1/best_model.pt"),
    ("DeepLab plain", "experiments/baselines/checkpoints/deeplabv3plus/best_model.pt",
     "DeepLab seed 42", "experiments/baselines/checkpoints/deeplabv3plus_seed42/best_model.pt"),
    ("SAM2-ft plain", "experiments/baselines/checkpoints/sam2_finetuned/best_model.pt",
     "SAM2-ft seed 42", "experiments/baselines/checkpoints/sam2_finetuned_seed42/best_model.pt"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_fp_and_arch(ckpt_path: str):
    from scripts.baselines.evaluate_all import _detect_unet_arch
    from src.stage3_unet.model import UNet
    from src.baselines.attention_unet import AttentionUNet
    from src.baselines.deeplabv3plus import DeepLabV3Plus

    sd = torch.load(str(ROOT / ckpt_path), map_location="cpu", weights_only=False)
    state = sd.get("model_state_dict", sd)
    arch = _detect_unet_arch(state)
    cls = {"attention_unet": AttentionUNet, "deeplabv3plus": DeepLabV3Plus}.get(arch, UNet)
    m = cls(in_channels=2, out_channels=1, pretrained=False) if arch == "deeplabv3plus" \
        else cls(in_channels=2, out_channels=1)
    m.load_state_dict(state, strict=True)
    fp = fingerprint(m)
    del m
    return fp, arch


def fingerprint(model) -> str:
    """Verbatim T5.2 definition (module instance -> sha1[:8] over first 20k params)."""
    import hashlib as _h
    flat = torch.cat([p.detach().flatten()[:20000].cpu() for p in model.parameters()]).numpy().tobytes()
    return _h.sha1(flat).hexdigest()[:8]


def main():
    rows = []
    print("Building weights manifest (read-only)...")
    for label, rel, used, note in UNET_FAMILY:
        p = ROOT / rel
        if not p.exists():
            rows.append({"label": label, "path": rel, "status": "MISSING"})
            print(f"  MISSING {rel}")
            continue
        fp, arch = model_fp_and_arch(rel)
        exp = EXPECTED_FP.get(rel)
        match = None if exp is None else (exp[0] == fp)
        rows.append({"label": label, "path": rel, "arch": arch, "fingerprint": fp,
                     "expected_fp": exp[0] if exp else None, "fp_match": match,
                     "size_mb": round(p.stat().st_size / 1e6, 1),
                     "sha256": sha256_file(p), "used_by": used, "note": note})
        tag = "" if match is None else (" [MATCHES T5_2]" if match else f" [MISMATCH! expected {exp[0]}]")
        print(f"  {label:28s} fp={fp} arch={arch:14s} {p.stat().st_size/1e6:7.1f} MB{tag}")

    for label, rel, used, note in OTHER:
        p = ROOT / rel
        if not p.exists():
            rows.append({"label": label, "path": rel, "status": "MISSING"})
            print(f"  MISSING {rel}")
            continue
        rows.append({"label": label, "path": rel, "fingerprint": None,
                     "size_mb": round(p.stat().st_size / 1e6, 1),
                     "sha256": sha256_file(p), "used_by": used, "note": note})
        print(f"  {label:28s} sha256-only {p.stat().st_size/1e6:7.1f} MB")

    dedupe = []
    for la, pa, lb, pb in DEDUPE_PAIRS:
        fa, fb = ROOT / pa, ROOT / pb
        if not (fa.exists() and fb.exists()):
            dedupe.append({"a": la, "b": lb, "identical": None})
            continue
        same = sha256_file(fa) == sha256_file(fb)
        dedupe.append({"a": la, "b": lb, "identical": same})
        print(f"  dedupe {la} == {lb}: {same}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"rows": rows, "dedupe": dedupe}, indent=2),
                        encoding="utf-8")

    lines = [
        "# Weights manifest (machine-generated by `analysis/make_weights_manifest.py`)",
        "",
        "Model fingerprints use the T5.2 definition (sha1 over the first 20,000",
        "flattened parameters, 8 hex chars); `fp_match` diffs against the recorded",
        "T5_2_calibration.md values. SHA-256 is the whole checkpoint file.",
        "",
        "| Label | Path | Arch | FP | FP vs T5_2 | Size (MB) | Used by | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("status") == "MISSING":
            lines.append(f"| {r['label']} | `{r['path']}` | - | - | MISSING | - | - | - |")
            continue
        fpm = "-" if r.get("fp_match") is None else ("OK" if r["fp_match"] else f"MISMATCH (exp. {r['expected_fp']})")
        fp = r.get("fingerprint") or "(sha256 only)"
        lines.append(f"| {r['label']} | `{r['path']}` | {r.get('arch','-')} | {fp} | {fpm} | "
                     f"{r['size_mb']} | {r['used_by']} | {r['note']} |")
    lines += ["", "## Plain-vs-seeded duplicate check (whole-file SHA-256)", "",
              "| A | B | Identical |", "|---|---|---|"]
    for d in dedupe:
        v = "?" if d["identical"] is None else ("YES" if d["identical"] else "no")
        lines.append(f"| {d['a']} | {d['b']} | {v} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {OUT_MD}")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
