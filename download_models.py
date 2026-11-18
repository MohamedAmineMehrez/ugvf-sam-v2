"""
download_models.py
==================
Downloads pre-trained model weights required by UGVF-SEM:

  Model 1 — YOLOv8n-seg
  ─────────────────────
  Source  : Ultralytics (github.com/ultralytics/ultralytics)
  File    : yolov8n-seg.pt
  Size    : ~6.7 MB
  Used in : Stage 1 — ROI proposal and coarse instance segmentation

  Model 2 — SAM2 ViT-H (sam2.1_hiera_large)
  ──────────────────────────────────────────
  Source  : Meta / Facebook Research (HuggingFace: facebook/sam2.1-hiera-large)
  Files   : sam2.1_hiera_large.pt       (~900 MB)
            sam2.1_hiera_large.yaml     (model config)
  Used in : Stage 2 — Evidential foundation segmentation

  Model 3 — SAM2 config YAML (no weights, just architecture config)
  ──────────────────────────────────────────────────────────────────
  Source  : Official SAM2 GitHub repo configs
  Used by : sam2 Python package to build the model

Usage
------
    python data/download_models.py                    # download everything
    python data/download_models.py --yolo-only        # only YOLOv8
    python data/download_models.py --sam2-only        # only SAM2
    python data/download_models.py --verify-only      # check existing files
    python data/download_models.py --models-dir /my/path  # custom directory

NOTE: SAM2 weights (~900 MB) require a stable connection.
      The script supports resumable downloads.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# Configuration — all URLs and checksums in one place
# ---------------------------------------------------------------------------

# ---- YOLOv8n-seg ----
YOLO_CONFIGS: List[Dict] = [
    {
        "name"         : "yolov8n-seg.pt",
        "description"  : "YOLOv8 nano segmentation — COCO pretrained",
        "size_mb"      : 6.7,
        "urls"         : [
            # Primary: Ultralytics GitHub releases
            "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-seg.pt",
            # Fallback: older release tag
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n-seg.pt",
        ],
        "md5"          : None,  # fill in after first download for reproducibility
        "subdir"       : "yolo",
    },
]

# ---- SAM2 / SAM2.1 ViT-H (Hiera Large) ----
SAM2_CONFIGS: List[Dict] = [
    {
        "name"        : "sam2.1_hiera_large.pt",
        "description" : "SAM2.1 ViT-H (Hiera Large) — main checkpoint",
        "size_mb"     : 898,
        "urls"        : [
            # HuggingFace Hub direct
            "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.pt",
            # Meta CDN (official SAM2 README link)
            "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
        ],
        "md5"         : None,
        "subdir"      : "sam2",
    },
    {
        "name"        : "sam2.1_hiera_large.yaml",
        "description" : "SAM2.1 model architecture config",
        "size_mb"     : 0.004,
        "urls"        : [
            # Official SAM2 GitHub raw config
            "https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/configs/sam2.1/sam2.1_hiera_large.yaml",
            # Alternative: huggingface config
            "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/sam2.1_hiera_large.yaml",
        ],
        "md5"         : None,
        "subdir"      : "sam2",
    },
]

# Fallback YAML content when network is unavailable
# (copied from official SAM2 repo — valid for sam2 package >= 1.0)
SAM2_HIERA_LARGE_YAML_CONTENT = """\
# SAM2.1 Hiera Large model configuration
# Source: https://github.com/facebookresearch/sam2/blob/main/sam2/configs/sam2.1/sam2.1_hiera_large.yaml

model:
  _target_: sam2.modeling.sam2_base.SAM2Base
  image_encoder:
    _target_: sam2.modeling.backbones.image_encoder.ImageEncoder
    scalp: 1
    trunk:
      _target_: sam2.modeling.backbones.hieradet.Hiera
      embed_dim: 144
      num_heads: 2
      stages: [2, 6, 36, 4]
      global_att_blocks: [23, 33, 43]
      window_pos_embed_bkg_spatial_size: [7, 7]
      window_spec: [8, 4, 16, 8]
    neck:
      _target_: sam2.modeling.backbones.image_encoder.FpnNeck
      position_encoding:
        _target_: sam2.modeling.position_encoding.PositionEmbeddingSine
        num_pos_feats: 256
        normalize: true
        scale: null
        temperature: 10000
      d_model: 256
      backbone_channel_list: [1152, 576, 288, 144]
      fpn_top_down_levels: [2, 3]
      fpn_interp_model: nearest
  memory_attention:
    _target_: sam2.modeling.memory_attention.MemoryAttention
    d_model: 256
    pos_enc_at_input: true
    layer:
      _target_: sam2.modeling.memory_attention.MemoryAttentionLayer
      activation: relu
      dim_feedforward: 2048
      dropout: 0.1
      pos_enc_at_attn: false
      self_attention:
        _target_: sam2.modeling.sam.transformer.RoPEAttention
        rope_theta: 10000.0
        feat_sizes: [64, 64]
        embedding_dim: 256
        num_heads: 1
        downsample_rate: 1
        dropout: 0.1
      d_model: 256
      pos_enc_at_cross_attn_keys: true
      pos_enc_at_cross_attn_queries: false
      cross_attention:
        _target_: sam2.modeling.sam.transformer.RoPEAttention
        rope_theta: 10000.0
        feat_sizes: [64, 64]
        rope_k_repeat: true
        embedding_dim: 256
        num_heads: 1
        downsample_rate: 1
        dropout: 0.1
        kv_in_dim: 64
    num_layers: 4
  memory_encoder:
    _target_: sam2.modeling.memory_encoder.MemoryEncoder
    out_dim: 64
    position_encoding:
      _target_: sam2.modeling.position_encoding.PositionEmbeddingSine
      num_pos_feats: 64
      normalize: true
      scale: null
      temperature: 10000
    mask_downsampler:
      _target_: sam2.modeling.memory_encoder.MaskDownSampler
      kernel_size: 3
      stride: 2
      padding: 1
    fuser:
      _target_: sam2.modeling.memory_encoder.Fuser
      layer:
        _target_: sam2.modeling.memory_encoder.CXBlock
        dim: 256
        kernel_size: 7
        padding: 3
        layer_scale_init_value: 1e-6
        use_dwconv: true
      num_layers: 2
  num_maskmem: 7
  image_size: 1024
  backbone_stride: 16
  sigmoid_scale_for_mem_enc: 20.0
  sigmoid_bias_for_mem_enc: -10.0
  use_mask_input_as_output_without_sam_thr: true
  directly_add_no_mem_embed: true
  no_obj_embed_spatial: true
  use_obj_ptrs_in_encoder: true
  add_tpos_enc_to_obj_ptrs: false
  proj_tpos_enc_in_obj_ptrs: false
  use_signed_tpos_enc_to_obj_ptrs: true
  only_obj_ptrs_in_the_past_for_eval: true
  pred_obj_scores: true
  pred_obj_scores_mlp: true
  fixed_no_obj_ptr: true
  soft_no_obj_ptr: true
  use_mlp_for_obj_ptr_proj: true
  sam_mask_decoder_extra_args: null
  compile_image_encoder: false
"""

CHUNK_SIZE = 1024 * 1024  # 1 MB

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("download_models")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def md5_file(path: Path, chunk: int = 8192) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while buf := f.read(chunk):
            h.update(buf)
    return h.hexdigest()


def _progress_bar(downloaded: int, total: int, width: int = 45) -> str:
    if total <= 0:
        return f"  {human_bytes(downloaded)}"
    ratio   = min(downloaded / total, 1.0)
    filled  = int(width * ratio)
    bar     = "█" * filled + "░" * (width - filled)
    return f"  [{bar}] {ratio*100:5.1f}%  {human_bytes(downloaded)}/{human_bytes(total)}"


# ---------------------------------------------------------------------------
# Core download function
# ---------------------------------------------------------------------------

def download_file(
    url: str,
    dest: Path,
    expected_md5: Optional[str] = None,
    resume: bool = True,
    timeout: int = 60,
) -> bool:
    """
    Download *url* → *dest* with:
      - Resumable transfer (HTTP Range header)
      - Real-time progress bar with speed indicator
      - Optional MD5 integrity check

    Returns True on success, False on a network/HTTP error
    (so callers can try a fallback URL).
    Raises ValueError on MD5 mismatch (corrupt file).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Resume offset
    existing = dest.stat().st_size if (dest.exists() and resume) else 0
    if existing:
        log.info("  Resuming from %s", human_bytes(existing))

    headers = {"User-Agent": "UGVF-SEM/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    try:
        req  = Request(url, headers=headers)
        resp = urlopen(req, timeout=timeout)
    except HTTPError as exc:
        if exc.code == 416:
            # 416 Range Not Satisfiable → file already complete
            log.info("  File already fully downloaded.")
            return True
        log.warning("  HTTP %d from %s", exc.code, url)
        return False
    except URLError as exc:
        log.warning("  URL error: %s", exc.reason)
        return False

    total = int(resp.headers.get("Content-Length", 0)) + existing
    log.info("  URL   : %s", url)
    log.info("  Dest  : %s", dest)
    if total:
        log.info("  Size  : %s", human_bytes(total))

    mode       = "ab" if existing else "wb"
    downloaded = existing
    t0         = time.time()

    with open(dest, mode) as fh:
        try:
            while chunk := resp.read(CHUNK_SIZE):
                fh.write(chunk)
                downloaded += len(chunk)
                elapsed = time.time() - t0 or 1e-9
                speed   = (downloaded - existing) / elapsed
                print(
                    f"\r{_progress_bar(downloaded, total)}"
                    f"  {human_bytes(int(speed))}/s   ",
                    end="", flush=True,
                )
        except KeyboardInterrupt:
            print("\n")
            log.warning("Download interrupted by user. Partial file kept for resume.")
            return False
        except Exception as exc:
            print()
            log.error("Download error: %s", exc)
            return False

    print()
    elapsed = max(time.time() - t0, 1e-9)
    log.info(
        "  Done  : %s downloaded in %.1f s  (avg %s/s)",
        human_bytes(downloaded - existing),
        elapsed,
        human_bytes(int((downloaded - existing) / elapsed)),
    )

    # MD5 check
    if expected_md5:
        log.info("  Verifying checksum …")
        actual = md5_file(dest)
        if actual != expected_md5:
            raise ValueError(
                f"MD5 mismatch for {dest.name}!\n"
                f"  expected : {expected_md5}\n"
                f"  actual   : {actual}\n"
                "  Delete the file and retry."
            )
        log.info("  MD5 OK : %s", actual)

    return True


# ---------------------------------------------------------------------------
# Per-model download helpers
# ---------------------------------------------------------------------------

def download_yolo(models_dir: Path) -> Optional[Path]:
    """
    Download YOLOv8n-seg.pt.

    Strategy:
      1. Try each URL in YOLO_CONFIGS[0]["urls"]
      2. If all fail, try the ultralytics Python API (which handles
         its own download internally if the package is installed)

    Returns path to downloaded file, or None on failure.
    """
    cfg      = YOLO_CONFIGS[0]
    dest     = models_dir / cfg["subdir"] / cfg["name"]

    if dest.exists() and dest.stat().st_size > 1_000_000:
        log.info("YOLOv8n-seg.pt already present at %s  ✓", dest)
        return dest

    log.info("=" * 60)
    log.info("Downloading %s  (~%.0f MB)", cfg["name"], cfg["size_mb"])
    log.info("=" * 60)

    # Try direct URLs
    for url in cfg["urls"]:
        log.info("Trying: %s", url)
        ok = download_file(url, dest, expected_md5=cfg["md5"])
        if ok and dest.exists() and dest.stat().st_size > 1_000_000:
            log.info("YOLOv8n-seg.pt downloaded successfully ✓")
            return dest
        log.warning("→ Failed, trying next URL …")

    # Fallback: use ultralytics auto-download
    log.info("Direct URLs failed — trying ultralytics.YOLO auto-download …")
    try:
        from ultralytics import YOLO
        # YOLO('yolov8n-seg.pt') auto-downloads to ~/.cache/ultralytics/
        model = YOLO("yolov8n-seg.pt")
        auto_path = Path(model.ckpt_path)
        if auto_path.exists():
            # Copy to our models directory
            dest.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(auto_path, dest)
            log.info("Copied from ultralytics cache: %s → %s", auto_path, dest)
            return dest
    except ImportError:
        log.warning("ultralytics not installed; cannot use auto-download fallback.")
    except Exception as exc:
        log.warning("ultralytics auto-download failed: %s", exc)

    log.error("Could not download YOLOv8n-seg.pt.")
    _print_manual_yolo()
    return None


def download_sam2(models_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Download SAM2.1 ViT-H weights (.pt) and config (.yaml).

    Strategy for weights:
      1. Try each URL in SAM2_CONFIGS[0]["urls"]
      2. If all fail, try huggingface_hub.hf_hub_download()

    Strategy for config:
      1. Try each URL in SAM2_CONFIGS[1]["urls"]
      2. If all fail, write the bundled YAML content (embedded above)

    Returns (weights_path, config_path), either may be None on failure.
    """
    weights_cfg = SAM2_CONFIGS[0]
    yaml_cfg    = SAM2_CONFIGS[1]

    weights_dest = models_dir / weights_cfg["subdir"] / weights_cfg["name"]
    yaml_dest    = models_dir / yaml_cfg["subdir"]    / yaml_cfg["name"]

    # ── Weights ──────────────────────────────────────────────────────────
    if weights_dest.exists() and weights_dest.stat().st_size > 100_000_000:
        log.info("SAM2.1 weights already present at %s  ✓", weights_dest)
    else:
        log.info("=" * 60)
        log.info("Downloading %s  (~%.0f MB)", weights_cfg["name"], weights_cfg["size_mb"])
        log.info("=" * 60)

        downloaded_weights = False
        for url in weights_cfg["urls"]:
            log.info("Trying: %s", url)
            ok = download_file(
                url,
                weights_dest,
                expected_md5=weights_cfg["md5"],
                timeout=120,
            )
            if ok and weights_dest.exists() and weights_dest.stat().st_size > 100_000_000:
                log.info("SAM2.1 weights downloaded successfully ✓")
                downloaded_weights = True
                break
            log.warning("→ Failed, trying next URL …")

        if not downloaded_weights:
            log.info("Direct URLs failed — trying huggingface_hub …")
            try:
                from huggingface_hub import hf_hub_download
                cache_path = hf_hub_download(
                    repo_id  = "facebook/sam2.1-hiera-large",
                    filename = "sam2.1_hiera_large.pt",
                    local_dir = str(weights_dest.parent),
                )
                if Path(cache_path).exists():
                    log.info("Downloaded via huggingface_hub: %s ✓", cache_path)
                    downloaded_weights = True
            except ImportError:
                log.warning("huggingface_hub not installed.")
            except Exception as exc:
                log.warning("huggingface_hub download failed: %s", exc)

        if not downloaded_weights:
            log.error("Could not download SAM2.1 weights.")
            _print_manual_sam2()
            weights_dest = None

    # ── Config YAML ───────────────────────────────────────────────────────
    if yaml_dest.exists() and yaml_dest.stat().st_size > 100:
        log.info("SAM2.1 config YAML already present at %s  ✓", yaml_dest)
    else:
        log.info("Downloading SAM2.1 config YAML …")
        yaml_dest.parent.mkdir(parents=True, exist_ok=True)

        downloaded_yaml = False
        for url in yaml_cfg["urls"]:
            log.info("Trying: %s", url)
            ok = download_file(url, yaml_dest, timeout=15)
            if ok and yaml_dest.exists() and yaml_dest.stat().st_size > 100:
                log.info("SAM2.1 config YAML downloaded ✓")
                downloaded_yaml = True
                break

        if not downloaded_yaml:
            log.info("Network unavailable — writing bundled fallback YAML …")
            yaml_dest.write_text(SAM2_HIERA_LARGE_YAML_CONTENT)
            log.info("  Fallback YAML written to %s ✓", yaml_dest)

    return (weights_dest if weights_dest and weights_dest.exists() else None,
            yaml_dest    if yaml_dest.exists() else None)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_models(models_dir: Path) -> Dict[str, bool]:
    """
    Check that all expected model files are present and non-empty.

    Returns a dict  {filename: ok_bool}.
    """
    log.info("Verifying model files in %s …", models_dir)

    checks = {
        "yolo/yolov8n-seg.pt"          : 1_000_000,   # min 1 MB
        "sam2/sam2.1_hiera_large.pt"   : 100_000_000, # min 100 MB
        "sam2/sam2.1_hiera_large.yaml" : 100,          # min 100 B
    }

    results = {}
    all_ok  = True

    for rel_path, min_size in checks.items():
        fpath = models_dir / rel_path
        ok    = fpath.exists() and fpath.stat().st_size >= min_size
        size  = fpath.stat().st_size if fpath.exists() else 0
        results[rel_path] = ok
        status = "✓" if ok else "✗"
        log.info(
            "  %s  %s  (%s)",
            status,
            rel_path,
            human_bytes(size) if fpath.exists() else "MISSING",
        )
        if not ok:
            all_ok = False

    if all_ok:
        log.info("All model files verified ✓")
    else:
        log.warning("Some model files are missing or too small — see above.")
        log.warning("Run  python data/download_models.py  to download them.")

    return results   # caller uses all(results.values()) to decide exit code


# ---------------------------------------------------------------------------
# Manual instructions (printed when download fails)
# ---------------------------------------------------------------------------

def _print_manual_yolo() -> None:
    print("""
╔══════════════════════════════════════════════════════════════════╗
║            MANUAL DOWNLOAD — YOLOv8n-seg.pt                     ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Option A — pip (recommended):                                   ║
║    pip install ultralytics                                       ║
║    python -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt')"
║    # auto-downloads to ~/.cache/ultralytics/                     ║
║    # then copy to models/yolo/yolov8n-seg.pt                    ║
║                                                                  ║
║  Option B — direct download:                                     ║
║    wget https://github.com/ultralytics/assets/releases/          ║
║         download/v8.2.0/yolov8n-seg.pt                          ║
║    mv yolov8n-seg.pt models/yolo/                               ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
""")


def _print_manual_sam2() -> None:
    print("""
╔══════════════════════════════════════════════════════════════════╗
║            MANUAL DOWNLOAD — SAM2.1 ViT-H weights               ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Option A — HuggingFace Hub (recommended):                       ║
║    pip install huggingface_hub                                   ║
║    python -c "                                                   ║
║      from huggingface_hub import hf_hub_download                ║
║      hf_hub_download(                                           ║
║        repo_id='facebook/sam2.1-hiera-large',                   ║
║        filename='sam2.1_hiera_large.pt',                        ║
║        local_dir='models/sam2'                                  ║
║      )"                                                          ║
║                                                                  ║
║  Option B — Meta CDN direct:                                     ║
║    wget https://dl.fbaipublicfiles.com/segment_anything_2/       ║
║         092824/sam2.1_hiera_large.pt                            ║
║    mv sam2.1_hiera_large.pt models/sam2/                        ║
║                                                                  ║
║  Option C — HuggingFace web:                                     ║
║    https://huggingface.co/facebook/sam2.1-hiera-large            ║
║    Download sam2.1_hiera_large.pt  (~900 MB)                    ║
║    Place in: models/sam2/                                        ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
""")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def download_models(
    models_dir : str  = "models",
    yolo_only  : bool = False,
    sam2_only  : bool = False,
    verify_only: bool = False,
) -> None:
    """
    Orchestrate all model downloads.

    Parameters
    ----------
    models_dir  : root directory for model weights
    yolo_only   : download only YOLOv8 weights
    sam2_only   : download only SAM2 weights
    verify_only : only verify existing files
    """
    mdir = Path(models_dir).resolve()
    mdir.mkdir(parents=True, exist_ok=True)

    if verify_only:
        results = verify_models(mdir)
        all_ok  = all(results.values())
        if not all_ok:
            log.warning("Run  python data/download_models.py  to fetch missing files.")
        sys.exit(0 if all_ok else 1)

    results = {}

    if not sam2_only:
        yolo_path = download_yolo(mdir)
        results["yolov8n-seg.pt"] = yolo_path is not None

    if not yolo_only:
        weights_path, yaml_path = download_sam2(mdir)
        results["sam2.1_hiera_large.pt"]   = weights_path is not None
        results["sam2.1_hiera_large.yaml"] = yaml_path    is not None

    # ── Summary ──────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("Download Summary")
    log.info("=" * 60)
    for name, ok in results.items():
        status = "OK  ✓" if ok else "FAILED  ✗"
        log.info("  %-40s  %s", name, status)

    all_ok = all(results.values())
    if all_ok:
        log.info("")
        log.info("All models ready in: %s", mdir)
        log.info("")
        log.info("Next step — verify with:")
        log.info("  python data/download_models.py --verify-only")
    else:
        log.error("")
        log.error("Some downloads failed. See manual instructions above.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Download pretrained weights for UGVF-SEM: "
            "YOLOv8n-seg and SAM2.1 ViT-H."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--models-dir", default="models",
        help="Root directory where model weights will be stored.",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--yolo-only", action="store_true",
        help="Download only the YOLOv8n-seg weights.",
    )
    g.add_argument(
        "--sam2-only", action="store_true",
        help="Download only the SAM2.1 ViT-H weights.",
    )
    p.add_argument(
        "--verify-only", action="store_true",
        help="Only verify existing downloads, do not download anything.",
    )
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    download_models(
        models_dir  = args.models_dir,
        yolo_only   = args.yolo_only,
        sam2_only   = args.sam2_only,
        verify_only = args.verify_only,
    )
