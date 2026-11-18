"""
download_rodare.py
==================
Downloads the Rodare Repository record #4124:
  "Data-efficient U-Net for Segmentation of Carbide Microstructures
   in SEM Images of Steel Alloys"  (Haupt et al., 2025)

Dataset URL : https://rodare.hzdr.de/record/4124
Direct ZIP  : https://rodare.hzdr.de/record/4124/files/data.zip
Size        : ~1.3 GB

Contents after extraction
--------------------------
data/raw/
├── images/
│   ├── JFL/          # 10 x (se2 + inlens) .tif pairs  — JFL steel
│   └── ANP-10/       # 3  x (se2 + inlens) .tif pairs  — ANP-10 steel
└── masks/
    ├── JFL/          # 10 binary .png masks
    └── ANP-10/       # 3  binary .png masks

Usage
------
    python data/download_rodare.py                  # default paths
    python data/download_rodare.py --dest data/raw  # custom destination
    python data/download_rodare.py --verify-only    # check existing download

NOTE: If the direct URL is blocked by your institution, see the manual
      download instructions printed at the end of this script.
"""

import argparse
import hashlib
import logging
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Rodare record metadata API (InvenioRDM REST API)
RODARE_API_URL   = "https://rodare.hzdr.de/api/records/4124"

# Direct file download URLs (two mirrors in order of preference)
DOWNLOAD_URLS = [
    # Primary: Rodare direct
    "https://rodare.hzdr.de/record/4124/files/data.zip",
    # Fallback: Zenodo mirror (Rodare is built on InvenioRDM, same infrastructure)
    "https://zenodo.org/record/14187080/files/data.zip",
]

# Expected MD5 checksum of the ZIP file (update after first successful download)
# Set to None to skip integrity check (not recommended for reproducibility)
EXPECTED_MD5: Optional[str] = None   # e.g. "d41d8cd98f00b204e9800998ecf8427e"

# Expected number of files after extraction (sanity check)
EXPECTED_IMAGE_PAIRS = 13   # 13 (se2, inlens) pairs across JFL + ANP-10
EXPECTED_MASKS       = 13   # 13 binary masks

ZIP_FILENAME = "data.zip"
CHUNK_SIZE   = 1024 * 1024  # 1 MB per chunk for progress reporting

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("download_rodare")


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def human_bytes(n: int) -> str:
    """Convert byte count to human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def md5_file(path: Path, chunk: int = 8192) -> str:
    """Compute MD5 checksum of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while buf := f.read(chunk):
            h.update(buf)
    return h.hexdigest()


def _progress_bar(downloaded: int, total: int, width: int = 40) -> str:
    """Return an ASCII progress bar string."""
    if total <= 0:
        return f"  {human_bytes(downloaded)} downloaded"
    ratio    = min(downloaded / total, 1.0)
    filled   = int(width * ratio)
    bar      = "█" * filled + "░" * (width - filled)
    percent  = ratio * 100
    return f"  [{bar}] {percent:5.1f}%  {human_bytes(downloaded)} / {human_bytes(total)}"


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def fetch_record_metadata(api_url: str) -> dict:
    """
    Query the Rodare InvenioRDM API to get record metadata and
    resolve the actual download URL and file checksum.

    Returns a dict with keys: 'files', 'title', 'doi'.
    Raises RuntimeError if the record cannot be reached.
    """
    import json
    log.info("Querying Rodare API: %s", api_url)
    try:
        req = Request(api_url, headers={"Accept": "application/json"})
        with urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        log.info("  Title : %s", data.get("metadata", {}).get("title", "N/A"))
        log.info("  DOI   : %s", data.get("doi", "N/A"))
        return data
    except (URLError, HTTPError) as exc:
        log.warning("Could not reach Rodare API (%s). Falling back to direct URLs.", exc)
        return {}


def resolve_download_urls(metadata: dict) -> list[str]:
    """Resolve ZIP download URLs from Rodare metadata if available."""
    urls = []
    for file_info in metadata.get("files", []):
        filename = file_info.get("filename", "")
        if filename.endswith(".zip"):
            links = file_info.get("links", {})
            if links.get("download"):
                urls.append(links["download"])
            if links.get("self"):
                urls.append(links["self"])
    for file_info in metadata.get("metadata", {}).get("files", []):
        filename = file_info.get("filename", "")
        if filename.endswith(".zip"):
            links = file_info.get("links", {})
            if links.get("download"):
                urls.append(links["download"])
            if links.get("self"):
                urls.append(links["self"])
    return [u for u in urls if u]


def download_file(
    url: str,
    dest: Path,
    expected_md5: Optional[str] = None,
    resume: bool = True,
) -> bool:
    """
    Download a file from *url* to *dest* with:
      - Resumable download (HTTP Range requests)
      - Live progress bar
      - Optional MD5 integrity check

    Returns True on success, False on network error (allows fallback).
    Raises ValueError if the integrity check fails (corrupt download).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)

    # ----- Determine resume offset -----
    existing_bytes = dest.stat().st_size if (dest.exists() and resume) else 0
    if existing_bytes:
        log.info("Resuming download from byte %s", human_bytes(existing_bytes))

    headers = {"User-Agent": "UGVF-SEM/1.0 (research downloader)"}
    if existing_bytes:
        headers["Range"] = f"bytes={existing_bytes}-"

    try:
        req  = Request(url, headers=headers)
        resp = urlopen(req, timeout=30)
    except (URLError, HTTPError) as exc:
        log.warning("  URL failed (%s): %s", url, exc)
        return False

    total_bytes = int(resp.headers.get("Content-Length", 0)) + existing_bytes
    log.info("  Source : %s", url)
    log.info("  Target : %s", dest)
    if total_bytes:
        log.info("  Size   : %s", human_bytes(total_bytes))

    # ----- Stream to disk -----
    mode = "ab" if existing_bytes else "wb"
    downloaded = existing_bytes
    t0 = time.time()

    with open(dest, mode) as fh:
        try:
            while chunk := resp.read(CHUNK_SIZE):
                fh.write(chunk)
                downloaded += len(chunk)
                elapsed = time.time() - t0 or 1e-6
                speed   = (downloaded - existing_bytes) / elapsed
                bar     = _progress_bar(downloaded, total_bytes)
                print(f"\r{bar}  @ {human_bytes(int(speed))}/s", end="", flush=True)
        except Exception as exc:
            print()   # newline after progress bar
            log.error("Download interrupted: %s", exc)
            return False

    print()   # newline after completed progress bar
    elapsed = time.time() - t0
    log.info(
        "  Done   : %s in %.1f s  (avg %.1f MB/s)",
        human_bytes(downloaded),
        elapsed,
        (downloaded - existing_bytes) / elapsed / 1e6,
    )

    # ----- Integrity check -----
    if expected_md5:
        log.info("Verifying MD5 checksum …")
        actual = md5_file(dest)
        if actual != expected_md5:
            raise ValueError(
                f"MD5 mismatch!\n  expected : {expected_md5}\n  actual   : {actual}\n"
                f"  File may be corrupt. Delete {dest} and retry."
            )
        log.info("  MD5 OK : %s", actual)

    return True


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """
    Extract *zip_path* into *dest_dir*.
    Skips files that already exist with the same size (safe to re-run).
    Shows a per-file progress counter.
    """
    log.info("Extracting %s  →  %s", zip_path.name, dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members  = zf.infolist()
        n        = len(members)
        skipped  = 0
        extracted = 0

        for i, member in enumerate(members, 1):
            target = dest_dir / member.filename
            # Skip if already extracted with correct size
            if target.exists() and target.stat().st_size == member.file_size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            zf.extract(member, dest_dir)
            extracted += 1
            print(
                f"\r  [{i:4d}/{n}]  {member.filename[:60]:<60}",
                end="",
                flush=True,
            )

    print()
    log.info("  Extracted : %d files  |  Skipped (already present): %d", extracted, skipped)


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def verify_dataset(raw_dir: Path) -> bool:
    """
    Check that the extracted dataset has the expected structure.
    Returns True if everything looks correct, False otherwise.
    """
    log.info("Verifying dataset structure in %s …", raw_dir)

    issues = []

    # Check for image directories
    for steel in ("JFL", "ANP-10"):
        img_dir  = raw_dir / "images" / steel
        mask_dir = raw_dir / "masks"  / steel
        if not img_dir.exists():
            issues.append(f"Missing image directory: {img_dir}")
        if not mask_dir.exists():
            issues.append(f"Missing mask directory:  {mask_dir}")

    # Count total SEM image files
    tif_files = list(raw_dir.rglob("*.tif")) + list(raw_dir.rglob("*.tiff"))
    png_files = list(raw_dir.rglob("*.png"))

    log.info("  .tif/.tiff files found : %d  (expected >= %d)", len(tif_files), EXPECTED_IMAGE_PAIRS * 2)
    log.info("  .png mask files found  : %d  (expected >= %d)", len(png_files), EXPECTED_MASKS)

    if len(tif_files) < EXPECTED_IMAGE_PAIRS * 2:
        issues.append(
            f"Too few TIFF files: found {len(tif_files)}, "
            f"expected at least {EXPECTED_IMAGE_PAIRS * 2}"
        )

    if issues:
        log.error("Dataset verification FAILED:")
        for issue in issues:
            log.error("  ✗ %s", issue)
        return False

    log.info("Dataset verification PASSED ✓")
    return True


# ---------------------------------------------------------------------------
# Manual download instructions
# ---------------------------------------------------------------------------

MANUAL_INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════════════╗
║           MANUAL DOWNLOAD INSTRUCTIONS — Rodare #4124               ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  If automatic download fails (firewall, institutional proxy, etc.): ║
║                                                                      ║
║  1. Open in your browser:                                            ║
║     https://rodare.hzdr.de/record/4124                              ║
║                                                                      ║
║  2. Click "Download all" or download "data.zip"                   ║
║     (~1.3 GB)                                                        ║
║                                                                      ║
║  3. Place the ZIP in:  data/                                         ║
║                                                                      ║
║  4. Re-run this script with --skip-download:                         ║
║     python data/download_rodare.py --skip-download                   ║
║                                                                      ║
║  Alternative: wget / curl on a machine with access                   ║
║     wget "https://rodare.hzdr.de/record/4124/files/data.zip"      ║
║     scp data.zip your-server:UGVF-SEM/data/                         ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def download_rodare(
    dest_dir: str      = "data/raw",
    zip_dir: str       = "data",
    skip_download: bool = False,
    verify_only: bool  = False,
    force: bool        = False,
) -> Path:
    """
    Full pipeline:
      1. (optional) Query Rodare API for metadata
      2. Download data.zip with resume support
      3. Verify MD5 checksum
      4. Extract to dest_dir
      5. Verify dataset structure

    Parameters
    ----------
    dest_dir       : where to extract dataset files
    zip_dir        : where to store the downloaded ZIP
    skip_download  : skip download step (use existing ZIP)
    verify_only    : only verify existing extraction, no download
    force          : re-download even if ZIP already exists

    Returns
    -------
    Path to the extracted raw data directory.
    """
    dest_path = Path(dest_dir).resolve()
    zip_path  = Path(zip_dir).resolve() / ZIP_FILENAME

    # ------ Verify-only mode ------
    if verify_only:
        if not dest_path.exists():
            log.error("Cannot verify: %s does not exist.", dest_path)
            sys.exit(1)
        ok = verify_dataset(dest_path)
        sys.exit(0 if ok else 1)

    # ------ Skip download ------
    if not skip_download:
        if zip_path.exists() and not force:
            log.info("ZIP already present at %s — skipping download.", zip_path)
            log.info("  Use --force to re-download.")
        else:
            log.info("=" * 60)
            log.info("Downloading Rodare dataset #4124")
            log.info("=" * 60)

            # Try to get metadata from API
            metadata = fetch_record_metadata(RODARE_API_URL)
            urls = resolve_download_urls(metadata) + DOWNLOAD_URLS

            # Try each URL in order
            success = False
            for url in urls:
                log.info("Trying URL: %s", url)
                ok = download_file(
                    url          = url,
                    dest         = zip_path,
                    expected_md5 = EXPECTED_MD5,
                    resume       = True,
                )
                if ok:
                    success = True
                    break
                log.warning("  → Failed, trying next URL …")

            if not success:
                log.error("All download URLs failed.")
                print(MANUAL_INSTRUCTIONS)
                sys.exit(1)

    else:
        if not zip_path.exists():
            log.error(
                "--skip-download specified but ZIP not found at %s", zip_path
            )
            print(MANUAL_INSTRUCTIONS)
            sys.exit(1)
        log.info("Using existing ZIP: %s", zip_path)

    # ------ Extract ------
    extract_zip(zip_path, dest_path)

    # ------ Verify ------
    ok = verify_dataset(dest_path)
    if not ok:
        log.warning(
            "Verification warnings above. The ZIP may have a different internal "
            "structure than expected. Check %s manually.", dest_path
        )

    log.info("")
    log.info("Dataset ready at: %s", dest_path)
    return dest_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Download and verify the Rodare #4124 carbide SEM dataset "
            "for UGVF-SEM training."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dest", default="data/raw",
        help="Directory where the dataset will be extracted.",
    )
    p.add_argument(
        "--zip-dir", default="data",
        help="Directory where the downloaded ZIP will be stored.",
    )
    p.add_argument(
        "--skip-download", action="store_true",
        help="Skip downloading; extract an already-downloaded ZIP.",
    )
    p.add_argument(
        "--verify-only", action="store_true",
        help="Only verify an existing extraction, do not download.",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-download even if the ZIP already exists.",
    )
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    download_rodare(
        dest_dir      = args.dest,
        zip_dir       = args.zip_dir,
        skip_download = args.skip_download,
        verify_only   = args.verify_only,
        force         = args.force,
    )
