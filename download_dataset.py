import requests
from pathlib import Path
from tqdm import tqdm
import zipfile
import hashlib

def download_and_extract_rodare_dataset(
    record_url: str = "https://rodare.hzdr.de/record/4124",
    save_dir: str = "data",
    extract: bool = True,
    delete_zip: bool = True,          # Default: delete after extraction
    chunk_size: int = 8192 * 4
):
    """
    Download and extract the dataset from https://rodare.hzdr.de/record/4124
    
    Features:
        - Automatic MD5 verification
        - Option to keep or delete the zip file (default: delete)
    """
    
    download_url = "https://rodare.hzdr.de/record/4124/files/data.zip?download=1"
    zip_filename = "data.zip"
    expected_md5 = "232b6ad530bff2fa96a6252029311eac"   # Official checksum
    
    save_path = Path(save_dir)
    zip_path = save_path / zip_filename
    
    # Create directory
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Check if dataset is already extracted
    if (save_path / "cloud").exists() or (save_path / "preprocessed").exists():
        print(f"✅ Dataset already extracted in: {save_path}")
        return save_path
    
    # ====================== DOWNLOAD ======================
    if not zip_path.exists():
        print("⬇️ Downloading dataset (~1.3 GB)... This may take some time.")
        
        response = requests.get(download_url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(zip_path, "wb") as f, tqdm(
            desc="Downloading data.zip",
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=chunk_size):
                size = f.write(data)
                bar.update(size)
        
        print(f"✅ Download completed: {zip_path}")
    else:
        print(f"✅ Zip file already exists: {zip_path}")
    
    # ====================== MD5 VERIFICATION ======================
    print("🔍 Verifying MD5 checksum...")
    with open(zip_path, "rb") as f:
        file_md5 = hashlib.md5()
        for chunk in iter(lambda: f.read(8192 * 4), b""):
            file_md5.update(chunk)
    
    computed_md5 = file_md5.hexdigest()
    
    if computed_md5 == expected_md5:
        print("✅ MD5 verification passed!")
    else:
        print("❌ MD5 verification FAILED!")
        print(f"Expected : {expected_md5}")
        print(f"Got      : {computed_md5}")
        raise ValueError("MD5 checksum mismatch! File may be corrupted.")
    
    # ====================== EXTRACTION ======================
    if extract:
        print("📦 Extracting dataset...")
        extract_path = save_path
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            members = zip_ref.namelist()
            for member in tqdm(members, desc="Extracting"):
                zip_ref.extract(member, extract_path)
        
        print(f"✅ Extraction completed in: {extract_path}")
        
        # Delete zip file (default behavior)
        if delete_zip and zip_path.exists():
            zip_path.unlink()
            print("🗑️  Zip file deleted to save disk space.")
        elif not delete_zip:
            print(f"📁 Zip file kept at: {zip_path}")
    
    return save_path


# ============================
# Usage Examples
# ============================

if __name__ == "__main__":
    # Default: download + verify + extract + delete zip
    dataset_path = download_and_extract_rodare_dataset()
    
    # If you want to keep the zip file:
    # dataset_path = download_and_extract_rodare_dataset(delete_zip=False)
    
    print(f"🎉 Dataset is ready at: {dataset_path}")