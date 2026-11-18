from pathlib import Path
import requests
from tqdm import tqdm

def download_sam2(
    model_name: str = "sam2.1_hiera_large",
    save_dir: str = "models/sam2",
    show_progress: bool = True
):
    """
    Download SAM 2 model and save it in models/sam2 folder.
    
    Available models:
        - sam2.1_hiera_tiny
        - sam2.1_hiera_small
        - sam2.1_hiera_base_plus
        - sam2.1_hiera_large     ← Best quality (default)
    """
    
    url = f"https://dl.fbaipublicfiles.com/segment_anything_2/092824/{model_name}.pt"
    
    save_path = Path(save_dir) / f"{model_name}.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    if save_path.exists():
        print(f"✅ Model already exists: {save_path}")
        return save_path
    
    print(f"⬇️ Downloading {model_name}.pt ... (this may take a while)")
    
    if show_progress:
        # With progress bar
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(save_path, "wb") as f, tqdm(
            desc=model_name,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=8192):
                size = f.write(data)
                bar.update(size)
    else:
        # Simple download (no progress bar)
        response = requests.get(url)
        response.raise_for_status()
        save_path.write_bytes(response.content)
    
    print(f"✅ Download completed successfully!")
    print(f"📍 Saved at: {save_path}")
    return save_path


# ============================
# Usage
# ============================

if __name__ == "__main__":
    # Best quality model
    model_path = download_sam2("sam2.1_hiera_large")
    
    # Lighter model (faster)
    # model_path = download_sam2("sam2.1_hiera_base_plus")
    
    # Smallest model
    # model_path = download_sam2("sam2.1_hiera_small")