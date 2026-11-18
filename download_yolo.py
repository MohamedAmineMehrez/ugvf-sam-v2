from pathlib import Path
import requests

def download_model():
    url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt"
    save_path = Path("yolov8n-seg.pt")
    
    if not save_path.exists():
        print("Downloading model...")
        response = requests.get(url)
        response.raise_for_status()
        save_path.write_bytes(response.content)
        print("Download complete!")
    else:
        print("Model already downloaded.")
    
    return save_path


if __name__ == "__main__":
    download_model()