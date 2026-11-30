"""
Script to download and prepare Flickr8k dataset
This is a lightweight dataset perfect for laptops (~1GB)
"""
import os
import zipfile
import urllib.request
from pathlib import Path

def download_flickr8k():
    """
    Download Flickr8k dataset from GitHub mirror
    Total size: ~1GB (8,091 images)
    """
    print("=" * 50)
    print("FLICKR8K DATASET DOWNLOAD")
    print("=" * 50)
    
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Dataset URLs (using GitHub mirror - easier than Kaggle API)
    urls = {
        "images": "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip",
        "text": "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip"
    }
    
    for name, url in urls.items():
        zip_path = data_dir / f"{name}.zip"
        
        if not zip_path.exists():
            print(f"\n📥 Downloading {name}...")
            try:
                urllib.request.urlretrieve(url, zip_path)
                print(f"✓ Downloaded {name}.zip")
            except Exception as e:
                print(f"❌ Error downloading {name}: {e}")
                print("\n⚠️  Alternative: Download manually from:")
                print(f"   {url}")
                print(f"   Save to: {zip_path}")
                continue
        else:
            print(f"✓ {name}.zip already exists")
        
        # Extract
        extract_dir = data_dir / name
        if not extract_dir.exists():
            print(f"📦 Extracting {name}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            print(f"✓ Extracted {name}")
        else:
            print(f"✓ {name} already extracted")
    
    # Verify dataset
    images_dir = data_dir / "Flicker8k_Dataset"
    captions_file = data_dir / "Flickr8k.token.txt"
    
    if images_dir.exists() and captions_file.exists():
        num_images = len(list(images_dir.glob("*.jpg")))
        print(f"\n✅ Dataset ready!")
        print(f"   Images: {num_images}")
        print(f"   Captions file: {captions_file}")
    else:
        print("\n⚠️  Dataset incomplete. Please check the data/ folder")
        print(f"   Expected: {images_dir}")
        print(f"   Expected: {captions_file}")

if __name__ == "__main__":
    download_flickr8k()
    print("\n" + "=" * 50)
    print("Next step: Run 'python preprocess.py'")
    print("=" * 50)
