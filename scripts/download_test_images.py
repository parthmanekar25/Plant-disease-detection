#!/usr/bin/env python3
"""
Download additional plant disease test images
"""

import os
import requests
from pathlib import Path
from tqdm import tqdm

def download_file(url, destination, description="Downloading"):
    """Download file with progress bar"""
    try:
        response = requests.get(url, stream=True, timeout=10)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        
        with open(destination, 'wb') as file, tqdm(
            desc=description,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as progress_bar:
            for data in response.iter_content(chunk_size=1024):
                size = file.write(data)
                progress_bar.update(size)
        return True
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False

def main():
    """Download test images"""
    samples_dir = Path(__file__).parent.parent / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("🌿 Downloading Plant Disease Test Images")
    print("=" * 60)
    
    # Public domain plant disease images from Wikimedia Commons
    test_images = {
        'potato_early_blight.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Early_Blight_on_Potato.jpg/800px-Early_Blight_on_Potato.jpg',
        'corn_common_rust.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/0b/Corn_rust.jpg/800px-Corn_rust.jpg',
        'grape_black_rot.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8f/Black_rot_on_grape_leaves.jpg/800px-Black_rot_on_grape_leaves.jpg',
        'tomato_septoria.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/5/5c/Septoria_lycopersici_on_tomato_leaf.JPG/800px-Septoria_lycopersici_on_tomato_leaf.JPG',
        'wheat_leaf_rust.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/ac/Wheat_leaf_rust.jpg/800px-Wheat_leaf_rust.jpg',
        'apple_scab.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/2/20/Apple_scab.jpg/800px-Apple_scab.jpg',
    }
    
    success_count = 0
    
    for filename, url in test_images.items():
        destination = samples_dir / filename
        
        if destination.exists():
            print(f"\n✓ {filename} already exists")
            success_count += 1
            continue
        
        print(f"\n📥 Downloading {filename}...")
        if download_file(url, destination, filename):
            print(f"   ✅ Saved: {destination}")
            success_count += 1
        else:
            print(f"   ⚠️  Failed to download {filename}")
    
    print("\n" + "=" * 60)
    print(f"📊 Downloaded {success_count}/{len(test_images)} images")
    print(f"📁 Location: {samples_dir.absolute()}")
    print("\n🚀 Ready to test!")
    print("   Run: python scripts/plant_detector.py --image data/samples/potato_early_blight.jpg")
    print("=" * 60)

if __name__ == "__main__":
    main()
