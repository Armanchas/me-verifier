#!/usr/bin/env python3
"""
Simple script to download portrait images from Unsplash for training data.
Note: This requires an Unsplash API key (free at https://unsplash.com/developers)
Alternatively, you can manually download from https://unsplash.com/s/photos/portrait
"""

import os
import sys
import requests
from pathlib import Path
from PIL import Image
from io import BytesIO
import time

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NOT_ME_DIR = DATA_DIR / "not_me"

NOT_ME_DIR.mkdir(parents=True, exist_ok=True)

def download_from_unsplash_api(api_key, count=100):
    """
    Download images from Unsplash API.
    Requires API key from https://unsplash.com/developers
    """
    if not api_key:
        print("Unsplash API key not provided.")
        print("Get a free API key at: https://unsplash.com/developers")
        return False
    
    url = "https://api.unsplash.com/photos/random"
    headers = {"Authorization": f"Client-ID {api_key}"}
    params = {
        "query": "portrait",
        "count": min(count, 30),  # Max 30 per request
        "orientation": "portrait"
    }
    
    downloaded = 0
    for i in range(0, count, 30):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            photos = response.json()
            
            for photo in photos:
                if downloaded >= count:
                    break
                
                img_url = photo["urls"]["regular"]
                img_response = requests.get(img_url, timeout=10)
                img_response.raise_for_status()
                
                img = Image.open(BytesIO(img_response.content))
                img = img.convert('RGB')
                
                # Resize if too large
                if img.size[0] > 1920 or img.size[1] > 1920:
                    img.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
                
                filename = f"unsplash_{downloaded:04d}.jpg"
                img.save(NOT_ME_DIR / filename, 'JPEG', quality=90)
                downloaded += 1
                print(f"Downloaded {filename} ({downloaded}/{count})")
                
                time.sleep(0.5)  # Be respectful with API rate limits
                
        except Exception as e:
            print(f"Error downloading: {e}")
            continue
    
    print(f"\nDownloaded {downloaded} images to {NOT_ME_DIR}")
    return downloaded > 0

def create_manual_guide():
    """Create a guide for manual download."""
    guide_file = NOT_ME_DIR / "DOWNLOAD_GUIDE.txt"
    with open(guide_file, 'w') as f:
        f.write("""DOWNLOAD GUIDE - Negative Face Dataset
==========================================

EASIEST METHOD - Manual Download (Recommended):
----------------------------------------------
1. Go to: https://unsplash.com/s/photos/portrait
2. Scroll through and download 200-400 portrait images
3. Save them directly to this directory (data/not_me/)

Alternative: https://www.pexels.com/search/portrait/

KAGGLE METHOD:
--------------
1. Install: pip install kaggle
2. Setup API key at kaggle.com/docs/api
3. Run: kaggle datasets download -d atulanandjha/lfwpeople
4. Extract and copy faces here

UNSPLASH API METHOD:
--------------------
1. Get free API key: https://unsplash.com/developers
2. Run: python scripts/download_unsplash.py YOUR_API_KEY
3. Or edit this script and add your API key

IMAGE REQUIREMENTS:
------------------
- Various lighting conditions
- Different angles (frontal, profile, 3/4)
- Different expressions
- JPEG or PNG format
- At least one clear face per image
- Good quality (not too blurry)

MINIMUM: 200-400 images for "not_me" class
""")
    
    print(f"\nCreated download guide at {guide_file}")

def main():
    print("=" * 60)
    print("Download Helper for Negative Face Dataset")
    print("=" * 60)
    
    # Try to get API key from multiple sources
    api_key = None
    
    # Method 1: Command-line argument
    if len(sys.argv) > 1:
        api_key = sys.argv[1]
        print(f"\nUsing API key from command line")
    
    # Method 2: Environment variable
    elif os.getenv('UNSPLASH_API_KEY'):
        api_key = os.getenv('UNSPLASH_API_KEY')
        print(f"\nUsing API key from environment variable")
    
    # Method 3: Check for .env file
    else:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            try:
                from dotenv import load_dotenv
                load_dotenv(env_file)
                api_key = os.getenv('UNSPLASH_API_KEY')
                if api_key:
                    print(f"\nUsing API key from .env file")
            except ImportError:
                pass
    
    # If API key found, try to download
    if api_key:
        print(f"\nAttempting to download via Unsplash API...")
        success = download_from_unsplash_api(api_key, count=200)
        if success:
            print("\n✓ Download complete!")
        else:
            print("\n✗ Download failed. Check your API key and try again.")
    else:
        print("\nOPTIONS:")
        print("1. Manual download (RECOMMENDED - Easiest)")
        print("   → Go to: https://unsplash.com/s/photos/portrait")
        print("   → Download 200-400 images directly")
        print("   → Save to data/not_me/")
        print("\n2. Unsplash API - Three ways to provide your API key:")
        print("   a) Command line: python scripts/download_unsplash.py YOUR_API_KEY")
        print("   b) Environment variable: export UNSPLASH_API_KEY='your_key'")
        print("   c) Add to .env file: UNSPLASH_API_KEY=your_key")
        print("\n   Get free API key at: https://unsplash.com/developers")
        print("\n3. Kaggle (requires setup)")
        print("   → pip install kaggle")
        print("   → Setup API key")
        print("   → kaggle datasets download -d atulanandjha/lfwpeople")
        
        create_manual_guide()
        
        print("\n" + "=" * 60)
        print("NEXT STEPS:")
        print("=" * 60)
        print("1. Add 40-50 photos of yourself to data/me/")
        print("2. Add 200-400 photos of others to data/not_me/")
        print("   (Easiest: Download from Unsplash manually)")
        print("3. Run: python scripts/crop_faces.py")
        print("=" * 60)

if __name__ == "__main__":
    main()

