#!/usr/bin/env python3
"""
Script to detect and crop faces from images using MTCNN.
Processes images from data/me/ and data/not_me/ and saves cropped faces to data/cropped/.
"""

import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from facenet_pytorch import MTCNN
import torch

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CROPPED_DIR = DATA_DIR / "cropped"
ME_DIR = DATA_DIR / "me"
NOT_ME_DIR = DATA_DIR / "not_me"

# Output directories
CROPPED_ME_DIR = CROPPED_DIR / "me"
CROPPED_NOT_ME_DIR = CROPPED_DIR / "not_me"

# Create output directories
CROPPED_ME_DIR.mkdir(parents=True, exist_ok=True)
CROPPED_NOT_ME_DIR.mkdir(parents=True, exist_ok=True)

# Initialize MTCNN
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=device)

def crop_faces_from_directory(input_dir, output_dir, label):
    """
    Process all images in input_dir, detect faces, and save cropped faces to output_dir.
    
    Args:
        input_dir: Path to directory containing input images
        output_dir: Path to directory where cropped faces will be saved
        label: Label for logging purposes
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if not input_path.exists():
        print(f"Warning: {input_dir} does not exist. Skipping.")
        return 0
    
    # Supported image formats
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return 0
    
    processed_count = 0
    
    for img_file in image_files:
        try:
            # Load image
            img = Image.open(img_file).convert('RGB')
            
            # Detect face
            face = mtcnn(img)
            
            if face is not None:
                # Convert tensor to numpy array
                face_np = face.permute(1, 2, 0).cpu().numpy()
                
                # MTCNN returns normalized values [0, 1], so scale to [0, 255]
                if face_np.max() <= 1.0:
                    face_np = (face_np * 255).astype(np.uint8)
                else:
                    face_np = face_np.clip(0, 255).astype(np.uint8)
                
                # Convert to PIL Image
                face_img = Image.fromarray(face_np)
            else:
                # No face detected - resize entire image to 160x160
                face_img = img.resize((160, 160), Image.Resampling.LANCZOS)
            
            # Save cropped/resized image
            output_filename = f"{img_file.stem}_cropped.jpg"
            output_path_img = output_path / output_filename
            face_img.save(output_path_img, 'JPEG', quality=95)
            
            processed_count += 1
            if processed_count % 10 == 0:
                print(f"Processed {processed_count} images from {label}...")
                
        except Exception as e:
            print(f"Error processing {img_file.name}: {e}")
            continue
    
    print(f"\n{label}: Processed {processed_count} images")
    return processed_count

def main():
    print("Starting face detection and cropping...")
    print(f"Device: {device}")
    print("-" * 50)
    
    # Process "me" images
    print("\nProcessing 'me' images...")
    me_count = crop_faces_from_directory(ME_DIR, CROPPED_ME_DIR, "me")
    
    # Process "not_me" images
    print("\nProcessing 'not_me' images...")
    not_me_count = crop_faces_from_directory(NOT_ME_DIR, CROPPED_NOT_ME_DIR, "not_me")
    
    print("\n" + "=" * 50)
    print(f"Total cropped faces: {me_count + not_me_count}")
    print(f"  - 'me': {me_count}")
    print(f"  - 'not_me': {not_me_count}")
    print("=" * 50)

if __name__ == "__main__":
    main()

