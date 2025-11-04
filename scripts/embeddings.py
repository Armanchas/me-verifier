#!/usr/bin/env python3
"""
Script to generate facial embeddings using InceptionResnetV1.
Processes cropped faces and saves embeddings as .npy files along with a CSV for labels.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from facenet_pytorch import InceptionResnetV1
from tqdm import tqdm

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CROPPED_DIR = DATA_DIR / "cropped"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def generate_embedding(image_path):
    """
    Generate a 512-dimensional embedding for a face image.
    
    Args:
        image_path: Path to the face image
        
    Returns:
        numpy array of shape (512,)
    """
    try:
        img = Image.open(image_path).convert('RGB')
        
        # Convert to tensor and normalize
        img_tensor = torch.tensor(np.array(img)).permute(2, 0, 1).float()
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        # Normalize to [0, 1] and then to [-1, 1] (facenet expects)
        img_tensor = img_tensor / 255.0
        img_tensor = (img_tensor - 0.5) / 0.5
        
        # Generate embedding
        with torch.no_grad():
            embedding = resnet(img_tensor)
            embedding = embedding.cpu().numpy().flatten()
        
        return embedding
    except Exception as e:
        print(f"Error generating embedding for {image_path}: {e}")
        return None

def process_directory(image_dir, label):
    """
    Process all images in a directory and generate embeddings.
    
    Args:
        image_dir: Path to directory containing cropped face images
        label: Label for the images (0 for not_me, 1 for me)
        
    Returns:
        List of dictionaries with 'image_path', 'embedding', and 'label'
    """
    image_path = Path(image_dir)
    if not image_path.exists():
        print(f"Warning: {image_dir} does not exist. Skipping.")
        return []
    
    image_extensions = {'.jpg', '.jpeg', '.png'}
    image_files = [f for f in image_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    results = []
    
    for img_file in tqdm(image_files, desc=f"Processing {label}"):
        embedding = generate_embedding(img_file)
        if embedding is not None:
            results.append({
                'image_path': str(img_file),
                'embedding': embedding,
                'label': label
            })
    
    return results

def main():
    print("Generating facial embeddings...")
    print(f"Device: {device}")
    print("-" * 50)
    
    # Process cropped faces
    me_dir = CROPPED_DIR / "me"
    not_me_dir = CROPPED_DIR / "not_me"
    
    all_results = []
    
    # Process "me" images (label=1)
    print("\nProcessing 'me' images...")
    me_results = process_directory(me_dir, label=1)
    all_results.extend(me_results)
    
    # Process "not_me" images (label=0)
    print("\nProcessing 'not_me' images...")
    not_me_results = process_directory(not_me_dir, label=0)
    all_results.extend(not_me_results)
    
    if not all_results:
        print("No embeddings generated. Make sure you have cropped faces in data/cropped/")
        return
    
    # Extract embeddings and labels
    print("\nCollecting embeddings...")
    embeddings_list = []
    labels_list = []
    image_paths_list = []
    
    for result in all_results:
        embeddings_list.append(result['embedding'])
        labels_list.append(result['label'])
        image_paths_list.append(result['image_path'])
    
    if not embeddings_list:
        print("No valid embeddings generated!")
        return
    
    # Convert to numpy arrays
    embeddings_array = np.array(embeddings_list)
    labels_array = np.array(labels_list)
    
    # Save embeddings
    embeddings_file = EMBEDDINGS_DIR / "embeddings.npy"
    np.save(embeddings_file, embeddings_array)
    print(f"\nSaved embeddings to {embeddings_file}")
    print(f"Shape: {embeddings_array.shape}")
    
    # Save labels CSV
    df = pd.DataFrame({
        'image_path': image_paths_list,
        'label': labels_array
    })
    csv_file = EMBEDDINGS_DIR / "labels.csv"
    df.to_csv(csv_file, index=False)
    print(f"Saved labels to {csv_file}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("Summary:")
    print(f"  Total embeddings: {len(embeddings_list)}")
    print(f"  - 'me' (label=1): {np.sum(labels_array == 1)}")
    print(f"  - 'not_me' (label=0): {np.sum(labels_array == 0)}")
    print(f"  Embedding dimension: {embeddings_array.shape[1]}")
    print("=" * 50)

if __name__ == "__main__":
    main()

