#!/usr/bin/env python3
"""
Script to crop images using binary masks.
Reads binary masks from dataset/binary, applies them to corresponding images
from dataset/train, and saves cropped results to dataset/cropped.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


def crop_image_with_mask(image_path, mask_path, output_dir, image_id):
    """
    Crop an image using blob detection on a binary mask.
    Each blob/connected component is saved as a separate cropped image.
    
    Args:
        image_path: Path to the input image (JPG)
        mask_path: Path to the binary mask (PNG)
        output_dir: Directory to save the cropped images
        image_id: Image ID for naming output files
    
    Returns:
        Number of blobs/crops created
    """
    # Read the image and mask
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    if mask is None:
        raise ValueError(f"Could not read mask: {mask_path}")
    
    # Ensure mask is binary (0 or 255)
    # Use a lower threshold to handle masks with values like 122
    _, mask_binary = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    
    # Find connected components (blobs)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_binary, connectivity=8)
    
    # num_labels includes background (label 0), so actual blobs are num_labels - 1
    num_blobs = num_labels - 1
    
    if num_blobs == 0:
        print(f"Warning: No blobs found in mask {mask_path.name}, skipping...")
        return 0
    
    # Process each blob (skip label 0 which is background)
    for blob_idx in range(1, num_labels):
        # Get blob statistics
        x, y, w, h, area = stats[blob_idx]
        
        # Skip very small blobs (noise)
        if area < 100:  # Adjust this threshold as needed
            continue
        
        # Create a mask for this specific blob
        blob_mask = np.uint8(labels == blob_idx) * 255
        
        # Crop the image and mask to the bounding box
        cropped_image = image[y:y+h, x:x+w]
        cropped_blob_mask = blob_mask[y:y+h, x:x+w]
        
        # Create transparent background (RGBA)
        cropped_rgba = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2BGRA)
        cropped_rgba[:, :, 3] = cropped_blob_mask
        masked_image = cropped_rgba
        
        # Save with blob index in filename
        output_path = output_dir / f"{image_id}_blob_{blob_idx-1:03d}.png"
        cv2.imwrite(str(output_path), masked_image)
    
    return num_blobs


def main():
    # Define paths
    binary_dir = Path("/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/binary")
    train_dir = Path("/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/train")
    output_dir = Path("/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/cropped")
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all binary masks
    mask_files = sorted(binary_dir.glob("*.png"))
    
    if not mask_files:
        print(f"No mask files found in {binary_dir}")
        return
    
    print(f"Found {len(mask_files)} binary masks")
    
    # Process each mask
    total_images = 0
    total_blobs = 0
    skip_count = 0
    error_count = 0
    
    for mask_path in tqdm(mask_files, desc="Processing images"):
        # Extract image ID from mask filename (e.g., ID1012260530.png -> ID1012260530)
        image_id = mask_path.stem
        
        # Find corresponding image in train folder
        image_path = train_dir / f"{image_id}.jpg"
        
        if not image_path.exists():
            print(f"Warning: Image not found for mask {mask_path.name}")
            skip_count += 1
            continue
        
        try:
            num_blobs = crop_image_with_mask(image_path, mask_path, output_dir, image_id)
            if num_blobs > 0:
                total_images += 1
                total_blobs += num_blobs
            else:
                skip_count += 1
        except Exception as e:
            print(f"Error processing {image_id}: {e}")
            error_count += 1
    
    print("\n" + "="*60)
    print(f"Processing complete!")
    print(f"Images processed: {total_images}")
    print(f"Total blobs/crops created: {total_blobs}")
    print(f"Skipped (empty masks or missing images): {skip_count}")
    print(f"Errors: {error_count}")
    print(f"Output directory: {output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()

