#!/usr/bin/env python3
"""
Convert existing RGB crops with black backgrounds to RGBA with transparency.
Assumes black (or near-black) pixels should be transparent.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


def convert_to_rgba_transparent(image_path, output_path, bg_threshold=30):
    """
    Convert RGB image with black background to RGBA with transparency.
    
    Args:
        image_path: Path to input RGB image
        output_path: Path to save RGBA image
        bg_threshold: Pixels darker than this (in all channels) become transparent
    """
    # Read image
    img = cv2.imread(str(image_path))
    
    if img is None:
        print(f"Warning: Could not read {image_path}")
        return False
    
    # Convert BGR to BGRA
    img_rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    
    # Create alpha channel: transparent where image is dark (black background)
    # A pixel is considered background if all RGB values are below threshold
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    alpha = np.where(gray > bg_threshold, 255, 0).astype(np.uint8)
    
    # Set alpha channel
    img_rgba[:, :, 3] = alpha
    
    # Save as PNG with transparency
    cv2.imwrite(str(output_path), img_rgba)
    return True


def main():
    # Process all crop types
    base_dir = Path("/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/synthetic")
    crop_types = ['grass', 'clover', 'weed']
    
    total_converted = 0
    total_failed = 0
    
    for crop_type in crop_types:
        crop_dir = base_dir / crop_type
        
        if not crop_dir.exists():
            print(f"Warning: Directory not found: {crop_dir}")
            continue
        
        # Get all PNG files
        png_files = sorted(crop_dir.glob("*.png"))
        
        if not png_files:
            print(f"No PNG files found in {crop_dir}")
            continue
        
        print(f"\nProcessing {len(png_files)} {crop_type} crops...")
        
        for img_path in tqdm(png_files, desc=f"Converting {crop_type}"):
            # Convert in-place (overwrite original)
            if convert_to_rgba_transparent(img_path, img_path):
                total_converted += 1
            else:
                total_failed += 1
    
    print("\n" + "="*60)
    print(f"Conversion complete!")
    print(f"Successfully converted: {total_converted}")
    print(f"Failed: {total_failed}")
    print("="*60)


if __name__ == "__main__":
    main()

