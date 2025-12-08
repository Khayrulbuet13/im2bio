#!/usr/bin/env python3
"""
Prepare background images for synthetic generation:
1. Crop to square using smallest dimension
2. Crop from right side of the image
3. Resize to 2000x2000
"""

import os
from PIL import Image
from pathlib import Path
from tqdm import tqdm


def prepare_background(input_path, output_path, target_size=2000):
    """
    Prepare background image by cropping to square and resizing.
    
    Args:
        input_path: Path to input image
        output_path: Path to save processed image
        target_size: Target size for output (default 2000x2000)
    """
    # Load image
    img = Image.open(input_path).convert('RGB')
    width, height = img.size
    
    # Get smallest dimension for square crop
    crop_size = min(width, height)
    
    # Crop from right side
    # For right-side crop: take from (width - crop_size) to width
    # Center vertically
    left = width - crop_size
    top = (height - crop_size) // 2
    right = width
    bottom = top + crop_size
    
    # Crop to square
    img_cropped = img.crop((left, top, right, bottom))
    
    # Resize to target size
    img_resized = img_cropped.resize((target_size, target_size), Image.LANCZOS)
    
    # Save
    img_resized.save(output_path, quality=95)
    
    return img_cropped.size, img_resized.size


def main():
    # Paths
    input_dir = Path("/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/synthetic/background")
    output_dir = Path("/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/synthetic/background_prepared")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_dir.glob(f'*{ext}'))
        image_files.extend(input_dir.glob(f'*{ext.upper()}'))
    
    if not image_files:
        print(f"No image files found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} background images")
    print(f"Processing: crop to square (right-side), resize to 2000x2000")
    print()
    
    success_count = 0
    failed_count = 0
    
    for img_path in tqdm(image_files, desc="Processing backgrounds"):
        try:
            # Output filename (convert to .jpg)
            output_filename = img_path.stem + '.jpg'
            output_path = output_dir / output_filename
            
            # Process image
            orig_size, final_size = prepare_background(img_path, output_path)
            success_count += 1
            
        except Exception as e:
            print(f"\nError processing {img_path.name}: {e}")
            failed_count += 1
    
    print("\n" + "="*60)
    print(f"Processing complete!")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {failed_count}")
    print(f"Output directory: {output_dir}")
    print("="*60)
    
    # Show example
    if success_count > 0:
        print("\nExample transformations:")
        for img_path in list(image_files)[:3]:
            img = Image.open(img_path)
            crop_size = min(img.size)
            print(f"  {img_path.name}: {img.size} → crop {crop_size}x{crop_size} (right) → 2000x2000")


if __name__ == "__main__":
    main()

