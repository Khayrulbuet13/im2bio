#!/usr/bin/env python3
"""
Visualize synthetic image generation outputs:
1. Original synthetic image
2. Segmentation mask (grass, clover, weed, background)
3. Depth/height map
"""

import os
import sys
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Add path for decode_segmap
sys.path.insert(0, '/g/g90/islam11/simulations/im2bio/biomass_prediction/SemiSupGrassClover/synthetic_gen')
from decode_segmap import decode_segmap


def visualize_sample(img_num, gen_dir, save_dir=None):
    """
    Visualize a synthetic image, its segmentation mask, and depth map.
    
    Args:
        img_num: Image number (e.g., '00000')
        gen_dir: Directory containing generated images
        save_dir: Optional directory to save visualizations
    """
    # Load original image
    img_path = os.path.join(gen_dir, f'{img_num}.jpg')
    img = Image.open(img_path)
    
    # Load ground truth
    gt_path = os.path.join(gen_dir, f'gt_{img_num}.npz')
    gt_data = np.load(gt_path)
    gt = gt_data['arr_0']  # Shape: (2000, 2000, 4)
    
    # Calculate coverage statistics
    bg_coverage = gt[:,:,0].mean() * 100
    grass_coverage = gt[:,:,1].mean() * 100
    clover_coverage = gt[:,:,2].mean() * 100
    weed_coverage = gt[:,:,3].mean() * 100
    
    print(f"\nImage {img_num} Statistics:")
    print(f"  Background: {bg_coverage:.1f}%")
    print(f"  Grass:      {grass_coverage:.1f}%")
    print(f"  Clover:     {clover_coverage:.1f}%")
    print(f"  Weed:       {weed_coverage:.1f}%")
    
    # Create segmentation mask visualization
    gt_class = np.argmax(gt, axis=-1)  # Get dominant class per pixel
    seg_mask_rgb = decode_segmap(gt_class, dataset='irish')
    seg_mask_img = (seg_mask_rgb * 255).astype(np.uint8)
    
    # Create overlay with alpha=0.5
    img_array = np.array(img)
    overlay = (0.5 * img_array + 0.5 * seg_mask_img).astype(np.uint8)
    
    # Create depth/height map visualization
    # Based on the original code: brightness = 1 / background_probability
    norm = np.sum(gt, axis=-1, keepdims=True)
    gt_normalized = gt / (norm + 1e-8)
    brightness = 1 / (gt_normalized[:, :, 0] + 0.02)  # Add small value to avoid division by zero
    brightness = brightness / 50
    brightness = np.clip(brightness, 0, 1)
    
    # Create grayscale depth map
    depth_map = (brightness * 255).astype(np.uint8)
    
    # Create colored depth map (for better visualization)
    depth_colored = plt.cm.viridis(brightness)[:, :, :3]
    depth_colored_img = (depth_colored * 255).astype(np.uint8)
    
    # Create figure with subplots - 2x3 layout
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    
    # Row 1: Original, Mask, Overlay
    axes[0, 0].imshow(img)
    axes[0, 0].set_title(f'Original Synthetic Image ({img_num})', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Segmentation mask
    axes[0, 1].imshow(seg_mask_img)
    axes[0, 1].set_title('Segmentation Mask Only', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Overlay with alpha=0.5
    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title('Segmentation Overlay (α=0.5)\nMask + Original Image', 
                         fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Add legend for segmentation
    import seaborn as sns
    palette = np.asarray(sns.color_palette("bright", n_colors=5))
    colors = palette[:4]  # background, grass, clover, weed
    labels = ['Background', 'Grass', 'Clover', 'Weed']
    patches = [mpatches.Patch(color=colors[i], label=f'{labels[i]} ({[bg_coverage, grass_coverage, clover_coverage, weed_coverage][i]:.1f}%)') 
               for i in range(4)]
    axes[0, 2].legend(handles=patches, loc='upper right', fontsize=10)
    
    # Row 2: Probability channels
    # Background probability
    im0 = axes[1, 0].imshow(gt[:,:,0], cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title(f'Background Probability\n(mean={bg_coverage:.1f}%)', 
                         fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im0, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # Grass probability
    im1 = axes[1, 1].imshow(gt[:,:,1], cmap='hot', vmin=0, vmax=1)
    axes[1, 1].set_title(f'Grass Probability\n(mean={grass_coverage:.1f}%)', 
                         fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')
    plt.colorbar(im1, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    # Depth/Height map
    im2 = axes[1, 2].imshow(depth_colored_img)
    axes[1, 2].set_title('Depth/Height Map\nBrighter = Denser vegetation', 
                         fontsize=14, fontweight='bold')
    axes[1, 2].axis('off')
    plt.colorbar(im2, ax=axes[1, 2], fraction=0.046, pad=0.04)
    
    plt.suptitle(f'Synthetic Image Analysis - Image {img_num} (with α=0.5 overlay)', 
                 fontsize=16, fontweight='bold', y=0.99)
    plt.tight_layout()
    
    # Save if directory provided
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        output_path = os.path.join(save_dir, f'visualization_{img_num}.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved visualization to: {output_path}")
    
    plt.close()
    
    return seg_mask_img, overlay, depth_map, depth_colored_img


def visualize_multiple(gen_dir, num_samples=5, save_dir=None):
    """
    Visualize multiple synthetic images.
    
    Args:
        gen_dir: Directory containing generated images
        num_samples: Number of samples to visualize
        save_dir: Optional directory to save visualizations
    """
    # Find available images
    import glob
    jpg_files = sorted(glob.glob(os.path.join(gen_dir, '*.jpg')))
    
    if not jpg_files:
        print(f"No images found in {gen_dir}")
        return
    
    # Select samples to visualize
    num_samples = min(num_samples, len(jpg_files))
    step = len(jpg_files) // num_samples
    sample_indices = [i * step for i in range(num_samples)]
    
    print(f"Visualizing {num_samples} samples from {len(jpg_files)} generated images")
    
    for idx in sample_indices:
        img_file = jpg_files[idx]
        img_num = os.path.basename(img_file).replace('.jpg', '')
        
        visualize_sample(img_num, gen_dir, save_dir)
    
    print(f"\n{'='*60}")
    print(f"Visualization complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize synthetic images and their masks/depth maps')
    parser.add_argument('--gen_dir', type=str, 
                       default='/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/synthetic/generated',
                       help='Directory containing generated images')
    parser.add_argument('--save_dir', type=str,
                       default='/g/g90/islam11/simulations/im2bio/biomass_prediction/dataset/synthetic/visualizations',
                       help='Directory to save visualizations')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to visualize')
    parser.add_argument('--img_num', type=str, default=None,
                       help='Specific image number to visualize (e.g., 00000)')
    
    args = parser.parse_args()
    
    if args.img_num:
        # Visualize specific image
        visualize_sample(args.img_num, args.gen_dir, args.save_dir)
    else:
        # Visualize multiple samples
        visualize_multiple(args.gen_dir, args.num_samples, args.save_dir)

