"""
SAM3 Feature Visualization Script
Visualizes individual channels and multi-scale features extracted by SAM3 encoder.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from tqdm import tqdm
import shutil

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from models.sam3_encoder import SAM3FeatureExtractor


def normalize_channel(channel, percentile_clip=True):
    """
    Normalize a single channel for visualization.
    
    Args:
        channel: 2D numpy array (H, W)
        percentile_clip: If True, clip to 1st-99th percentile
        
    Returns:
        Normalized channel in [0, 1]
    """
    if percentile_clip:
        vmin = np.percentile(channel, 1)
        vmax = np.percentile(channel, 99)
    else:
        vmin = channel.min()
        vmax = channel.max()
    
    # Normalize
    eps = 1e-8
    normalized = (channel - vmin) / (vmax - vmin + eps)
    normalized = np.clip(normalized, 0, 1)
    
    return normalized


def create_individual_channel_heatmaps(spatial_features, output_dir, scale, colormap='viridis'):
    """
    Create individual heatmap for each channel at a given scale.
    
    Args:
        spatial_features: numpy array of shape (256, H, W)
        output_dir: Path to save directory
        scale: Scale name (e.g., 4.0, 2.0, etc.)
        colormap: Matplotlib colormap name
    """
    scale_dir = output_dir / f"scale_{scale}"
    scale_dir.mkdir(parents=True, exist_ok=True)
    
    num_channels = spatial_features.shape[0]
    cmap = cm.get_cmap(colormap)
    
    print(f"  Creating {num_channels} individual channel heatmaps for scale {scale}...")
    
    for ch_idx in tqdm(range(num_channels), desc=f"Scale {scale} channels"):
        channel = spatial_features[ch_idx]
        normalized = normalize_channel(channel)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(normalized, cmap=cmap, interpolation='bilinear')
        ax.set_title(f"Scale {scale} - Channel {ch_idx}")
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Save
        plt.savefig(scale_dir / f"channel_{ch_idx:03d}.png", dpi=100, bbox_inches='tight')
        plt.close(fig)


def create_channel_grid(spatial_features, output_path, scale, grid_size=16, colormap='viridis'):
    """
    Create grid showing all 256 channels in one image.
    
    Args:
        spatial_features: numpy array of shape (256, H, W)
        output_path: Path to save the grid image
        scale: Scale name
        grid_size: Number of channels per row/col (16x16 = 256)
        colormap: Matplotlib colormap name
    """
    num_channels = spatial_features.shape[0]
    cmap = cm.get_cmap(colormap)
    
    print(f"  Creating channel grid for scale {scale}...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(20, 20))
    fig.suptitle(f"All {num_channels} Channels - Scale {scale}", fontsize=16, y=0.995)
    
    for idx in range(num_channels):
        row = idx // grid_size
        col = idx % grid_size
        ax = axes[row, col]
        
        channel = spatial_features[idx]
        normalized = normalize_channel(channel)
        
        ax.imshow(normalized, cmap=cmap, interpolation='bilinear')
        ax.set_title(f"{idx}", fontsize=8)
        ax.axis('off')
    
    # Hide any extra subplots (if num_channels < grid_size^2)
    for idx in range(num_channels, grid_size * grid_size):
        row = idx // grid_size
        col = idx % grid_size
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def create_multiscale_comparison(all_spatial_features, output_dir, channel_idx, colormap='viridis'):
    """
    Show how a single channel looks across all available scales.
    
    Args:
        all_spatial_features: Dict mapping scale -> (256, H, W)
        output_dir: Path to save directory
        channel_idx: Which channel to visualize
        colormap: Matplotlib colormap name
    """
    scales = sorted(all_spatial_features.keys(), reverse=True)
    num_scales = len(scales)
    cmap = cm.get_cmap(colormap)
    
    fig, axes = plt.subplots(1, num_scales, figsize=(5 * num_scales, 5))
    if num_scales == 1:
        axes = [axes]  # Make it iterable
    fig.suptitle(f"Channel {channel_idx} Across Multiple Scales", fontsize=14)
    
    for idx, scale in enumerate(scales):
        ax = axes[idx]
        channel = all_spatial_features[scale][channel_idx]
        normalized = normalize_channel(channel)
        
        im = ax.imshow(normalized, cmap=cmap, interpolation='bilinear')
        H, W = channel.shape
        ax.set_title(f"Scale {scale}\n({H}×{W})")
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(output_dir / f"channel_{channel_idx:03d}_multiscale.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


def create_top_k_activations(spatial_features, original_image, output_path, scale, top_k=10, colormap='jet'):
    """
    Overlay top-K most activated channels on the original image.
    
    Args:
        spatial_features: numpy array of shape (256, H, W)
        original_image: PIL Image (preprocessed to 1008x1008)
        output_path: Path to save the visualization
        scale: Scale name
        top_k: Number of top channels to show
        colormap: Matplotlib colormap name
    """
    print(f"  Creating top-{top_k} activations for scale {scale}...")
    
    # Calculate mean activation for each channel
    num_channels = spatial_features.shape[0]
    mean_activations = np.array([spatial_features[i].mean() for i in range(num_channels)])
    
    # Get top-K channels
    top_k_indices = np.argsort(mean_activations)[-top_k:][::-1]
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f"Top-{top_k} Activated Channels - Scale {scale}", fontsize=14)
    axes = axes.flatten()
    
    cmap = cm.get_cmap(colormap)
    
    for idx, ch_idx in enumerate(top_k_indices):
        ax = axes[idx]
        
        # Get channel and normalize
        channel = spatial_features[ch_idx]
        normalized = normalize_channel(channel)
        
        # Resize to match original image size for overlay
        from scipy.ndimage import zoom
        H, W = channel.shape
        zoom_factor = 1008 / H
        resized_channel = zoom(normalized, zoom_factor, order=1)
        
        # Resize original image to numpy array
        img_array = np.array(original_image.resize((1008, 1008)))
        
        # Create colored heatmap
        colored_heatmap = cmap(resized_channel)[:, :, :3]  # RGB only
        colored_heatmap = (colored_heatmap * 255).astype(np.uint8)
        
        # Blend with original image
        alpha = 0.5
        blended = (alpha * img_array + (1 - alpha) * colored_heatmap).astype(np.uint8)
        
        ax.imshow(blended)
        ax.set_title(f"Ch {ch_idx} (μ={mean_activations[ch_idx]:.3f})", fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def create_statistical_summary(all_spatial_features, output_path):
    """
    Create statistical summary plots for all scales and channels.
    
    Args:
        all_spatial_features: Dict mapping scale -> (256, H, W)
        output_path: Path to save the summary
    """
    print("  Creating statistical summary...")
    
    scales = sorted(all_spatial_features.keys(), reverse=True)
    num_channels = 256
    
    # Collect statistics
    mean_activations = np.zeros((len(scales), num_channels))
    std_activations = np.zeros((len(scales), num_channels))
    
    for scale_idx, scale in enumerate(scales):
        features = all_spatial_features[scale]
        for ch_idx in range(num_channels):
            channel = features[ch_idx]
            mean_activations[scale_idx, ch_idx] = channel.mean()
            std_activations[scale_idx, ch_idx] = channel.std()
    
    # Print statistics for verification
    print("\n  Scale statistics (for verification):")
    for scale_idx, scale in enumerate(scales):
        H, W = all_spatial_features[scale].shape[1:]
        mean_of_means = mean_activations[scale_idx].mean()
        std_of_means = mean_activations[scale_idx].std()
        print(f"    Scale {scale} ({H}×{W}): mean={mean_of_means:.4f}, std={std_of_means:.4f}")
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Mean activation heatmap (scales × channels)
    ax1 = fig.add_subplot(gs[0, :])
    im1 = ax1.imshow(mean_activations, aspect='auto', cmap='viridis', interpolation='nearest')
    ax1.set_title('Mean Activation per Channel Across Scales', fontsize=14)
    ax1.set_xlabel('Channel Index')
    ax1.set_ylabel('Scale')
    ax1.set_yticks(range(len(scales)))
    ax1.set_yticklabels([f'{s}' for s in scales])
    plt.colorbar(im1, ax=ax1, label='Mean Activation')
    
    # 2. Distribution of mean activations per scale
    ax2 = fig.add_subplot(gs[1, 0])
    for scale_idx, scale in enumerate(scales):
        ax2.hist(mean_activations[scale_idx], bins=30, alpha=0.6, label=f'Scale {scale}')
    ax2.set_xlabel('Mean Activation Value')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Mean Activations', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot of activations per scale
    ax3 = fig.add_subplot(gs[1, 1])
    box_data = [mean_activations[i] for i in range(len(scales))]
    bp = ax3.boxplot(box_data, labels=[f'{s}' for s in scales], patch_artist=True)
    
    # Style box plot with side scatter
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.6)
    
    # Add scatter points
    for i, data in enumerate(box_data):
        y = data
        x = np.random.normal(i + 1, 0.04, size=len(y))
        ax3.scatter(x, y, alpha=0.3, s=10, color='navy')
    
    ax3.set_xlabel('Scale (higher = finer resolution)')
    ax3.set_ylabel('Mean Activation')
    ax3.set_title('Channel Activations by Scale (Box Plot with Scatter)', fontsize=12)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add annotation to clarify resolution and variance
    resolution_text = '\n'.join([f'{s}: {all_spatial_features[s].shape[1]}×{all_spatial_features[s].shape[2]} (σ={mean_activations[i].std():.3f})' 
                                  for i, s in enumerate(scales)])
    ax3.text(1.02, 0.5, f'Resolution (std):\n{resolution_text}\n\nNote: Coarser scales\n(lower numbers) show\nmore variance - they\ncapture high-level\nsemantic features.', 
             transform=ax3.transAxes, fontsize=9, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 4. Standard deviation heatmap
    ax4 = fig.add_subplot(gs[2, 0])
    im4 = ax4.imshow(std_activations, aspect='auto', cmap='plasma', interpolation='nearest')
    ax4.set_title('Standard Deviation per Channel Across Scales', fontsize=14)
    ax4.set_xlabel('Channel Index')
    ax4.set_ylabel('Scale')
    ax4.set_yticks(range(len(scales)))
    ax4.set_yticklabels([f'{s}' for s in scales])
    plt.colorbar(im4, ax=ax4, label='Std Dev')
    
    # 5. Top 20 most activated channels per scale
    ax5 = fig.add_subplot(gs[2, 1])
    width = 0.2
    x = np.arange(20)
    for scale_idx, scale in enumerate(scales):
        top_20_idx = np.argsort(mean_activations[scale_idx])[-20:]
        top_20_vals = mean_activations[scale_idx][top_20_idx]
        ax5.bar(x + scale_idx * width, top_20_vals, width, label=f'Scale {scale}', alpha=0.8)
    
    ax5.set_xlabel('Top 20 Channels (ranked)')
    ax5.set_ylabel('Mean Activation')
    ax5.set_title('Top 20 Most Activated Channels per Scale', fontsize=12)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Visualize SAM3 encoder features')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output_dir', type=str, default='feature_visualizations',
                        help='Output directory for visualizations')
    parser.add_argument('--vis_types', type=str, default='all',
                        help='Visualization types: all, grid, multiscale, topk, individual, stats (comma-separated)')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of top activated channels to visualize')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--colormap', type=str, default='viridis',
                        help='Matplotlib colormap to use')
    parser.add_argument('--multiscale_samples', type=int, default=10,
                        help='Number of sample channels for multiscale comparison')
    
    args = parser.parse_args()
    
    # Parse visualization types
    if args.vis_types == 'all':
        vis_types = {'grid', 'multiscale', 'topk', 'individual', 'stats'}
    else:
        vis_types = set(args.vis_types.split(','))
    
    # Setup paths
    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image_id = image_path.stem
    output_dir = Path(args.output_dir) / image_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Visualizing features for: {image_id}")
    print(f"Output directory: {output_dir}")
    print(f"Visualization types: {', '.join(vis_types)}")
    
    # Load SAM3 encoder
    print("\nLoading SAM3 encoder...")
    extractor = SAM3FeatureExtractor(device=args.device)
    
    # Load and save original image
    print("Loading original image...")
    original_image = Image.open(image_path).convert('RGB')
    original_image.save(output_dir / 'original.jpg')
    
    # Extract spatial features
    print("\nExtracting spatial features...")
    spatial_features = extractor.extract_spatial_features(str(image_path))
    
    # Get actual scales returned (may be 3 or 4 depending on SAM3 config)
    scales = sorted(spatial_features.keys(), reverse=True)
    print(f"Found {len(scales)} scales: {scales}")
    for scale in scales:
        H, W = spatial_features[scale].shape[1:]
        print(f"  Scale {scale}: {spatial_features[scale].shape} = (256, {H}, {W})")
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # Grid view for each scale
    if 'grid' in vis_types:
        print("\n[1/5] Creating channel grids...")
        for scale in scales:
            output_path = output_dir / f"scale_{scale}_grid.png"
            create_channel_grid(spatial_features[scale], output_path, scale, 
                              colormap=args.colormap)
    
    # Multi-scale comparison for sample channels
    if 'multiscale' in vis_types:
        print(f"\n[2/5] Creating multi-scale comparisons for {args.multiscale_samples} sample channels...")
        # Sample channels evenly
        sample_indices = np.linspace(0, 255, args.multiscale_samples, dtype=int)
        for ch_idx in tqdm(sample_indices, desc="Multi-scale"):
            create_multiscale_comparison(spatial_features, output_dir, ch_idx,
                                        colormap=args.colormap)
    
    # Top-K activations
    if 'topk' in vis_types:
        print(f"\n[3/5] Creating top-{args.top_k} activation overlays...")
        for scale in scales:
            output_path = output_dir / f"scale_{scale}_top_activations.png"
            create_top_k_activations(spatial_features[scale], original_image,
                                    output_path, scale, top_k=args.top_k,
                                    colormap='jet')
    
    # Individual channel heatmaps
    if 'individual' in vis_types:
        print("\n[4/5] Creating individual channel heatmaps...")
        for scale in scales:
            create_individual_channel_heatmaps(spatial_features[scale], output_dir,
                                              scale, colormap=args.colormap)
    
    # Statistical summary
    if 'stats' in vis_types:
        print("\n[5/5] Creating statistical summary...")
        output_path = output_dir / "statistics.png"
        create_statistical_summary(spatial_features, output_path)
    
    print(f"\n✓ Visualization complete! Results saved to: {output_dir}")
    print(f"\nSummary:")
    print(f"  - Original image: original.jpg")
    if 'grid' in vis_types:
        print(f"  - Channel grids: scale_{{4.0,2.0,1.0,0.5}}_grid.png")
    if 'multiscale' in vis_types:
        print(f"  - Multi-scale comparisons: channel_XXX_multiscale.png ({args.multiscale_samples} samples)")
    if 'topk' in vis_types:
        print(f"  - Top-{args.top_k} activations: scale_{{4.0,2.0,1.0,0.5}}_top_activations.png")
    if 'individual' in vis_types:
        print(f"  - Individual channels: scale_{{4.0,2.0,1.0,0.5}}/channel_XXX.png (256 per scale)")
    if 'stats' in vis_types:
        print(f"  - Statistics: statistics.png")


if __name__ == '__main__':
    main()

