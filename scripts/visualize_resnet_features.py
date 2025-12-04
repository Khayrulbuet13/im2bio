"""
ResNet50-FPN Feature Visualization Script
Visualizes individual channels and multi-scale features extracted by ResNet50-FPN encoder.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from tqdm import tqdm
import torch
import torchvision.transforms as T

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from models.resnet50_fpn_encoder import ResNet50FPNEncoder


class ResNet50FeatureExtractor:
    """Wrapper for extracting ResNet50-FPN features from images."""
    
    def __init__(self, device='cuda'):
        """
        Initialize ResNet50-FPN encoder.
        
        Args:
            device: Device to run model on ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        print(f"Initializing ResNet50-FPN encoder on {self.device}...")
        
        # Load ResNet50-FPN encoder
        self.encoder = ResNet50FPNEncoder(
            pretrained=True,
            trainable=False,  # Frozen for feature extraction
            fpn_out_channels=256,
            device=self.device
        )
        self.encoder.eval()
        
        # Image preprocessing
        self.transform = T.Compose([
            T.Resize((1000, 1000)),  # Standard size for this competition
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_spatial_features(self, image_path):
        """
        Extract spatial features from an image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Dictionary mapping scale (0-3) to numpy array of shape (256, H, W)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            spatial_features = self.encoder.extract_spatial_features(image_tensor)
        
        # Convert to numpy (remove batch dimension)
        spatial_features_np = {}
        for scale, features in spatial_features.items():
            # features: (1, 256, H, W) -> (256, H, W)
            spatial_features_np[scale] = features.squeeze(0).cpu().numpy()
        
        return spatial_features_np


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


def create_individual_channel_heatmaps(spatial_features, output_dir, level, colormap='viridis'):
    """
    Create individual heatmap for each channel at a given level.
    
    Args:
        spatial_features: numpy array of shape (256, H, W)
        output_dir: Path to save directory
        level: Level index (0-3)
        colormap: Matplotlib colormap name
    """
    level_dir = output_dir / f"level_{level}"
    level_dir.mkdir(parents=True, exist_ok=True)
    
    num_channels = spatial_features.shape[0]
    cmap = cm.get_cmap(colormap)
    
    print(f"  Creating {num_channels} individual channel heatmaps for level {level}...")
    
    for ch_idx in tqdm(range(num_channels), desc=f"Level {level} channels"):
        channel = spatial_features[ch_idx]
        normalized = normalize_channel(channel)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(6, 6))
        im = ax.imshow(normalized, cmap=cmap, interpolation='bilinear')
        ax.set_title(f"Level {level} - Channel {ch_idx}")
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Save
        plt.savefig(level_dir / f"channel_{ch_idx:03d}.png", dpi=100, bbox_inches='tight')
        plt.close(fig)


def create_channel_grid(spatial_features, output_path, level, grid_size=16, colormap='viridis'):
    """
    Create grid showing all 256 channels in one image.
    
    Args:
        spatial_features: numpy array of shape (256, H, W)
        output_path: Path to save the grid image
        level: Level index (0-3)
        grid_size: Number of channels per row/col (16x16 = 256)
        colormap: Matplotlib colormap name
    """
    num_channels = spatial_features.shape[0]
    cmap = cm.get_cmap(colormap)
    
    print(f"  Creating channel grid for level {level}...")
    
    # Create figure with subplots
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(20, 20))
    stride_info = ["stride=4 (finest)", "stride=8", "stride=16", "stride=32 (coarsest)"][level]
    fig.suptitle(f"All {num_channels} Channels - Level {level} ({stride_info})", fontsize=16, y=0.995)
    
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
    Show how a single channel looks across all 4 levels.
    
    Args:
        all_spatial_features: Dict mapping level (0-3) -> (256, H, W)
        output_dir: Path to save directory
        channel_idx: Which channel to visualize
        colormap: Matplotlib colormap name
    """
    levels = sorted(all_spatial_features.keys())
    num_levels = len(levels)
    cmap = cm.get_cmap(colormap)
    
    fig, axes = plt.subplots(1, num_levels, figsize=(5 * num_levels, 5))
    fig.suptitle(f"Channel {channel_idx} Across Multiple Levels", fontsize=14)
    
    stride_names = {0: "stride=4", 1: "stride=8", 2: "stride=16", 3: "stride=32"}
    
    for idx, level in enumerate(levels):
        ax = axes[idx]
        channel = all_spatial_features[level][channel_idx]
        normalized = normalize_channel(channel)
        
        im = ax.imshow(normalized, cmap=cmap, interpolation='bilinear')
        H, W = channel.shape
        ax.set_title(f"Level {level} ({stride_names[level]})\n{H}×{W}")
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(output_dir / f"channel_{channel_idx:03d}_multiscale.png", dpi=150, bbox_inches='tight')
    plt.close(fig)


def create_top_k_activations(spatial_features, original_image, output_path, level, top_k=10, colormap='jet'):
    """
    Overlay top-K most activated channels on the original image.
    
    Args:
        spatial_features: numpy array of shape (256, H, W)
        original_image: PIL Image (preprocessed to 1000x1000)
        output_path: Path to save the visualization
        level: Level index (0-3)
        top_k: Number of top channels to show
        colormap: Matplotlib colormap name
    """
    print(f"  Creating top-{top_k} activations for level {level}...")
    
    # Calculate mean activation for each channel
    num_channels = spatial_features.shape[0]
    mean_activations = np.array([spatial_features[i].mean() for i in range(num_channels)])
    
    # Get top-K channels
    top_k_indices = np.argsort(mean_activations)[-top_k:][::-1]
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    stride_info = ["stride=4 (finest)", "stride=8", "stride=16", "stride=32 (coarsest)"][level]
    fig.suptitle(f"Top-{top_k} Activated Channels - Level {level} ({stride_info})", fontsize=14)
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
        zoom_factor = 1000 / H
        resized_channel = zoom(normalized, zoom_factor, order=1)
        
        # Resize original image to numpy array
        img_array = np.array(original_image.resize((1000, 1000)))
        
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
    Create statistical summary plots for all levels and channels.
    
    Args:
        all_spatial_features: Dict mapping level (0-3) -> (256, H, W)
        output_path: Path to save the summary
    """
    print("  Creating statistical summary...")
    
    levels = sorted(all_spatial_features.keys())
    num_channels = 256
    
    # Collect statistics
    mean_activations = np.zeros((len(levels), num_channels))
    std_activations = np.zeros((len(levels), num_channels))
    
    for level_idx, level in enumerate(levels):
        features = all_spatial_features[level]
        for ch_idx in range(num_channels):
            channel = features[ch_idx]
            mean_activations[level_idx, ch_idx] = channel.mean()
            std_activations[level_idx, ch_idx] = channel.std()
    
    # Print statistics for verification
    print("\n  Level statistics (for verification):")
    stride_names = {0: "stride=4", 1: "stride=8", 2: "stride=16", 3: "stride=32"}
    for level_idx, level in enumerate(levels):
        H, W = all_spatial_features[level].shape[1:]
        mean_of_means = mean_activations[level_idx].mean()
        std_of_means = mean_activations[level_idx].std()
        print(f"    Level {level} ({stride_names[level]}, {H}×{W}): mean={mean_of_means:.4f}, std={std_of_means:.4f}")
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. Mean activation heatmap (levels × channels)
    ax1 = fig.add_subplot(gs[0, :])
    im1 = ax1.imshow(mean_activations, aspect='auto', cmap='viridis', interpolation='nearest')
    ax1.set_title('Mean Activation per Channel Across Levels (ResNet50-FPN)', fontsize=14)
    ax1.set_xlabel('Channel Index')
    ax1.set_ylabel('Level')
    ax1.set_yticks(range(len(levels)))
    ax1.set_yticklabels([f'L{l} ({stride_names[l]})' for l in levels])
    plt.colorbar(im1, ax=ax1, label='Mean Activation')
    
    # 2. Distribution of mean activations per level
    ax2 = fig.add_subplot(gs[1, 0])
    for level_idx, level in enumerate(levels):
        ax2.hist(mean_activations[level_idx], bins=30, alpha=0.6, 
                label=f'Level {level} ({stride_names[level]})')
    ax2.set_xlabel('Mean Activation Value')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Mean Activations', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot of activations per level (with side scatter)
    ax3 = fig.add_subplot(gs[1, 1])
    box_data = [mean_activations[i] for i in range(len(levels))]
    bp = ax3.boxplot(box_data, labels=[f'L{l}' for l in levels], patch_artist=True)
    
    # Style box plot with side scatter
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.6)
    
    # Add scatter points
    for i, data in enumerate(box_data):
        y = data
        x = np.random.normal(i + 1, 0.04, size=len(y))
        ax3.scatter(x, y, alpha=0.3, s=10, color='navy')
    
    ax3.set_xlabel('Level (lower = finer resolution)')
    ax3.set_ylabel('Mean Activation')
    ax3.set_title('Channel Activations by Level (Box Plot with Scatter)', fontsize=12)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add annotation to clarify resolution and variance
    resolution_text = '\n'.join([f'L{l} ({stride_names[l]}): {all_spatial_features[l].shape[1]}×{all_spatial_features[l].shape[2]} (σ={mean_activations[i].std():.3f})'
                                  for i, l in enumerate(levels)])
    ax3.text(1.02, 0.5, f'Resolution (std):\n{resolution_text}\n\nNote: Coarser levels\n(higher stride) show\nmore variance - they\ncapture high-level\nsemantic features.',
             transform=ax3.transAxes, fontsize=9, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    # 4. Standard deviation heatmap
    ax4 = fig.add_subplot(gs[2, 0])
    im4 = ax4.imshow(std_activations, aspect='auto', cmap='plasma', interpolation='nearest')
    ax4.set_title('Standard Deviation per Channel Across Levels', fontsize=14)
    ax4.set_xlabel('Channel Index')
    ax4.set_ylabel('Level')
    ax4.set_yticks(range(len(levels)))
    ax4.set_yticklabels([f'L{l} ({stride_names[l]})' for l in levels])
    plt.colorbar(im4, ax=ax4, label='Std Dev')
    
    # 5. Top 20 most activated channels per level
    ax5 = fig.add_subplot(gs[2, 1])
    width = 0.2
    x = np.arange(20)
    for level_idx, level in enumerate(levels):
        top_20_idx = np.argsort(mean_activations[level_idx])[-20:]
        top_20_vals = mean_activations[level_idx][top_20_idx]
        ax5.bar(x + level_idx * width, top_20_vals, width, 
               label=f'Level {level} ({stride_names[level]})', alpha=0.8)
    
    ax5.set_xlabel('Top 20 Channels (ranked)')
    ax5.set_ylabel('Mean Activation')
    ax5.set_title('Top 20 Most Activated Channels per Level', fontsize=12)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Visualize ResNet50-FPN encoder features')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output_dir', type=str, default='resnet_feature_visualizations',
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
    
    print(f"Visualizing ResNet50-FPN features for: {image_id}")
    print(f"Output directory: {output_dir}")
    print(f"Visualization types: {', '.join(vis_types)}")
    
    # Load ResNet50-FPN encoder
    print("\nLoading ResNet50-FPN encoder...")
    extractor = ResNet50FeatureExtractor(device=args.device)
    
    # Load and save original image
    print("Loading original image...")
    original_image = Image.open(image_path).convert('RGB')
    original_image.save(output_dir / 'original.jpg')
    
    # Extract spatial features
    print("\nExtracting spatial features...")
    spatial_features = extractor.extract_spatial_features(str(image_path))
    
    # Get all levels (should be 0, 1, 2, 3)
    levels = sorted(spatial_features.keys())
    print(f"Found {len(levels)} levels: {levels}")
    stride_names = {0: "stride=4", 1: "stride=8", 2: "stride=16", 3: "stride=32"}
    for level in levels:
        H, W = spatial_features[level].shape[1:]
        print(f"  Level {level} ({stride_names[level]}): {spatial_features[level].shape} = (256, {H}, {W})")
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # Grid view for each level
    if 'grid' in vis_types:
        print("\n[1/5] Creating channel grids...")
        for level in levels:
            output_path = output_dir / f"level_{level}_grid.png"
            create_channel_grid(spatial_features[level], output_path, level,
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
        for level in levels:
            output_path = output_dir / f"level_{level}_top_activations.png"
            create_top_k_activations(spatial_features[level], original_image,
                                    output_path, level, top_k=args.top_k,
                                    colormap='jet')
    
    # Individual channel heatmaps
    if 'individual' in vis_types:
        print("\n[4/5] Creating individual channel heatmaps...")
        for level in levels:
            create_individual_channel_heatmaps(spatial_features[level], output_dir,
                                              level, colormap=args.colormap)
    
    # Statistical summary
    if 'stats' in vis_types:
        print("\n[5/5] Creating statistical summary...")
        output_path = output_dir / "statistics.png"
        create_statistical_summary(spatial_features, output_path)
    
    print(f"\n✓ Visualization complete! Results saved to: {output_dir}")
    print(f"\nSummary:")
    print(f"  - Original image: original.jpg")
    if 'grid' in vis_types:
        print(f"  - Channel grids: level_{{0,1,2,3}}_grid.png")
    if 'multiscale' in vis_types:
        print(f"  - Multi-scale comparisons: channel_XXX_multiscale.png ({args.multiscale_samples} samples)")
    if 'topk' in vis_types:
        print(f"  - Top-{args.top_k} activations: level_{{0,1,2,3}}_top_activations.png")
    if 'individual' in vis_types:
        print(f"  - Individual channels: level_{{0,1,2,3}}/channel_XXX.png (256 per level)")
    if 'stats' in vis_types:
        print(f"  - Statistics: statistics.png")


if __name__ == '__main__':
    main()

