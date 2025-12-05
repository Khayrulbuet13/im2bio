"""
Simple ResNet50-FPN Feature Visualization
Visualizes features from trained ResNet50-FPN checkpoint.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import torch
import torchvision.transforms as T

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from models.BiomassLightningModule import BiomassLightningModule


def load_trained_encoder(checkpoint_path, device='cuda'):
    """Load encoder from trained checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")
    
    # Load the full BiomassLightningModule from checkpoint
    model = BiomassLightningModule.load_from_checkpoint(checkpoint_path)
    model = model.to(device)
    model.eval()
    
    # Extract encoder
    encoder = model.encoder
    encoder.eval()
    
    print(f"✓ Loaded trained encoder from checkpoint")
    return encoder


def extract_features(encoder, image_path, device='cuda'):
    """Extract spatial features from an image."""
    # Image preprocessing
    transform = T.Compose([
        T.Resize((2000, 2000)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Extract features (no pooling, keep spatial info)
    with torch.no_grad():
        spatial_features = encoder.extract_spatial_features(image_tensor)
    
    # Convert to numpy
    spatial_features_np = {}
    for scale, features in spatial_features.items():
        spatial_features_np[scale] = features.squeeze(0).cpu().numpy()
    
    return spatial_features_np, image


def visualize_channel_grid(features, output_path, level):
    """Create 16x16 grid showing all 256 channels."""
    print(f"Creating channel grid for level {level}...")
    
    num_channels = features.shape[0]
    grid_size = 16
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(20, 20))
    stride_info = ["stride=4 (finest)", "stride=8", "stride=16", "stride=32 (coarsest)"][level]
    fig.suptitle(f"All {num_channels} Channels - Level {level} ({stride_info})", fontsize=16)
    
    for idx in range(num_channels):
        row = idx // grid_size
        col = idx % grid_size
        ax = axes[row, col]
        
        # Normalize channel for display
        channel = features[idx]
        vmin, vmax = np.percentile(channel, [1, 99])
        normalized = np.clip((channel - vmin) / (vmax - vmin + 1e-8), 0, 1)
        
        ax.imshow(normalized, cmap='viridis', interpolation='bilinear')
        ax.set_title(f"{idx}", fontsize=8)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved: {output_path}")


def visualize_top_channels(features, original_image, output_path, level, top_k=10):
    """Visualize top-K most activated channels overlaid on original image."""
    print(f"Creating top-{top_k} activations for level {level}...")
    
    # Calculate mean activation per channel
    num_channels = features.shape[0]
    mean_activations = np.array([features[i].mean() for i in range(num_channels)])
    top_k_indices = np.argsort(mean_activations)[-top_k:][::-1]
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    stride_info = ["stride=4 (finest)", "stride=8", "stride=16", "stride=32 (coarsest)"][level]
    fig.suptitle(f"Top-{top_k} Activated Channels - Level {level} ({stride_info})", fontsize=14)
    axes = axes.flatten()
    
    for idx, ch_idx in enumerate(top_k_indices):
        ax = axes[idx]
        
        # Get and normalize channel
        channel = features[ch_idx]
        vmin, vmax = np.percentile(channel, [1, 99])
        normalized = np.clip((channel - vmin) / (vmax - vmin + 1e-8), 0, 1)
        
        # Resize to 1000x1000 for overlay
        from scipy.ndimage import zoom
        H, W = channel.shape
        zoom_factor = 1000 / H
        resized_channel = zoom(normalized, zoom_factor, order=1)
        
        # Create colored heatmap
        cmap = cm.get_cmap('jet')
        colored_heatmap = cmap(resized_channel)[:, :, :3]
        colored_heatmap = (colored_heatmap * 255).astype(np.uint8)
        
        # Blend with original image
        img_array = np.array(original_image.resize((1000, 1000)))
        blended = (0.5 * img_array + 0.5 * colored_heatmap).astype(np.uint8)
        
        ax.imshow(blended)
        ax.set_title(f"Ch {ch_idx} (mean={mean_activations[ch_idx]:.3f})", fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved: {output_path}")


def visualize_statistics(all_features, output_path):
    """Create statistical summary across all levels."""
    print("Creating statistical summary...")
    
    levels = sorted(all_features.keys())
    num_channels = 256
    
    # Collect statistics
    mean_activations = np.zeros((len(levels), num_channels))
    for level_idx, level in enumerate(levels):
        features = all_features[level]
        for ch_idx in range(num_channels):
            mean_activations[level_idx, ch_idx] = features[ch_idx].mean()
    
    # Create figure
    fig = plt.figure(figsize=(20, 10))
    stride_names = {0: "stride=4", 1: "stride=8", 2: "stride=16", 3: "stride=32"}
    
    # 1. Heatmap of mean activations
    ax1 = plt.subplot(2, 2, 1)
    im1 = ax1.imshow(mean_activations, aspect='auto', cmap='viridis', interpolation='nearest')
    ax1.set_title('Mean Activation per Channel Across Levels', fontsize=14)
    ax1.set_xlabel('Channel Index')
    ax1.set_ylabel('Level')
    ax1.set_yticks(range(len(levels)))
    ax1.set_yticklabels([f'L{l} ({stride_names[l]})' for l in levels])
    plt.colorbar(im1, ax=ax1, label='Mean Activation')
    
    # 2. Distribution histogram
    ax2 = plt.subplot(2, 2, 2)
    for level_idx, level in enumerate(levels):
        ax2.hist(mean_activations[level_idx], bins=30, alpha=0.6, 
                label=f'Level {level} ({stride_names[level]})')
    ax2.set_xlabel('Mean Activation')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Mean Activations', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot with scatter
    ax3 = plt.subplot(2, 2, 3)
    box_data = [mean_activations[i] for i in range(len(levels))]
    bp = ax3.boxplot(box_data, labels=[f'L{l}' for l in levels], patch_artist=True)
    
    # Style box plot
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.6)
    
    # Add scatter points
    for i, data in enumerate(box_data):
        x = np.random.normal(i + 1, 0.04, size=len(data))
        ax3.scatter(x, data, alpha=0.3, s=10, color='navy')
    
    ax3.set_xlabel('Level')
    ax3.set_ylabel('Mean Activation')
    ax3.set_title('Channel Activations by Level', fontsize=12)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Top 20 channels per level
    ax4 = plt.subplot(2, 2, 4)
    width = 0.2
    x = np.arange(20)
    for level_idx, level in enumerate(levels):
        top_20_idx = np.argsort(mean_activations[level_idx])[-20:]
        top_20_vals = mean_activations[level_idx][top_20_idx]
        ax4.bar(x + level_idx * width, top_20_vals, width, 
               label=f'Level {level} ({stride_names[level]})', alpha=0.8)
    
    ax4.set_xlabel('Top 20 Channels (ranked)')
    ax4.set_ylabel('Mean Activation')
    ax4.set_title('Top 20 Most Activated Channels per Level', fontsize=12)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize ResNet50-FPN features from trained model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.ckpt)')
    parser.add_argument('--image', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output_dir', type=str, default='feature_visualizations',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Setup paths
    checkpoint_path = Path(args.checkpoint)
    image_path = Path(args.image)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Create output directory
    image_id = image_path.stem
    output_dir = Path(args.output_dir) / image_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"ResNet50-FPN Feature Visualization")
    print(f"{'='*60}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Image: {image_path}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")
    
    # Load trained encoder
    device = args.device if torch.cuda.is_available() else 'cpu'
    encoder = load_trained_encoder(checkpoint_path, device)
    
    # Extract features
    print("\nExtracting features...")
    spatial_features, original_image = extract_features(encoder, image_path, device)
    
    # Print feature info
    print(f"\nFeature shapes:")
    for level in sorted(spatial_features.keys()):
        H, W = spatial_features[level].shape[1:]
        print(f"  Level {level}: (256, {H}, {W})")
    
    # Save original image
    original_image.save(output_dir / 'original.jpg')
    print(f"\n✓ Saved original image")
    
    # Create visualizations
    print(f"\n{'='*60}")
    print("Creating visualizations...")
    print(f"{'='*60}\n")
    
    # 1. Channel grids for each level
    for level in sorted(spatial_features.keys()):
        output_path = output_dir / f"level_{level}_grid.png"
        visualize_channel_grid(spatial_features[level], output_path, level)
    
    # 2. Top-10 activated channels for each level
    for level in sorted(spatial_features.keys()):
        output_path = output_dir / f"level_{level}_top10.png"
        visualize_top_channels(spatial_features[level], original_image, output_path, level, top_k=10)
    
    # 3. Statistical summary
    output_path = output_dir / "statistics.png"
    visualize_statistics(spatial_features, output_path)
    
    print(f"\n{'='*60}")
    print("✓ Visualization complete!")
    print(f"{'='*60}")
    print(f"\nResults saved to: {output_dir}")
    print(f"  - original.jpg")
    print(f"  - level_{{0,1,2,3}}_grid.png (16x16 grid of all channels)")
    print(f"  - level_{{0,1,2,3}}_top10.png (top 10 activated channels)")
    print(f"  - statistics.png (summary statistics)")
    print()


if __name__ == '__main__':
    main()
