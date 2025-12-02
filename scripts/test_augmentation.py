"""
Test script for data augmentation pipeline

This script:
1. Tests augmentation transforms on sample images
2. Visualizes augmented images
3. Tests BiomassImageDataset loading
4. Tests BiomassDataModuleV2 setup
"""
import sys
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import argparse

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from Project import Project
from data.transformation import (
    BiomassAugmentation,
    BiomassAugmentationV2,
    get_light_augmentation,
    get_medium_augmentation,
    get_heavy_augmentation,
    get_auto_augmentation
)
from data import BiomassImageDataset, BiomassDataModuleV2
from data.preprocessing import group_targets_by_image


def denormalize_image(tensor):
    """
    Denormalize image tensor from [-1, 1] to [0, 1] for visualization.
    
    Args:
        tensor: Image tensor with normalization mean=0.5, std=0.5
        
    Returns:
        Denormalized tensor in [0, 1] range
    """
    # Reverse normalization: x = x * std + mean
    tensor = tensor * 0.5 + 0.5
    return torch.clamp(tensor, 0, 1)


def test_transforms_on_image(image_path, output_dir='test_augmentations'):
    """
    Test different augmentation levels on a single image.
    
    Args:
        image_path: Path to test image
        output_dir: Directory to save visualization
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Testing Augmentation Transforms on: {image_path}")
    print(f"{'='*60}")
    
    # Load original image
    original_image = Image.open(image_path).convert('RGB')
    
    # Define augmentation levels to test
    augmentation_configs = {
        'Original': None,
        'Light': get_light_augmentation(image_size=1008)[0],
        'Medium': get_medium_augmentation(image_size=1008)[0],
        'Heavy': BiomassAugmentation(mode='train', image_size=1008, use_advanced=True),
        'Auto (TrivialAugment)': BiomassAugmentationV2(mode='train', image_size=1008),
    }
    
    # Generate multiple augmented versions
    num_samples = 4
    fig, axes = plt.subplots(
        len(augmentation_configs), num_samples + 1,
        figsize=(20, 4 * len(augmentation_configs))
    )
    
    for row_idx, (aug_name, transform) in enumerate(augmentation_configs.items()):
        print(f"\n{aug_name} Augmentation:")
        
        # Show original image in first column
        if len(augmentation_configs) == 1:
            ax = axes[0]
        else:
            ax = axes[row_idx, 0]
        
        ax.imshow(original_image)
        ax.set_title(f"{aug_name}\n(Original)", fontsize=10)
        ax.axis('off')
        
        # Generate and show augmented versions
        for col_idx in range(num_samples):
            if transform is None:
                # Show original
                img_to_show = original_image
            else:
                # Apply augmentation
                augmented = transform(original_image)
                
                # Convert tensor to numpy for visualization
                if isinstance(augmented, torch.Tensor):
                    # Denormalize from [-1, 1] to [0, 1]
                    augmented = denormalize_image(augmented)
                    img_to_show = augmented.permute(1, 2, 0).cpu().numpy()
                else:
                    img_to_show = np.array(augmented) / 255.0
            
            # Plot
            if len(augmentation_configs) == 1:
                ax = axes[col_idx + 1]
            else:
                ax = axes[row_idx, col_idx + 1]
            
            ax.imshow(img_to_show)
            ax.set_title(f"Sample {col_idx + 1}", fontsize=10)
            ax.axis('off')
        
        print(f"  ✓ Generated {num_samples} augmented samples")
    
    plt.tight_layout()
    output_path = output_dir / 'augmentation_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved visualization to: {output_path}")
    plt.close()


def test_dataset_loading(project, augmentation_level='heavy', num_samples=5):
    """
    Test BiomassImageDataset loading with augmentation.
    
    Args:
        project: Project instance
        augmentation_level: Augmentation level to test
        num_samples: Number of samples to load
    """
    print(f"\n{'='*60}")
    print(f"Testing BiomassImageDataset with {augmentation_level} augmentation")
    print(f"{'='*60}")
    
    # Create dataset - need to group targets by image first
    # train.csv has 5 rows per image, need to convert to wide format
    train_csv_path = project.data_dir / 'train.csv'
    train_df = group_targets_by_image(train_csv_path)
    
    dataset = BiomassImageDataset(
        metadata_df=train_df.head(num_samples),
        data_dir=project.data_dir,
        augmentation_level=augmentation_level,
        mode='train',
        image_size=1008,
        normalize_targets=False
    )
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Augmentation level: {augmentation_level}")
    
    # Load a few samples
    print(f"\nLoading {num_samples} samples...")
    for i in range(num_samples):
        image, targets = dataset[i]
        print(f"  Sample {i+1}: Image shape: {image.shape}, Targets shape: {targets.shape}")
        print(f"    Targets: {targets.numpy()}")
    
    print(f"\n✓ Dataset loading successful!")


def test_datamodule_setup(project, mode='image', augmentation_level='heavy'):
    """
    Test BiomassDataModuleV2 setup.
    
    Args:
        project: Project instance
        mode: 'cached' or 'image'
        augmentation_level: Augmentation level (for image mode)
    """
    print(f"\n{'='*60}")
    print(f"Testing BiomassDataModuleV2 in {mode} mode")
    print(f"{'='*60}")
    
    if mode == 'cached':
        # Test with cached features
        metadata_csv = project.cached_features_dir / 'multiscale_v1' / 'train_features_metadata.csv'
        if not metadata_csv.exists():
            print(f"⚠️  Cached features not found at: {metadata_csv}")
            print("   Run 'python scripts/extract_features.py' first to cache features")
            return
        
        datamodule = BiomassDataModuleV2(
            mode='cached',
            metadata_csv=metadata_csv,
            batch_size=8,
            val_size=0.2,
            num_workers=0,  # 0 for testing
        )
    
    elif mode == 'image':
        # Test with raw images
        datamodule = BiomassDataModuleV2(
            mode='image',
            csv_path=project.data_dir / 'train.csv',
            data_dir=project.data_dir,
            augmentation_level=augmentation_level,
            batch_size=8,
            val_size=0.2,
            num_workers=0,  # 0 for testing
        )
    
    else:
        raise ValueError(f"Invalid mode: {mode}")
    
    # Setup
    print("\nSetting up datamodule...")
    datamodule.setup()
    
    # Get dataloaders
    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Load one batch
    print("\nLoading one training batch...")
    batch = next(iter(train_loader))
    if len(batch) == 2:
        images, targets = batch
        print(f"  Images shape: {images.shape}")
        print(f"  Targets shape: {targets.shape}")
    
    print(f"\n✓ DataModule setup successful!")


def visualize_augmented_batch(project, augmentation_level='heavy', num_images=8):
    """
    Visualize a batch of augmented images.
    
    Args:
        project: Project instance
        augmentation_level: Augmentation level
        num_images: Number of images to visualize
    """
    print(f"\n{'='*60}")
    print(f"Visualizing augmented batch ({augmentation_level} augmentation)")
    print(f"{'='*60}")
    
    # Create datamodule
    datamodule = BiomassDataModuleV2(
        mode='image',
        csv_path=project.data_dir / 'train.csv',
        data_dir=project.data_dir,
        augmentation_level=augmentation_level,
        batch_size=num_images,
        val_size=0.2,
        num_workers=0,
    )
    
    datamodule.setup()
    train_loader = datamodule.train_dataloader()
    
    # Get one batch
    images, targets = next(iter(train_loader))
    
    # Visualize
    fig, axes = plt.subplots(2, num_images // 2, figsize=(20, 8))
    axes = axes.flatten()
    
    for idx in range(min(num_images, len(images))):
        img = denormalize_image(images[idx])
        img_np = img.permute(1, 2, 0).cpu().numpy()
        
        axes[idx].imshow(img_np)
        axes[idx].set_title(
            f"Dry_Total: {targets[idx][0]:.1f}g\n"
            f"GDM: {targets[idx][1]:.1f}g",
            fontsize=8
        )
        axes[idx].axis('off')
    
    plt.tight_layout()
    output_path = Path('test_augmentations') / f'batch_{augmentation_level}.png'
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved batch visualization to: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test data augmentation pipeline")
    parser.add_argument(
        '--test',
        type=str,
        default='all',
        choices=['all', 'transforms', 'dataset', 'datamodule', 'batch'],
        help='Which test to run'
    )
    parser.add_argument(
        '--augmentation',
        type=str,
        default='heavy',
        choices=['light', 'medium', 'heavy', 'auto'],
        help='Augmentation level'
    )
    parser.add_argument(
        '--image',
        type=str,
        default=None,
        help='Path to test image (for transforms test)'
    )
    
    args = parser.parse_args()
    
    # Initialize project
    project = Project()
    
    print("\n" + "="*60)
    print("Data Augmentation Test Suite")
    print("="*60)
    
    # Get a test image if not provided
    if args.image is None:
        train_df = group_targets_by_image(project.data_dir / 'train.csv')
        test_image_path = project.data_dir / train_df.iloc[0]['image_path']
    else:
        test_image_path = args.image
    
    # Run tests
    if args.test in ['all', 'transforms']:
        test_transforms_on_image(test_image_path)
    
    if args.test in ['all', 'dataset']:
        test_dataset_loading(project, augmentation_level=args.augmentation)
    
    if args.test in ['all', 'datamodule']:
        test_datamodule_setup(project, mode='image', augmentation_level=args.augmentation)
    
    if args.test in ['all', 'batch']:
        visualize_augmented_batch(project, augmentation_level=args.augmentation)
    
    print("\n" + "="*60)
    print("✓ All tests completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()

