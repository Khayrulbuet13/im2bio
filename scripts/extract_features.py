"""
Feature Extraction Script
Extracts SAM3 features from all training images and caches them to disk.
"""
import sys
from pathlib import Path
import argparse
import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parents[1]))

from Project import Project
from models import SAM3FeatureExtractor
from data.preprocessing import get_unique_images, group_targets_by_image


def extract_and_cache_features(
    train_csv_path,
    data_dir,
    cached_features_dir,
    output_subdir='multiscale_v1',
    device='cuda'
):
    """
    Extract SAM3 multi-scale features from all training images and cache them.
    
    Args:
        train_csv_path: Path to train.csv
        data_dir: Directory containing training images
        cached_features_dir: Base directory to save cached features
        output_subdir: Subdirectory name for this feature extraction run
        device: Device to use for feature extraction
    """
    # Initialize feature extractor
    print("Initializing SAM3 feature extractor...")
    extractor = SAM3FeatureExtractor(device=device)
    
    # Get unique images
    print("Loading image list...")
    unique_images = get_unique_images(train_csv_path)
    print(f"Found {len(unique_images)} unique images")
    
    # Create output directory with subfolder
    cached_features_dir = Path(cached_features_dir)
    output_dir = cached_features_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Extract features for each image
    print("Extracting multi-scale features...")
    feature_mapping = {}
    
    for image_id, image_path in tqdm(unique_images.items(), desc="Extracting features"):
        # Full path to image
        full_image_path = data_dir / image_path
        
        if not full_image_path.exists():
            print(f"Warning: Image not found: {full_image_path}")
            continue
        
        try:
            # Extract multi-scale features
            features = extractor.extract_features(str(full_image_path))
            
            # Save features to subfolder
            feature_file = output_dir / f"{image_id}.npy"
            np.save(feature_file, features)
            
            # Store mapping
            feature_mapping[image_id] = str(feature_file)
            
        except Exception as e:
            print(f"Error processing {image_id}: {e}")
            continue
    
    # Get feature shape for config
    sample_feature_shape = features.shape  # (4, 256) for multi-scale
    
    # Create config.json with extraction metadata
    config = {
        "feature_type": "multiscale_pyramid",
        "num_scales": int(sample_feature_shape[0]),
        "scale_factors": [4.0, 2.0, 1.0, 0.5],
        "feature_dim_per_scale": int(sample_feature_shape[1]),
        "total_shape": [int(d) for d in sample_feature_shape],
        "extraction_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sam3_model": "frozen_backbone",
        "pooling_method": "global_average_pool",
        "num_images_processed": len(feature_mapping),
        "output_subdir": output_subdir
    }
    
    config_file = output_dir / 'config.json'
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to {config_file}")
    
    # Save feature mapping
    mapping_df = pd.DataFrame([
        {'image_id': img_id, 'feature_path': feat_path}
        for img_id, feat_path in feature_mapping.items()
    ])
    mapping_file = output_dir / 'feature_mapping.csv'
    mapping_df.to_csv(mapping_file, index=False)
    print(f"Feature mapping saved to {mapping_file}")
    
    # Also create a combined metadata file with targets
    print("Creating combined metadata file...")
    targets_df = group_targets_by_image(train_csv_path)
    
    # Merge with feature paths
    combined_df = targets_df.merge(mapping_df, on='image_id', how='inner')
    combined_file = output_dir / 'train_features_metadata.csv'
    combined_df.to_csv(combined_file, index=False)
    print(f"Combined metadata saved to {combined_file}")
    
    print(f"\nFeature extraction complete!")
    print(f"  Total images processed: {len(feature_mapping)}")
    print(f"  Features saved to: {output_dir}")
    print(f"  Feature shape: {sample_feature_shape}")
    print(f"  Config: {config_file}")
    
    return feature_mapping


def main():
    parser = argparse.ArgumentParser(
        description="Extract SAM3 multi-scale features from training images"
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use for feature extraction'
    )
    parser.add_argument(
        '--output_subdir',
        type=str,
        default='multiscale_v1',
        help='Subdirectory name for saving features (default: multiscale_v1)'
    )
    args = parser.parse_args()
    
    # Initialize project
    project = Project()
    
    # Paths
    train_csv_path = project.data_dir / 'train.csv'
    cached_features_dir = project.cached_features_dir
    
    print(f"Train CSV: {train_csv_path}")
    print(f"Data directory: {project.data_dir}")
    print(f"Cached features base directory: {cached_features_dir}")
    print(f"Output subdirectory: {args.output_subdir}")
    print(f"Device: {args.device}")
    
    # Extract features
    extract_and_cache_features(
        train_csv_path=train_csv_path,
        data_dir=project.data_dir,
        cached_features_dir=cached_features_dir,
        output_subdir=args.output_subdir,
        device=args.device
    )


if __name__ == '__main__':
    main()

