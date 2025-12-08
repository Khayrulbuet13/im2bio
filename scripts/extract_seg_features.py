"""
Feature Extraction Script for Phase 2

Extract 9 features from images using trained segmentation model:
1. Pixel percentages (4 values): Histogram of predicted classes
2. Mean softmax probabilities (4 values): Spatial mean of class probabilities
3. Mean predicted height (1 value): Spatial mean of height map

Total: 9 features per image

Usage:
    python scripts/extract_seg_features.py \
        --checkpoint experiments/phase1_synthetic_deeplabv3_resnet34_dualhead_v1/checkpoints/best.ckpt \
        --data_dir dataset/train \
        --output_dir dataset/seg_features/train \
        --csv dataset/train.csv
"""

import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
import pandas as pd

from models.DeepLabSyntheticModule import DeepLabSyntheticModule


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Extract segmentation features from images'
    )
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing images')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for features')
    parser.add_argument('--csv', type=str, required=True,
                        help='CSV file with image paths')
    parser.add_argument('--image_size', type=int, default=1024,
                        help='Image size for inference (default: 1024)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for inference (default: 1)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    
    return parser.parse_args()


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    print(f"Loading model from {checkpoint_path}...")
    
    model = DeepLabSyntheticModule.load_from_checkpoint(
        checkpoint_path,
        map_location=device
    )
    model.eval()
    model.to(device)
    
    print("Model loaded successfully!")
    return model


def preprocess_image(image_path, image_size):
    """
    Load and preprocess image for inference.
    
    Args:
        image_path: Path to image file
        image_size: Target size
    
    Returns:
        Tensor (1, 3, H, W) normalized
    """
    # Load image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize
    image = cv2.resize(image, (image_size, image_size))
    
    # Normalize (ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = (image / 255.0 - mean) / std
    
    # To tensor
    image = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)
    
    return image


def extract_features(model, image_tensor, device):
    """
    Extract 9 features from image using trained model.
    
    Features:
    - Pixel percentages (4): Histogram of predicted classes
    - Mean softmax probs (4): Spatial mean of class probabilities  
    - Mean height (1): Spatial mean of height map
    
    Args:
        model: Trained segmentation model
        image_tensor: Input image (1, 3, H, W)
        device: Device to use
    
    Returns:
        features: numpy array of shape (9,)
    """
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        
        # Forward pass
        seg_logits, height_map = model(image_tensor)
        
        # Get segmentation predictions
        seg_probs = F.softmax(seg_logits, dim=1)  # (1, 4, H, W)
        seg_preds = torch.argmax(seg_logits, dim=1)  # (1, H, W)
        
        # Feature 1-4: Pixel percentages (histogram)
        num_pixels = seg_preds.numel()
        pixel_percentages = []
        for class_id in range(4):
            count = (seg_preds == class_id).sum().item()
            percentage = count / num_pixels
            pixel_percentages.append(percentage)
        
        # Feature 5-8: Mean softmax probabilities
        mean_probs = seg_probs.mean(dim=(2, 3)).squeeze(0)  # (4,)
        mean_probs = mean_probs.cpu().numpy()
        
        # Feature 9: Mean predicted height
        mean_height = height_map.mean().item()
        
        # Combine all features
        features = np.array(pixel_percentages + mean_probs.tolist() + [mean_height])
    
    return features


def main():
    """Main function"""
    args = parse_args()
    
    # Setup paths
    checkpoint_path = Path(args.checkpoint)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    csv_path = Path(args.csv)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(checkpoint_path, device)
    
    # Load CSV with image paths
    print(f"\nLoading image list from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Get unique images (one row per image)
    if 'image_id' not in df.columns:
        df['image_id'] = df['sample_id'].str.split('__').str[0]
    
    unique_images = df['image_id'].unique()
    print(f"Found {len(unique_images)} unique images")
    
    # Extract features for each image
    print(f"\nExtracting features...")
    print(f"  - Output directory: {output_dir}")
    print(f"  - Image size: {args.image_size}")
    
    feature_records = []
    
    for image_id in tqdm(unique_images, desc="Processing images"):
        # Construct image path
        image_path = data_dir / f"{image_id}.jpg"
        
        if not image_path.exists():
            print(f"\nWarning: Image not found: {image_path}")
            continue
        
        try:
            # Preprocess image
            image_tensor = preprocess_image(image_path, args.image_size)
            
            # Extract features
            features = extract_features(model, image_tensor, device)
            
            # Save features
            feature_path = output_dir / f"{image_id}_features.npy"
            np.save(feature_path, features)
            
            # Record for CSV
            feature_records.append({
                'image_id': image_id,
                'feature_path': str(feature_path),
                'pixel_pct_bg': features[0],
                'pixel_pct_grass': features[1],
                'pixel_pct_clover': features[2],
                'pixel_pct_weed': features[3],
                'mean_prob_bg': features[4],
                'mean_prob_grass': features[5],
                'mean_prob_clover': features[6],
                'mean_prob_weed': features[7],
                'mean_height': features[8]
            })
            
        except Exception as e:
            print(f"\nError processing {image_id}: {e}")
            continue
    
    # Save feature index CSV
    feature_df = pd.DataFrame(feature_records)
    feature_csv = output_dir / "features.csv"
    feature_df.to_csv(feature_csv, index=False)
    
    print(f"\n{'='*60}")
    print(f"Feature extraction complete!")
    print(f"{'='*60}")
    print(f"Total images processed: {len(feature_records)}")
    print(f"Features saved to: {output_dir}")
    print(f"Feature index: {feature_csv}")
    print(f"Feature shape: (9,)")
    print(f"  - Pixel percentages (4)")
    print(f"  - Mean softmax probs (4)")
    print(f"  - Mean height (1)")


if __name__ == '__main__':
    main()



