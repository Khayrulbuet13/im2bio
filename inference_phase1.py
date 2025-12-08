"""
Phase 1 Inference Script: Visualize Segmentation Predictions

Load trained dual-head DeepLab checkpoint and visualize:
- Original image
- Segmentation mask (4 classes: background, grass, clover, weed)
- Height map prediction
- Overlaid visualization

Usage:
    python inference_phase1.py --checkpoint path/to/checkpoint.ckpt --image path/to/image.jpg
    python inference_phase1.py --checkpoint path/to/checkpoint.ckpt --data_dir path/to/dataset --num_samples 5
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image
import torchvision.transforms as T

from models.DeepLabSyntheticModule import DeepLabSyntheticModule
from Project import Project


# Class names and colors
CLASS_NAMES = ['Background', 'Grass', 'Clover', 'Weed']
CLASS_COLORS = np.array([
    [0, 0, 0],       # Background - black
    [0, 255, 0],     # Grass - green
    [255, 255, 0],   # Clover - yellow
    [139, 69, 19],   # Weed - brown
], dtype=np.uint8)


def load_model(checkpoint_path):
    """Load trained model from checkpoint"""
    print(f"Loading checkpoint: {checkpoint_path}")
    model = DeepLabSyntheticModule.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.cuda()
    print(f"✓ Model loaded successfully")
    print(f"  - Backbone: {model.hparams.backbone}")
    print(f"  - Num classes: {model.hparams.num_classes}")
    return model


def load_image(image_path, image_size=768):
    """Load and preprocess image"""
    # Load image
    img = Image.open(image_path).convert('RGB')
    original_img = np.array(img)
    
    # Preprocess for model
    transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(img).unsqueeze(0)  # Add batch dimension
    
    # Also resize original for visualization
    img_resized = img.resize((image_size, image_size))
    original_img_resized = np.array(img_resized)
    
    return img_tensor, original_img_resized


def predict(model, image_tensor):
    """Run inference"""
    with torch.no_grad():
        image_tensor = image_tensor.cuda()
        seg_logits, height_map = model(image_tensor)
        
        # Get predictions
        seg_pred = torch.argmax(seg_logits, dim=1).cpu().numpy()[0]  # (H, W)
        seg_probs = torch.softmax(seg_logits, dim=1).cpu().numpy()[0]  # (C, H, W)
        height_pred = height_map.cpu().numpy()[0, 0]  # (H, W)
    
    return seg_pred, seg_probs, height_pred


def colorize_segmentation(seg_mask):
    """Convert class indices to RGB colors"""
    h, w = seg_mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id in range(len(CLASS_COLORS)):
        mask = seg_mask == class_id
        colored[mask] = CLASS_COLORS[class_id]
    return colored


def visualize_prediction(original_img, seg_mask, height_map, seg_probs, save_path=None):
    """Create visualization of predictions"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Original image
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Segmentation mask (colored)
    seg_colored = colorize_segmentation(seg_mask)
    axes[0, 1].imshow(seg_colored)
    axes[0, 1].set_title('Segmentation Prediction', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Overlay
    overlay = (original_img * 0.6 + seg_colored * 0.4).astype(np.uint8)
    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title('Overlay (60% Image + 40% Mask)', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Height map
    im_height = axes[1, 0].imshow(height_map, cmap='viridis')
    axes[1, 0].set_title('Height Prediction', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im_height, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # Class probabilities (per-pixel average)
    avg_probs = seg_probs.mean(axis=(1, 2))  # Average over spatial dimensions
    axes[1, 1].bar(CLASS_NAMES, avg_probs, color=[c/255.0 for c in CLASS_COLORS])
    axes[1, 1].set_title('Average Class Probabilities', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('Probability')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # Class distribution (pixel counts)
    unique, counts = np.unique(seg_mask, return_counts=True)
    total_pixels = seg_mask.size
    percentages = (counts / total_pixels) * 100
    
    class_dist = np.zeros(len(CLASS_NAMES))
    for class_id, count in zip(unique, counts):
        if class_id < len(CLASS_NAMES):
            class_dist[class_id] = (count / total_pixels) * 100
    
    axes[1, 2].bar(CLASS_NAMES, class_dist, color=[c/255.0 for c in CLASS_COLORS])
    axes[1, 2].set_title('Pixel Distribution (%)', fontsize=14, fontweight='bold')
    axes[1, 2].set_ylabel('Percentage (%)')
    axes[1, 2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to: {save_path}")
    
    plt.show()
    
    # Print statistics
    print("\n" + "="*60)
    print("PREDICTION STATISTICS")
    print("="*60)
    for i, (name, pct) in enumerate(zip(CLASS_NAMES, class_dist)):
        print(f"{name:15s}: {pct:6.2f}% ({int(pct * total_pixels / 100):,} pixels)")
    print(f"\nHeight range: {height_map.min():.3f} to {height_map.max():.3f}")
    print(f"Height mean: {height_map.mean():.3f} ± {height_map.std():.3f}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Phase 1 Inference: Visualize Segmentation')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image for inference')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory containing images (if not using --image)')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of random samples to visualize from data_dir')
    parser.add_argument('--image_size', type=int, default=768,
                        help='Image size for inference (default: 768)')
    parser.add_argument('--output_dir', type=str, default='results/phase1_visualizations',
                        help='Directory to save visualizations')
    
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.checkpoint)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Get images to process
    if args.image:
        image_paths = [Path(args.image)]
    elif args.data_dir:
        data_dir = Path(args.data_dir)
        image_paths = list(data_dir.glob('*.jpg')) + list(data_dir.glob('*.png'))
        if len(image_paths) > args.num_samples:
            import random
            random.shuffle(image_paths)
            image_paths = image_paths[:args.num_samples]
    else:
        print("Error: Must provide either --image or --data_dir")
        return
    
    print(f"\nProcessing {len(image_paths)} image(s)...\n")
    
    # Process each image
    for i, img_path in enumerate(image_paths, 1):
        print(f"\n{'='*60}")
        print(f"Image {i}/{len(image_paths)}: {img_path.name}")
        print(f"{'='*60}")
        
        # Load and preprocess
        img_tensor, original_img = load_image(img_path, args.image_size)
        
        # Predict
        seg_mask, seg_probs, height_map = predict(model, img_tensor)
        
        # Visualize
        save_path = output_dir / f"{img_path.stem}_prediction.png"
        visualize_prediction(original_img, seg_mask, height_map, seg_probs, save_path)
    
    print(f"\n✓ All visualizations saved to: {output_dir}")


if __name__ == '__main__':
    main()

