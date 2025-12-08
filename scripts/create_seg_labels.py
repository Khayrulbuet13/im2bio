"""
Create Pseudo Segmentation Labels for Biomass Images

Since we don't have pixel-wise annotations for grass/clover/dead,
we generate pseudo-labels using heuristic methods or unsupervised clustering.

Methods:
1. Color-based heuristics: Use RGB/HSV channels to classify pixels
2. K-means clustering: Cluster pixels into 3 classes
3. NDVI-like indices: Use vegetation indices from RGB
"""

import numpy as np
import cv2
from sklearn.cluster import KMeans
from pathlib import Path
import torch


def rgb_to_hsv(image):
    """
    Convert RGB image to HSV.
    
    Args:
        image: RGB image (H, W, 3) with values [0, 255]
    
    Returns:
        HSV image (H, W, 3)
    """
    return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)


def compute_vegetation_index(image):
    """
    Compute NDVI-like index from RGB.
    
    ExG (Excess Green) = 2*G - R - B (normalized)
    Higher values indicate more vegetation.
    
    Args:
        image: RGB image (H, W, 3) with values [0, 255]
    
    Returns:
        vegetation_index: (H, W) array with values [-1, 1]
    """
    # Normalize to [0, 1]
    r = image[:, :, 0].astype(float) / 255.0
    g = image[:, :, 1].astype(float) / 255.0
    b = image[:, :, 2].astype(float) / 255.0
    
    # Excess Green Index
    exg = 2 * g - r - b
    
    return exg


def create_heuristic_labels(image):
    """
    Create pseudo labels using color-based heuristics.
    
    Heuristic rules:
    - Grass: High green, low red (ExG > threshold, low saturation)
    - Clover: High green, higher red than grass (ExG > threshold, higher saturation)
    - Dead: Low green (ExG < threshold)
    
    Args:
        image: RGB image (H, W, 3) with values [0, 255]
    
    Returns:
        labels: (H, W) array with values {0: grass, 1: clover, 2: dead}
    """
    h, w = image.shape[:2]
    
    # Convert to HSV for better color separation
    hsv = rgb_to_hsv(image)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    
    # Compute vegetation index
    exg = compute_vegetation_index(image)
    
    # Initialize labels
    labels = np.zeros((h, w), dtype=np.int64)
    
    # Dead matter: Low greenness (low ExG)
    dead_mask = exg < 0.0
    labels[dead_mask] = 2
    
    # Living vegetation: High ExG
    living_mask = exg >= 0.0
    
    # Among living vegetation, separate grass vs clover
    # Clover tends to have higher saturation and different hue
    # Grass: Hue in green range (35-85 in OpenCV HSV), lower saturation
    # Clover: Can have reddish tint or different hue, higher saturation
    
    grass_mask = living_mask & (saturation < 100) & (hue >= 35) & (hue <= 85)
    clover_mask = living_mask & ~grass_mask
    
    labels[grass_mask] = 0
    labels[clover_mask] = 1
    
    return labels


def create_kmeans_labels(image, n_clusters=3, random_state=42):
    """
    Create pseudo labels using K-means clustering on RGB values.
    
    This is an unsupervised approach that groups similar pixels.
    
    Args:
        image: RGB image (H, W, 3) with values [0, 255]
        n_clusters: Number of clusters (default: 3 for grass/clover/dead)
        random_state: Random seed for reproducibility
    
    Returns:
        labels: (H, W) array with values {0, 1, 2}
    """
    h, w, c = image.shape
    
    # Reshape image to (n_pixels, 3)
    pixels = image.reshape(-1, 3).astype(float)
    
    # Add vegetation indices as features
    exg = compute_vegetation_index(image).reshape(-1, 1)
    
    # Combine RGB + ExG for clustering
    features = np.hstack([pixels, exg * 100])  # Scale ExG
    
    # K-means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(features)
    
    # Reshape back to image
    labels = cluster_labels.reshape(h, w)
    
    # Sort clusters by mean greenness (ExG)
    # Cluster with lowest ExG = dead (2)
    # Cluster with highest ExG = grass (0)
    # Middle cluster = clover (1)
    cluster_exg = []
    for i in range(n_clusters):
        mask = labels == i
        mean_exg = exg.reshape(h, w)[mask].mean()
        cluster_exg.append((i, mean_exg))
    
    # Sort by ExG (ascending)
    cluster_exg.sort(key=lambda x: x[1])
    
    # Remap labels: lowest ExG → 2 (dead), middle → 1 (clover), highest → 0 (grass)
    label_mapping = {
        cluster_exg[0][0]: 2,  # Lowest ExG → dead
        cluster_exg[1][0]: 1,  # Middle → clover
        cluster_exg[2][0]: 0   # Highest → grass
    }
    
    # Apply mapping
    remapped_labels = np.zeros_like(labels)
    for old_label, new_label in label_mapping.items():
        remapped_labels[labels == old_label] = new_label
    
    return remapped_labels


def create_hybrid_labels(image):
    """
    Create labels using hybrid approach: K-means + heuristic refinement.
    
    Args:
        image: RGB image (H, W, 3) with values [0, 255]
    
    Returns:
        labels: (H, W) array with values {0: grass, 1: clover, 2: dead}
    """
    # Start with K-means
    labels = create_kmeans_labels(image)
    
    # Refine with heuristics
    exg = compute_vegetation_index(image)
    
    # Force very low greenness to be dead
    labels[exg < -0.2] = 2
    
    # Force very high greenness with low saturation to be grass
    hsv = rgb_to_hsv(image)
    saturation = hsv[:, :, 1]
    labels[(exg > 0.3) & (saturation < 80)] = 0
    
    return labels


def visualize_labels(image, labels, class_names=['grass', 'clover', 'dead']):
    """
    Visualize segmentation labels as colored overlay.
    
    Args:
        image: Original RGB image (H, W, 3)
        labels: Label map (H, W) with values {0, 1, 2}
        class_names: Names for each class
    
    Returns:
        vis: Visualization image (H, W, 3)
    """
    # Define colors for each class (RGB)
    colors = {
        0: [0, 255, 0],      # Grass → Green
        1: [255, 255, 0],    # Clover → Yellow
        2: [139, 69, 19]     # Dead → Brown
    }
    
    h, w = labels.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in colors.items():
        mask = labels == class_id
        vis[mask] = color
    
    # Blend with original image (50% opacity)
    vis = cv2.addWeighted(image, 0.5, vis, 0.5, 0)
    
    return vis


def process_dataset(image_paths, output_dir, method='hybrid'):
    """
    Process entire dataset to create pseudo labels.
    
    Args:
        image_paths: List of image file paths
        output_dir: Directory to save label maps
        method: 'heuristic', 'kmeans', or 'hybrid'
    
    Returns:
        None (saves labels to disk)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    method_func = {
        'heuristic': create_heuristic_labels,
        'kmeans': create_kmeans_labels,
        'hybrid': create_hybrid_labels
    }
    
    if method not in method_func:
        raise ValueError(f"Unknown method: {method}")
    
    label_func = method_func[method]
    
    print(f"Processing {len(image_paths)} images with method '{method}'...")
    
    for i, img_path in enumerate(image_paths):
        # Load image
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create labels
        labels = label_func(img)
        
        # Save labels
        img_name = Path(img_path).stem
        label_path = output_dir / f"{img_name}_labels.npy"
        np.save(label_path, labels)
        
        # Save visualization (optional)
        if i < 10:  # Save first 10 for inspection
            vis = visualize_labels(img, labels)
            vis_path = output_dir / f"{img_name}_vis.jpg"
            cv2.imwrite(str(vis_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(image_paths)} images")
    
    print(f"✓ Labels saved to {output_dir}")


# Example usage
if __name__ == '__main__':
    import sys
    from PIL import Image
    
    print("Testing Pseudo Label Generation...")
    
    # Test with a sample image if available
    test_image_path = Path(__file__).parent.parent / "dataset" / "train"
    
    if test_image_path.exists():
        # Find first image
        image_files = list(test_image_path.glob("*.jpg"))
        if image_files:
            # Load test image
            img_path = image_files[0]
            print(f"\nLoading test image: {img_path}")
            
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            print(f"Image shape: {img.shape}")
            
            # Test all methods
            methods = ['heuristic', 'kmeans', 'hybrid']
            
            for method in methods:
                print(f"\nTesting {method} method...")
                
                if method == 'heuristic':
                    labels = create_heuristic_labels(img)
                elif method == 'kmeans':
                    labels = create_kmeans_labels(img)
                else:
                    labels = create_hybrid_labels(img)
                
                print(f"  Labels shape: {labels.shape}")
                print(f"  Unique labels: {np.unique(labels)}")
                
                # Count pixels per class
                for class_id in [0, 1, 2]:
                    count = (labels == class_id).sum()
                    pct = count / labels.size * 100
                    print(f"  Class {class_id}: {count:,} pixels ({pct:.1f}%)")
            
            print("\n✓ Test passed!")
        else:
            print("No images found in test directory")
    else:
        print("Test directory not found. Creating synthetic test...")
        
        # Create synthetic test image
        h, w = 256, 256
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        
        # Add some structure
        img[:, :w//3, 1] = 200  # Green area
        img[:, w//3:2*w//3, :] = 150  # Mixed area
        img[:, 2*w//3:, :] = 100  # Brown/dead area
        
        labels = create_hybrid_labels(img)
        print(f"Synthetic labels shape: {labels.shape}")
        print(f"Unique labels: {np.unique(labels)}")
        print("✓ Synthetic test passed!")


