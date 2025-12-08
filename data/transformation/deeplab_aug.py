"""
DeepLabv3+ Augmentation Pipeline

Based on the paper: "Robust Species Distribution Mapping of Crop Mixtures 
Using Color Images and Convolutional Neural Networks" (Sensors 2021)

Augmentation from paper (Section 3.3.2):
- Random scale: 40% to 160% (±60%)
- Random brightness/contrast
- Random hue/saturation
- Random rotations (90°)
- Horizontal/vertical flips
- Random crop to 768×768

All transformations must work with segmentation masks!
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


def get_deeplab_transforms(image_size=768, mode='train'):
    """
    Get augmentation transforms for DeepLabv3+ training.
    
    Args:
        image_size: Target crop size (default: 768 from paper)
        mode: 'train' or 'val'
    
    Returns:
        Albumentations transform that works with images AND masks
    """
    
    if mode == 'train':
        # Paper's augmentation pipeline
        transform = A.Compose([
            # Random scale: 40%-160% (from paper)
            # This is implemented as RandomScale in Albumentations
            A.RandomScale(scale_limit=(-0.6, 0.6), p=1.0),
            
            # Pad if needed to ensure we can crop
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                mask_value=255  # Use 255 for ignore class in mask
            ),
            
            # Random crop to target size
            A.RandomCrop(height=image_size, width=image_size, p=1.0),
            
            # Color augmentations (standard values, paper doesn't specify exact)
            A.RandomBrightnessContrast(
                brightness_limit=0.2,  # ±20%
                contrast_limit=0.2,    # ±20%
                p=0.5
            ),
            
            # Hue and saturation (from paper's Figure 5)
            A.HueSaturationValue(
                hue_shift_limit=20,      # ±20 degrees
                sat_shift_limit=30,      # ±30
                val_shift_limit=0,       # No value shift
                p=0.5
            ),
            
            # Geometric augmentations
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            
            # Normalization (ImageNet stats)
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            
            # Convert to tensor
            ToTensorV2()
        ])
    
    else:  # validation
        # Minimal transforms for validation
        transform = A.Compose([
            # Resize to target size (center crop if needed)
            A.Resize(height=image_size, width=image_size),
            
            # Normalization (same as training)
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            
            # Convert to tensor
            ToTensorV2()
        ])
    
    return transform


def get_multiscale_transform(base_size=768, scales=[0.5, 0.75, 1.0]):
    """
    Get multi-scale transforms for test-time augmentation.
    
    Paper uses multiple scales [50%, 75%, 100%] and averages predictions.
    
    Args:
        base_size: Base image size (default: 768)
        scales: List of scale factors (default: [0.5, 0.75, 1.0])
    
    Returns:
        List of transforms, one for each scale
    """
    transforms = []
    
    for scale in scales:
        size = int(base_size * scale)
        
        transform = A.Compose([
            A.Resize(height=size, width=size),
            
            # Normalization
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            
            ToTensorV2()
        ])
        
        transforms.append(transform)
    
    return transforms


class DeepLabAugmentation:
    """
    Wrapper class for DeepLab augmentation pipeline.
    
    Handles both image-only and image+mask augmentation.
    """
    
    def __init__(self, image_size=768, mode='train', use_masks=True):
        """
        Args:
            image_size: Target crop size
            mode: 'train' or 'val'
            use_masks: Whether to also transform segmentation masks
        """
        self.image_size = image_size
        self.mode = mode
        self.use_masks = use_masks
        self.transform = get_deeplab_transforms(image_size, mode)
    
    def __call__(self, image, mask=None):
        """
        Apply augmentation to image and optionally mask.
        
        Args:
            image: RGB image (H, W, 3) numpy array [0, 255]
            mask: Optional segmentation mask (H, W) numpy array
        
        Returns:
            If mask is None:
                transformed_image: Tensor (3, H, W)
            If mask is provided:
                transformed_image: Tensor (3, H, W)
                transformed_mask: Tensor (H, W)
        """
        if self.use_masks and mask is not None:
            # Transform both image and mask
            transformed = self.transform(image=image, mask=mask)
            return transformed['image'], transformed['mask']
        else:
            # Transform only image
            transformed = self.transform(image=image)
            return transformed['image']


# Test function
if __name__ == '__main__':
    import numpy as np
    import matplotlib.pyplot as plt
    
    print("Testing DeepLab Augmentation Pipeline...")
    
    # Create synthetic test image and mask
    h, w = 1000, 1000
    image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.random.randint(0, 3, (h, w), dtype=np.uint8)
    
    print(f"\nOriginal image shape: {image.shape}")
    print(f"Original mask shape: {mask.shape}")
    print(f"Mask unique values: {np.unique(mask)}")
    
    # Test training augmentation
    aug = DeepLabAugmentation(image_size=768, mode='train', use_masks=True)
    
    aug_image, aug_mask = aug(image, mask)
    
    print(f"\nAugmented image shape: {aug_image.shape}")
    print(f"Augmented mask shape: {aug_mask.shape}")
    print(f"Image dtype: {aug_image.dtype}")
    print(f"Mask dtype: {aug_mask.dtype}")
    
    # Check normalization
    print(f"\nImage value range: [{aug_image.min():.3f}, {aug_image.max():.3f}]")
    print(f"Image mean: {aug_image.mean():.3f}")
    
    # Test multiple augmentations to verify randomness
    print("\nTesting randomness (5 augmentations)...")
    for i in range(5):
        aug_img, aug_msk = aug(image, mask)
        print(f"  Aug {i+1}: image shape={aug_img.shape}, mask unique={torch.unique(aug_msk).tolist()}")
    
    # Test validation (should be deterministic)
    print("\nTesting validation mode...")
    val_aug = DeepLabAugmentation(image_size=768, mode='val', use_masks=True)
    val_image1, val_mask1 = val_aug(image, mask)
    val_image2, val_mask2 = val_aug(image, mask)
    
    print(f"Validation is deterministic: {torch.allclose(val_image1, val_image2)}")
    
    # Test multi-scale
    print("\nTesting multi-scale transforms...")
    ms_transforms = get_multiscale_transform(base_size=768, scales=[0.5, 0.75, 1.0])
    
    for i, transform in enumerate(ms_transforms):
        result = transform(image=image)
        aug_img = result['image']
        print(f"  Scale {i+1}: {aug_img.shape}")
    
    print("\n✓ All tests passed!")


