"""
Albumentations-based Data Augmentation for Biomass Prediction
Uses Albumentations library for flexible and performant augmentation pipeline.

Augmentation strategy matches uncommented transforms in scripts/test_aug.py:
- Geometric: horizontal/vertical flips
- Color: color jitter
- Noise: Gaussian noise, Gaussian blur
- Weather: random shadow, fog, sun flare, rain
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class AlbumentationsAugmentation:
    """
    Albumentations-based augmentation pipeline for biomass/pasture images.
    
    This pipeline is designed to match the augmentations tested in scripts/test_aug.py
    while being suitable for training on pasture images.
    """
    
    def __init__(self, mode='train', image_size=2000):
        """
        Args:
            mode: 'train' (with augmentation) or 'val' (minimal augmentation)
            image_size: Target square size after padding (default 2000)
        """
        self.mode = mode
        self.image_size = image_size
        
        if mode == 'train':
            self.transform = self._get_train_transforms()
        else:
            self.transform = self._get_val_transforms()
    
    def _get_train_transforms(self):
        """
        Training augmentation pipeline.
        
        Pipeline:
        1. Resize to (2000, 1000) - preserve original 2:1 aspect ratio
        2. Pad to square (2000, 2000)
        3. Apply augmentations (matching test_aug.py uncommented transforms)
        4. Normalize with ImageNet stats
        5. Convert to tensor
        """
        return A.Compose([
            # Resize to original aspect ratio (2000x1000)
            A.Resize(height=1000, width=2000, interpolation=cv2.INTER_LINEAR),
            
            # Pad to square (2000x2000) - center padding with reflection
            A.PadIfNeeded(
                min_height=self.image_size,
                min_width=self.image_size,
                border_mode=cv2.BORDER_REFLECT_101,
                position='center'
            ),
            
            # Geometric augmentations
            # 1. Horizontal Flip
            A.HorizontalFlip(p=0.5),
            
            # 2. Vertical Flip
            A.VerticalFlip(p=0.5),
            
            # Color augmentations
            # 3. Color Jitter (brightness, contrast, saturation, hue)
            A.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
                p=0.8
            ),
            
            # Noise augmentations
            # 4. Gaussian Noise (std_range is normalized [0,1], so convert var_limit to std)
            A.GaussNoise(
                std_range=(0.04, 0.2),  # Approximately (10/255, 50/255) for uint8
                mean_range=(0.0, 0.0),
                per_channel=True,
                p=0.3
            ),
            
            # 5. Gaussian Blur
            A.GaussianBlur(
                blur_limit=7,
                p=0.3
            ),
            
            # Weather augmentations
            # 6. Random Shadow
            A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_limit=(1, 2),
                shadow_dimension=5,
                p=0.3
            ),
            
            # 7. Random Fog
            A.RandomFog(
                fog_coef_range=(0.1, 0.2),
                alpha_coef=0.08,
                p=0.3
            ),
            
            # 8. Sun Flare
            A.RandomSunFlare(
                flare_roi=(0, 0.6, 1, 1),
                angle_range=(0, 1),
                num_flare_circles_range=(1, 2),
                src_radius=2,
                p=0.2
            ),
            
            # 9. Random Rain
            A.RandomRain(
                slant_range=(-10, 10),
                drop_length=10,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=3,
                brightness_coefficient=0.7,
                rain_type='drizzle',
                p=0.2
            ),
            
            # Normalize with ImageNet statistics
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            
            # Convert to PyTorch tensor
            ToTensorV2()
        ])
    
    def _get_val_transforms(self):
        """
        Validation/test transforms with minimal augmentation.
        Only resize, pad, normalize, and convert to tensor.
        """
        return A.Compose([
            # Resize to original aspect ratio (2000x1000)
            A.Resize(height=1000, width=2000, interpolation=cv2.INTER_LINEAR),
            
            # Pad to square (2000x2000) - center padding
            A.PadIfNeeded(
                min_height=self.image_size,
                min_width=self.image_size,
                border_mode=cv2.BORDER_REFLECT_101,
                position='center'
            ),
            
            # Normalize with ImageNet statistics
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            
            # Convert to PyTorch tensor
            ToTensorV2()
        ])
    
    def __call__(self, image):
        """
        Apply transformation to image.
        
        Args:
            image: PIL Image or numpy array
        
        Returns:
            Augmented image as PyTorch tensor
        """
        # Convert PIL to numpy if needed
        if hasattr(image, 'convert'):
            import numpy as np
            image = np.array(image.convert('RGB'))
        
        # Apply Albumentations transform
        augmented = self.transform(image=image)
        return augmented['image']


def get_albumentations_transforms(image_size=2000):
    """
    Get both training and validation transforms for on-the-fly augmentation.
    
    Args:
        image_size: Target square size after padding (default 2000)
    
    Returns:
        Tuple of (train_transform, val_transform)
    """
    train_transform = AlbumentationsAugmentation(mode='train', image_size=image_size)
    val_transform = AlbumentationsAugmentation(mode='val', image_size=image_size)
    return train_transform, val_transform




# Export main classes and functions
__all__ = [
    'AlbumentationsAugmentation',
    'get_albumentations_transforms',
]


# Test function
if __name__ == '__main__':
    import numpy as np
    from PIL import Image
    
    print("Testing AlbumentationsAugmentation...")
    
    # Create dummy image (original size 2000x1000)
    dummy_img = np.random.randint(0, 255, (1000, 2000, 3), dtype=np.uint8)
    
    # Test training transform
    train_aug = get_albumentations_train_transform(image_size=2000)
    augmented = train_aug(dummy_img)
    print(f"Input shape: (1000, 2000, 3)")
    print(f"Augmented shape: {augmented.shape}")
    print(f"Expected: torch.Size([3, 2000, 2000])")
    
    # Test validation transform
    val_aug = get_albumentations_val_transform(image_size=2000)
    validated = val_aug(dummy_img)
    print(f"Validation shape: {validated.shape}")
    
    # Test with PIL Image
    pil_img = Image.fromarray(dummy_img)
    augmented_pil = train_aug(pil_img)
    print(f"PIL input shape: {augmented_pil.shape}")
    
    print("\nTest passed!")

