"""
Advanced Data Augmentation Transforms for Biomass Prediction
Using PyTorch/torchvision native transforms (NO imgaug)

Augmentation strategy tailored for agricultural/pasture images:
- Geometric: flips, rotations, crops, scaling
- Color: brightness, contrast, saturation (weather/lighting variations)
- Advanced: Random erasing, Gaussian blur, perspective transforms
"""
import torch
import torchvision.transforms as T
from torchvision.transforms import functional as F
import random
import numpy as np


class BiomassAugmentation:
    """
    Advanced augmentation pipeline for biomass/pasture images.
    
    Suitable for:
    - Top-down pasture images with varying lighting conditions
    - Different camera heights and angles
    - Different weather conditions (sun, clouds, etc.)
    """
    
    def __init__(self, mode='train', image_size=1008, use_advanced=True):
        """
        Args:
            mode: 'train' (with augmentation) or 'val' (minimal augmentation)
            image_size: Target image size (default 1008 for SAM3)
            use_advanced: Whether to use advanced augmentations like RandAugment
        """
        self.mode = mode
        self.image_size = image_size
        self.use_advanced = use_advanced
        
        if mode == 'train':
            self.transform = self._get_train_transforms()
        else:
            self.transform = self._get_val_transforms()
    
    def _get_train_transforms(self):
        """
        Training augmentation pipeline with aggressive transformations.
        
        Augmentations chosen for pasture images:
        1. Geometric: Flips (horizontal/vertical) - pasture has no fixed orientation
        2. Rotations: Small angles - camera might be slightly tilted
        3. Scale/Crop: Simulate different camera heights
        4. Color: Brightness/contrast - different lighting/weather conditions
        5. Blur: Simulate focus variations
        """
        transforms_list = [
            # Resize to slightly larger for random crop
            T.Resize(int(self.image_size * 1.1)),
            
            # Random resized crop (simulate different camera heights)
            T.RandomResizedCrop(
                size=self.image_size,
                scale=(0.8, 1.0),  # Crop 80-100% of image
                ratio=(0.95, 1.05),  # Keep aspect ratio roughly square
                interpolation=T.InterpolationMode.BILINEAR
            ),
            
            # Horizontal flip - pasture has no fixed orientation
            T.RandomHorizontalFlip(p=0.5),
            
            # Vertical flip - overhead view has no up/down
            T.RandomVerticalFlip(p=0.5),
            
            # Random rotation - camera might be tilted
            T.RandomRotation(
                degrees=(-20, 20),
                interpolation=T.InterpolationMode.BILINEAR
            ),
            
            # Color jitter - simulate different lighting/weather
            T.ColorJitter(
                brightness=0.3,    # Sunny vs cloudy
                contrast=0.3,      # Shadow variations
                saturation=0.2,    # Color intensity
                hue=0.05          # Small hue shifts
            ),
            
            # Convert to tensor
            T.ToTensor(),
            
            # Random grayscale conversion (10% chance) - extreme lighting
            T.RandomGrayscale(p=0.1),
            
            # Gaussian blur - simulate focus variations
            T.GaussianBlur(
                kernel_size=5,
                sigma=(0.1, 2.0)
            ),
        ]
        
        # Add advanced augmentations
        if self.use_advanced:
            transforms_list.extend([
                # Random erasing - simulate occlusions (shadows, debris)
                T.RandomErasing(
                    p=0.3,
                    scale=(0.02, 0.15),  # Small patches
                    ratio=(0.3, 3.3),
                    value='random'
                ),
                
                # Random perspective - camera angle variations
                T.RandomPerspective(
                    distortion_scale=0.2,
                    p=0.3
                ),
            ])
        
        # Final normalization to [-1, 1] for SAM3
        transforms_list.append(
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        )
        
        return T.Compose(transforms_list)
    
    def _get_val_transforms(self):
        """
        Validation/test transforms with minimal augmentation.
        Only resize and normalize.
        """
        return T.Compose([
            T.Resize(self.image_size),
            T.CenterCrop(self.image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def __call__(self, img):
        """Apply transformation to image"""
        return self.transform(img)


class TrivialAugmentWide(T.TrivialAugmentWide):
    """
    TrivialAugment wrapper - automatic augmentation policy.
    
    TrivialAugment is a simplified version of AutoAugment/RandAugment
    that randomly selects one augmentation per image with random magnitude.
    
    Benefits:
    - No hyperparameter tuning required
    - Often performs as well as or better than RandAugment
    - Built into PyTorch (torchvision >= 0.12)
    """
    pass


class BiomassAugmentationV2:
    """
    Alternative augmentation using TrivialAugment + domain-specific augmentations.
    
    This combines automatic augmentation with biomass-specific transformations.
    """
    
    def __init__(self, mode='train', image_size=1008):
        self.mode = mode
        self.image_size = image_size
        
        if mode == 'train':
            self.transform = self._get_train_transforms_v2()
        else:
            self.transform = self._get_val_transforms_v2()
    
    def _get_train_transforms_v2(self):
        """Training with TrivialAugmentWide + custom transforms"""
        return T.Compose([
            # Resize and crop
            T.Resize(int(self.image_size * 1.1)),
            T.RandomCrop(self.image_size),
            
            # TrivialAugment - automatic policy
            T.TrivialAugmentWide(),
            
            # Additional domain-specific augmentations
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            
            T.ToTensor(),
            
            # Random erasing
            T.RandomErasing(p=0.2, scale=(0.02, 0.1)),
            
            # Normalize to [-1, 1]
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def _get_val_transforms_v2(self):
        """Validation transforms"""
        return T.Compose([
            T.Resize(self.image_size),
            T.CenterCrop(self.image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def __call__(self, img):
        return self.transform(img)


# Preset configurations
def get_light_augmentation(image_size=1008):
    """Light augmentation - basic geometric transforms only"""
    train_transform = T.Compose([
        T.Resize(image_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=(-10, 10)),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    val_transform = T.Compose([
        T.Resize(image_size),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    return train_transform, val_transform


def get_medium_augmentation(image_size=1008):
    """Medium augmentation - geometric + color transforms"""
    train_transform = T.Compose([
        T.Resize(int(image_size * 1.1)),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=(-15, 15)),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    val_transform = T.Compose([
        T.Resize(image_size),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    return train_transform, val_transform


def get_heavy_augmentation(image_size=1008):
    """Heavy augmentation - all transforms including advanced techniques"""
    return (
        BiomassAugmentation(mode='train', image_size=image_size, use_advanced=True),
        BiomassAugmentation(mode='val', image_size=image_size)
    )


def get_auto_augmentation(image_size=1008):
    """Automatic augmentation using TrivialAugmentWide"""
    return (
        BiomassAugmentationV2(mode='train', image_size=image_size),
        BiomassAugmentationV2(mode='val', image_size=image_size)
    )


# Import Albumentations augmentation
from .albumentations_aug import (
    AlbumentationsAugmentation,
    get_albumentations_transforms,
)

# Export main classes and functions
__all__ = [
    'BiomassAugmentation',
    'BiomassAugmentationV2',
    'TrivialAugmentWide',
    'get_light_augmentation',
    'get_medium_augmentation',
    'get_heavy_augmentation',
    'get_auto_augmentation',
    # Albumentations (for ResNet50 on-the-fly augmentation)
    'AlbumentationsAugmentation',
    'get_albumentations_transforms',
]
