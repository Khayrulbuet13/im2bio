"""
BiomassImageDataset - Dataset for loading raw images with augmentation
This is an alternative to BiomassDataset that loads images directly instead of cached features.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

from .transformation import (
    BiomassAugmentation,
    BiomassAugmentationV2,
    get_light_augmentation,
    get_medium_augmentation,
    get_heavy_augmentation,
    get_auto_augmentation
)


class BiomassImageDataset(Dataset):
    """
    Dataset for biomass prediction using raw images with data augmentation.
    
    This dataset loads images directly from disk and applies augmentations,
    instead of using pre-cached features. This allows for:
    - Unlimited variation through random augmentations
    - Better model generalization
    - No need for large feature caches
    
    Trade-off: Slower than cached features but better performance.
    """
    
    def __init__(
        self,
        metadata_df,
        data_dir,
        transform=None,
        augmentation_level='heavy',
        mode='train',
        image_size=1008,
        normalize_targets=False,
        return_image_id=False
    ):
        """
        Args:
            metadata_df: DataFrame with columns [image_id, image_path, Dry_Total_g, 
                         GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
            data_dir: Root directory containing images
            transform: Custom transform (if None, uses preset based on augmentation_level)
            augmentation_level: 'light', 'medium', 'heavy', or 'auto' (TrivialAugment)
            mode: 'train' or 'val' - determines augmentation strategy
            image_size: Target image size (default 1008 for SAM3)
            normalize_targets: Whether to normalize targets
            return_image_id: Whether to return image_id with samples (useful for debugging)
        """
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.image_size = image_size
        self.normalize_targets = normalize_targets
        self.return_image_id = return_image_id
        
        # Target columns
        self.target_columns = [
            'Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g'
        ]
        
        # Set up transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform(augmentation_level, mode, image_size)
        
        # Compute normalization statistics if needed
        if self.normalize_targets:
            self.target_mean = self.metadata_df[self.target_columns].mean().values
            self.target_std = self.metadata_df[self.target_columns].std().values
        else:
            self.target_mean = None
            self.target_std = None
    
    def _get_default_transform(self, augmentation_level, mode, image_size):
        """Get default transform based on augmentation level"""
        if augmentation_level == 'light':
            train_transform, val_transform = get_light_augmentation(image_size)
        elif augmentation_level == 'medium':
            train_transform, val_transform = get_medium_augmentation(image_size)
        elif augmentation_level == 'heavy':
            train_transform, val_transform = get_heavy_augmentation(image_size)
        elif augmentation_level == 'auto':
            train_transform, val_transform = get_auto_augmentation(image_size)
        else:
            raise ValueError(
                f"Unknown augmentation_level: {augmentation_level}. "
                f"Choose from: 'light', 'medium', 'heavy', 'auto'"
            )
        
        return train_transform if mode == 'train' else val_transform
    
    def __len__(self):
        return len(self.metadata_df)
    
    def __getitem__(self, idx):
        """
        Get a single sample.
        
        Returns:
            If return_image_id=False:
                image: Tensor of shape (3, image_size, image_size)
                targets: Tensor of shape (5,) containing all 5 target values
            If return_image_id=True:
                image, targets, image_id
        """
        row = self.metadata_df.iloc[idx]
        
        # Load image
        image_path = self.data_dir / row['image_path']
        image = Image.open(image_path).convert('RGB')
        
        # Apply transforms
        if self.transform is not None:
            image = self.transform(image)
        
        # Get targets
        targets = row[self.target_columns].values.astype(np.float32)
        
        # Normalize if needed
        if self.normalize_targets:
            targets = (targets - self.target_mean) / (self.target_std + 1e-8)
        
        targets = torch.from_numpy(targets).float()
        
        if self.return_image_id:
            return image, targets, row['image_id']
        else:
            return image, targets
    
    def get_denormalization_params(self):
        """Get denormalization parameters for predictions"""
        if self.normalize_targets:
            return self.target_mean, self.target_std
        return None, None


class BiomassImageDatasetWithSAM3Encoder(Dataset):
    """
    Dataset that loads raw images, applies augmentation, AND extracts SAM3 features on-the-fly.
    
    This combines the benefits of augmentation with SAM3 feature extraction.
    Note: This is slower than cached features but provides augmented SAM3 features.
    
    Use this if you want:
    - Data augmentation
    - SAM3 features (not raw images)
    - Don't mind slower training
    """
    
    def __init__(
        self,
        metadata_df,
        data_dir,
        sam3_extractor,
        transform=None,
        augmentation_level='medium',
        mode='train',
        image_size=1008,
        normalize_targets=False,
    ):
        """
        Args:
            metadata_df: DataFrame with columns [image_id, image_path, targets...]
            data_dir: Root directory containing images
            sam3_extractor: Initialized SAM3FeatureExtractor instance
            transform: Custom transform (if None, uses preset)
            augmentation_level: 'light', 'medium', 'heavy', or 'auto'
            mode: 'train' or 'val'
            image_size: Target image size
            normalize_targets: Whether to normalize targets
        """
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.sam3_extractor = sam3_extractor
        self.mode = mode
        self.normalize_targets = normalize_targets
        
        # Target columns
        self.target_columns = [
            'Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g'
        ]
        
        # Set up transforms
        if transform is not None:
            self.transform = transform
        else:
            if augmentation_level == 'light':
                train_transform, val_transform = get_light_augmentation(image_size)
            elif augmentation_level == 'medium':
                train_transform, val_transform = get_medium_augmentation(image_size)
            elif augmentation_level == 'heavy':
                train_transform, val_transform = get_heavy_augmentation(image_size)
            elif augmentation_level == 'auto':
                train_transform, val_transform = get_auto_augmentation(image_size)
            else:
                raise ValueError(f"Unknown augmentation_level: {augmentation_level}")
            
            self.transform = train_transform if mode == 'train' else val_transform
        
        # Normalization stats
        if self.normalize_targets:
            self.target_mean = self.metadata_df[self.target_columns].mean().values
            self.target_std = self.metadata_df[self.target_columns].std().values
        else:
            self.target_mean = None
            self.target_std = None
    
    def __len__(self):
        return len(self.metadata_df)
    
    def __getitem__(self, idx):
        """
        Get a single sample with augmented SAM3 features.
        
        Returns:
            features: Tensor of SAM3 features (e.g., shape (4, 256) for multi-scale)
            targets: Tensor of shape (5,)
        """
        row = self.metadata_df.iloc[idx]
        
        # Load and transform image
        image_path = self.data_dir / row['image_path']
        image = Image.open(image_path).convert('RGB')
        
        # Apply augmentation
        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            # Fallback: just convert to tensor and normalize
            image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
            image_tensor = (image_tensor - 0.5) / 0.5
        
        # Add batch dimension and move to device
        image_tensor = image_tensor.unsqueeze(0).to(self.sam3_extractor.device)
        
        # Extract SAM3 features
        with torch.no_grad():
            features = self.sam3_extractor(image_tensor)  # (1, num_scales, feature_dim)
            features = features.squeeze(0)  # Remove batch dim
        
        # Get targets
        targets = row[self.target_columns].values.astype(np.float32)
        if self.normalize_targets:
            targets = (targets - self.target_mean) / (self.target_std + 1e-8)
        targets = torch.from_numpy(targets).float()
        
        return features, targets
    
    def get_denormalization_params(self):
        """Get denormalization parameters for predictions"""
        if self.normalize_targets:
            return self.target_mean, self.target_std
        return None, None


# Convenience function for quick dataset creation
def create_biomass_image_dataset(
    csv_path,
    data_dir,
    mode='train',
    augmentation_level='heavy',
    image_size=1008,
    normalize_targets=False
):
    """
    Quick function to create a BiomassImageDataset from CSV.
    
    Args:
        csv_path: Path to CSV with image paths and targets
        data_dir: Root directory containing images
        mode: 'train' or 'val'
        augmentation_level: 'light', 'medium', 'heavy', or 'auto'
        image_size: Target image size
        normalize_targets: Whether to normalize targets
        
    Returns:
        BiomassImageDataset instance
    """
    df = pd.read_csv(csv_path)
    
    return BiomassImageDataset(
        metadata_df=df,
        data_dir=data_dir,
        augmentation_level=augmentation_level,
        mode=mode,
        image_size=image_size,
        normalize_targets=normalize_targets
    )

