"""
BiomassDataModuleV2 - Unified DataModule supporting both cached features and raw images with augmentation

This module provides a flexible interface for training with either:
1. Cached SAM3 features (fast, no augmentation)
2. Raw images with augmentation (slower, better generalization)
3. Raw images with on-the-fly SAM3 feature extraction + augmentation
"""
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
from pathlib import Path

from .BiomassDataset import BiomassDataset
from .BiomassImageDataset import (
    BiomassImageDataset,
    BiomassImageDatasetWithSAM3Encoder
)
from .preprocessing import group_targets_by_image


class BiomassDataModuleV2(pl.LightningDataModule):
    """
    Unified PyTorch Lightning DataModule for biomass prediction.
    
    Supports three modes:
    1. 'cached': Use pre-cached SAM3 features (fastest, no augmentation)
    2. 'image': Load raw images with augmentation (slower, better generalization)
    3. 'image_sam3': Load raw images, augment, extract SAM3 features on-the-fly
    
    Example usage:
        # Fast training with cached features (no augmentation)
        dm = BiomassDataModuleV2(mode='cached', metadata_csv='train_features_metadata.csv')
        
        # Training with augmentation on raw images
        dm = BiomassDataModuleV2(
            mode='image',
            csv_path='train.csv',
            data_dir='dataset',
            augmentation_level='heavy'
        )
    """
    
    def __init__(
        self,
        mode='image',
        # For cached features mode
        metadata_csv=None,
        # For image mode
        csv_path=None,
        data_dir=None,
        # Common parameters
        val_size=0.2,
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        normalize_targets=False,
        stratify_by=None,
        random_state=42,
        # Augmentation parameters (for image mode)
        augmentation_level='heavy',
        image_size=1008,
        # For image_sam3 mode
        sam3_extractor=None,
    ):
        """
        Args:
            mode: 'cached', 'image', or 'image_sam3'
            metadata_csv: Path to cached features metadata (for 'cached' mode)
            csv_path: Path to train.csv (for 'image' and 'image_sam3' modes)
            data_dir: Root directory containing images (for 'image' and 'image_sam3' modes)
            val_size: Fraction of data for validation
            batch_size: Batch size
            num_workers: Number of workers for data loading
            pin_memory: Whether to pin memory
            normalize_targets: Whether to normalize targets
            stratify_by: Column to stratify split by (e.g., 'State')
            random_state: Random seed
            augmentation_level: 'light', 'medium', 'heavy', or 'auto' (for image modes)
            image_size: Target image size (default 1008 for SAM3)
            sam3_extractor: SAM3FeatureExtractor instance (for 'image_sam3' mode)
        """
        super().__init__()
        
        self.mode = mode
        self.metadata_csv = metadata_csv
        self.csv_path = csv_path
        self.data_dir = Path(data_dir) if data_dir else None
        self.val_size = val_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.normalize_targets = normalize_targets
        self.stratify_by = stratify_by
        self.random_state = random_state
        self.augmentation_level = augmentation_level
        self.image_size = image_size
        self.sam3_extractor = sam3_extractor
        
        # Validate mode
        if mode not in ['cached', 'image', 'image_sam3']:
            raise ValueError(
                f"Invalid mode: {mode}. Choose from 'cached', 'image', or 'image_sam3'"
            )
        
        # Validate required parameters for each mode
        if mode == 'cached' and metadata_csv is None:
            raise ValueError("metadata_csv is required for 'cached' mode")
        
        if mode in ['image', 'image_sam3']:
            if csv_path is None or data_dir is None:
                raise ValueError("csv_path and data_dir are required for image modes")
        
        if mode == 'image_sam3' and sam3_extractor is None:
            raise ValueError("sam3_extractor is required for 'image_sam3' mode")
    
    def setup(self, stage=None):
        """Setup train and validation datasets"""
        
        if self.mode == 'cached':
            self._setup_cached_mode()
        elif self.mode == 'image':
            self._setup_image_mode()
        elif self.mode == 'image_sam3':
            self._setup_image_sam3_mode()
    
    def _setup_cached_mode(self):
        """Setup datasets for cached features mode"""
        # Load metadata
        df = pd.read_csv(self.metadata_csv)
        
        # Create stratification labels if needed
        stratify = None
        if self.stratify_by is not None and self.stratify_by in df.columns:
            stratify = df[self.stratify_by]
        
        # Split
        train_df, val_df = train_test_split(
            df,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=stratify
        )
        
        # Create datasets
        self.train_dataset = BiomassDataset(
            train_df,
            normalize_targets=self.normalize_targets
        )
        self.val_dataset = BiomassDataset(
            val_df,
            normalize_targets=self.normalize_targets
        )
        
        print(f"[Cached Mode] Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    
    def _setup_image_mode(self):
        """Setup datasets for raw image mode with augmentation"""
        # Load CSV and group targets by image
        # train.csv has 5 rows per image, need to convert to wide format
        df = group_targets_by_image(self.csv_path)
        
        # Create stratification labels if needed
        stratify = None
        if self.stratify_by is not None and self.stratify_by in df.columns:
            stratify = df[self.stratify_by]
        
        # Split
        train_df, val_df = train_test_split(
            df,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=stratify
        )
        
        # Create datasets with augmentation
        self.train_dataset = BiomassImageDataset(
            metadata_df=train_df,
            data_dir=self.data_dir,
            augmentation_level=self.augmentation_level,
            mode='train',
            image_size=self.image_size,
            normalize_targets=self.normalize_targets
        )
        
        self.val_dataset = BiomassImageDataset(
            metadata_df=val_df,
            data_dir=self.data_dir,
            augmentation_level=self.augmentation_level,
            mode='val',
            image_size=self.image_size,
            normalize_targets=self.normalize_targets
        )
        
        print(f"[Image Mode] Train samples: {len(train_df)}, Val samples: {len(val_df)}")
        print(f"Augmentation level: {self.augmentation_level}")
    
    def _setup_image_sam3_mode(self):
        """Setup datasets for image mode with on-the-fly SAM3 feature extraction"""
        # Load CSV and group targets by image
        df = group_targets_by_image(self.csv_path)
        
        # Create stratification labels if needed
        stratify = None
        if self.stratify_by is not None and self.stratify_by in df.columns:
            stratify = df[self.stratify_by]
        
        # Split
        train_df, val_df = train_test_split(
            df,
            test_size=self.val_size,
            random_state=self.random_state,
            stratify=stratify
        )
        
        # Create datasets with augmentation + SAM3 extraction
        self.train_dataset = BiomassImageDatasetWithSAM3Encoder(
            metadata_df=train_df,
            data_dir=self.data_dir,
            sam3_extractor=self.sam3_extractor,
            augmentation_level=self.augmentation_level,
            mode='train',
            image_size=self.image_size,
            normalize_targets=self.normalize_targets
        )
        
        self.val_dataset = BiomassImageDatasetWithSAM3Encoder(
            metadata_df=val_df,
            data_dir=self.data_dir,
            sam3_extractor=self.sam3_extractor,
            augmentation_level=self.augmentation_level,
            mode='val',
            image_size=self.image_size,
            normalize_targets=self.normalize_targets
        )
        
        print(f"[Image+SAM3 Mode] Train samples: {len(train_df)}, Val samples: {len(val_df)}")
        print(f"Augmentation level: {self.augmentation_level}")
        print("Note: SAM3 features extracted on-the-fly (slower training)")
    
    def train_dataloader(self):
        """Create training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
        )
    
    def val_dataloader(self):
        """Create validation dataloader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=True if self.num_workers > 0 else False,
        )
    
    def get_denormalization_params(self):
        """Get denormalization parameters from training dataset"""
        if hasattr(self.train_dataset, 'get_denormalization_params'):
            return self.train_dataset.get_denormalization_params()
        return None, None


# Convenience functions for quick setup
def get_cached_datamodule(
    metadata_csv,
    batch_size=32,
    val_size=0.2,
    num_workers=4,
    stratify_by=None
):
    """Quick setup for cached features mode"""
    return BiomassDataModuleV2(
        mode='cached',
        metadata_csv=metadata_csv,
        batch_size=batch_size,
        val_size=val_size,
        num_workers=num_workers,
        stratify_by=stratify_by
    )


def get_augmented_datamodule(
    csv_path,
    data_dir,
    augmentation_level='heavy',
    batch_size=32,
    val_size=0.2,
    num_workers=4,
    image_size=1008,
    stratify_by=None
):
    """Quick setup for augmented image mode"""
    return BiomassDataModuleV2(
        mode='image',
        csv_path=csv_path,
        data_dir=data_dir,
        augmentation_level=augmentation_level,
        batch_size=batch_size,
        val_size=val_size,
        num_workers=num_workers,
        image_size=image_size,
        stratify_by=stratify_by
    )

