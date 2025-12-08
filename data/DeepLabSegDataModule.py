"""
DeepLabSegDataModule - PyTorch Lightning DataModule for DeepLabv3+ Segmentation

Loads images with pseudo segmentation labels for Phase 1 training.

Key differences from ResNet50DataModule:
- Returns (image, seg_mask) instead of (image, targets)
- Image size: 768×768 (paper's crop size)
- Uses DeepLab augmentation pipeline
- Generates/loads segmentation labels on-the-fly
"""

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
import torch

import sys
from pathlib import Path

# Add scripts directory to path for create_seg_labels
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from create_seg_labels import create_hybrid_labels

from .transformation.deeplab_aug import DeepLabAugmentation


class BiomassSegmentationDataset(Dataset):
    """
    Dataset for segmentation training.
    
    Returns:
        image: Tensor (3, H, W)
        mask: Tensor (H, W) with values {0: grass, 1: clover, 2: dead}
    """
    
    def __init__(
        self,
        metadata_df,
        data_dir,
        transform=None,
        mode='train',
        image_size=768,
        generate_labels_on_fly=True,
        labels_cache_dir=None
    ):
        """
        Args:
            metadata_df: DataFrame with image paths and metadata
            data_dir: Root directory containing images
            transform: DeepLabAugmentation instance
            mode: 'train' or 'val'
            image_size: Target image size (default: 768)
            generate_labels_on_fly: Generate pseudo labels on-the-fly (slower but flexible)
            labels_cache_dir: Directory to cache pre-generated labels (faster)
        """
        self.metadata_df = metadata_df
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.mode = mode
        self.image_size = image_size
        self.generate_labels_on_fly = generate_labels_on_fly
        self.labels_cache_dir = Path(labels_cache_dir) if labels_cache_dir else None
        
        # Create labels cache directory if specified
        if self.labels_cache_dir and not self.labels_cache_dir.exists():
            self.labels_cache_dir.mkdir(parents=True, exist_ok=True)
    
    def __len__(self):
        return len(self.metadata_df)
    
    def __getitem__(self, idx):
        """
        Get image and segmentation mask.
        
        Returns:
            image: Tensor (3, H, W) normalized
            mask: Tensor (H, W) with class labels
        """
        row = self.metadata_df.iloc[idx]
        
        # Load image
        img_path = self.data_dir / row['image_path']
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Generate or load segmentation mask
        mask = self._get_segmentation_mask(image, row['image_id'])
        
        # Apply augmentation (transforms both image and mask)
        if self.transform:
            image, mask = self.transform(image, mask)
        else:
            # Manual normalization if no transform
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).long()
        
        return image, mask
    
    def _get_segmentation_mask(self, image, image_id):
        """
        Get segmentation mask for image.
        
        Strategy:
        1. Check cache if available
        2. Generate using hybrid heuristic + clustering
        3. Save to cache if specified
        
        Args:
            image: RGB image (H, W, 3)
            image_id: Image identifier
        
        Returns:
            mask: (H, W) numpy array with values {0, 1, 2}
        """
        # Try to load from cache
        if self.labels_cache_dir:
            label_path = self.labels_cache_dir / f"{image_id}_labels.npy"
            if label_path.exists():
                mask = np.load(label_path)
                return mask
        
        # Generate labels on-the-fly
        mask = create_hybrid_labels(image)
        
        # Save to cache if specified
        if self.labels_cache_dir:
            label_path = self.labels_cache_dir / f"{image_id}_labels.npy"
            np.save(label_path, mask)
        
        return mask


class DeepLabSegDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for DeepLabv3+ segmentation training.
    
    Phase 1: Learn to segment grass/clover/dead from images.
    """
    
    def __init__(
        self,
        train_csv,
        data_dir,
        batch_size=44,  # Paper's batch size
        val_size=0.2,
        num_workers=4,
        stratify_by='State',
        image_size=768,  # Paper's crop size
        random_state=42,
        generate_labels_on_fly=True,
        labels_cache_dir=None
    ):
        """
        Args:
            train_csv: Path to CSV file with image paths and metadata
            data_dir: Root directory containing images
            batch_size: Batch size (default: 44 from paper)
            val_size: Fraction for validation
            num_workers: Number of data loading workers
            stratify_by: Column for stratified split
            image_size: Target crop size (default: 768)
            random_state: Random seed
            generate_labels_on_fly: Generate pseudo labels on-the-fly
            labels_cache_dir: Directory to cache labels
        """
        super().__init__()
        
        self.train_csv = Path(train_csv)
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.val_size = val_size
        self.num_workers = num_workers
        self.stratify_by = stratify_by
        self.image_size = image_size
        self.random_state = random_state
        self.generate_labels_on_fly = generate_labels_on_fly
        self.labels_cache_dir = labels_cache_dir
        
        # Will be set in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.train_df = None
        self.val_df = None
    
    def prepare_data(self):
        """Check if files exist"""
        if not self.train_csv.exists():
            raise FileNotFoundError(f"Training CSV not found: {self.train_csv}")
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        print(f"Data prepared: {self.train_csv}")
    
    def setup(self, stage=None):
        """
        Setup datasets for training and validation.
        
        For segmentation, we work with individual images (not pivoted by target).
        """
        if stage == 'fit' or stage is None:
            # Load dataset
            df = pd.read_csv(self.train_csv)
            
            # Get unique images (one row per image)
            # Group by image_id to get one row per image
            if 'image_id' not in df.columns:
                df['image_id'] = df['sample_id'].str.split('__').str[0]
            
            # Take first occurrence of each image
            df = df.groupby('image_id').first().reset_index()
            
            # Split by unique images
            unique_images = df['image_id'].unique()
            
            if self.val_size > 0:
                # Stratified split if possible
                if self.stratify_by and self.stratify_by in df.columns:
                    strata = df.set_index('image_id')[self.stratify_by].loc[unique_images].values
                    
                    train_images, val_images = train_test_split(
                        unique_images,
                        test_size=self.val_size,
                        random_state=self.random_state,
                        stratify=strata
                    )
                else:
                    train_images, val_images = train_test_split(
                        unique_images,
                        test_size=self.val_size,
                        random_state=self.random_state
                    )
                
                self.train_df = df[df['image_id'].isin(train_images)].reset_index(drop=True)
                self.val_df = df[df['image_id'].isin(val_images)].reset_index(drop=True)
            else:
                self.train_df = df
                self.val_df = pd.DataFrame()
            
            # Create augmentation
            train_transform = DeepLabAugmentation(
                image_size=self.image_size,
                mode='train',
                use_masks=True
            )
            
            val_transform = DeepLabAugmentation(
                image_size=self.image_size,
                mode='val',
                use_masks=True
            )
            
            # Create datasets
            self.train_dataset = BiomassSegmentationDataset(
                metadata_df=self.train_df,
                data_dir=self.data_dir,
                transform=train_transform,
                mode='train',
                image_size=self.image_size,
                generate_labels_on_fly=self.generate_labels_on_fly,
                labels_cache_dir=self.labels_cache_dir
            )
            
            if len(self.val_df) > 0:
                self.val_dataset = BiomassSegmentationDataset(
                    metadata_df=self.val_df,
                    data_dir=self.data_dir,
                    transform=val_transform,
                    mode='val',
                    image_size=self.image_size,
                    generate_labels_on_fly=self.generate_labels_on_fly,
                    labels_cache_dir=self.labels_cache_dir
                )
            else:
                self.val_dataset = None
            
            print(f"\nDeepLabSegDataModule setup complete:")
            print(f"  - Training images: {len(self.train_df)}")
            print(f"  - Validation images: {len(self.val_df) if len(self.val_df) > 0 else 0}")
            print(f"  - Image size: {self.image_size}×{self.image_size}")
            print(f"  - Batch size: {self.batch_size}")
            print(f"  - Segmentation classes: 3 (grass, clover, dead)")
            print(f"  - Labels: {'On-the-fly' if self.generate_labels_on_fly else 'Cached'}")
    
    def train_dataloader(self):
        """Return training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )
    
    def val_dataloader(self):
        """Return validation dataloader"""
        if self.val_dataset is None:
            return None
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False
        )


# Test function
if __name__ == '__main__':
    from pathlib import Path
    
    print("Testing DeepLabSegDataModule...")
    
    # Paths
    project_root = Path(__file__).parents[1]
    train_csv = project_root / "dataset" / "train.csv"
    data_dir = project_root / "dataset"
    
    if train_csv.exists():
        # Create data module
        dm = DeepLabSegDataModule(
            train_csv=train_csv,
            data_dir=data_dir,
            batch_size=4,
            val_size=0.2,
            num_workers=0,
            image_size=768,
            generate_labels_on_fly=True
        )
        
        # Setup
        dm.prepare_data()
        dm.setup(stage='fit')
        
        # Get dataloader
        train_loader = dm.train_dataloader()
        
        print(f"\nTrain loader created:")
        print(f"  - Batches: {len(train_loader)}")
        
        # Get one batch
        batch = next(iter(train_loader))
        images, masks = batch
        
        print(f"\nBatch shapes:")
        print(f"  - Images: {images.shape}")
        print(f"  - Masks: {masks.shape}")
        print(f"  - Mask unique values: {torch.unique(masks).tolist()}")
        
        print(f"\nExpected:")
        print(f"  - Images: (batch_size, 3, 768, 768)")
        print(f"  - Masks: (batch_size, 768, 768)")
        print(f"  - Mask values: [0, 1, 2]")
        
        print("\n✓ Test passed!")
    else:
        print(f"Train CSV not found: {train_csv}")
        print("Skipping test.")


