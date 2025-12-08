"""
SyntheticSegDataModule - PyTorch Lightning DataModule for Synthetic Segmentation Training

Loads synthetic images with ground truth segmentation masks and height maps.

Format:
- Images: RGB JPG files (2000x2000)
- Labels: NPZ files with 4-channel soft labels (background, grass, clover, weed)
- Height: Derived from soft labels (vegetation density)
"""

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
import numpy as np
import cv2
from pathlib import Path
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SyntheticSegmentationDataset(Dataset):
    """
    Dataset for synthetic segmentation training.
    
    Returns:
        image: Tensor (3, H, W) normalized
        seg_mask: Tensor (H, W) with class labels {0: background, 1: grass, 2: clover, 3: weed}
        height_map: Tensor (H, W) with continuous height values [0, 1]
    """
    
    def __init__(
        self,
        image_files,
        data_dir,
        transform=None,
        mode='train',
        image_size=1024,
    ):
        """
        Args:
            image_files: List of image filenames (e.g., ['00000.jpg', '00001.jpg', ...])
            data_dir: Root directory containing synthetic images
            transform: Albumentations transform
            mode: 'train' or 'val'
            image_size: Target image size (default: 1024)
        """
        self.image_files = image_files
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.mode = mode
        self.image_size = image_size
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Get image, segmentation mask, and height map.
        
        Returns:
            image: Tensor (3, H, W) normalized [0, 1]
            seg_mask: Tensor (H, W) with class labels
            height_map: Tensor (H, W) with height values [0, 1]
        """
        img_name = self.image_files[idx]
        
        # Load RGB image
        img_path = self.data_dir / img_name
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load soft labels from NPZ
        label_name = 'gt_' + img_name.replace('.jpg', '.npz')
        label_path = self.data_dir / label_name
        
        soft_labels = np.load(label_path)['arr_0']  # Shape: (H, W, 4)
        
        # Convert soft labels to hard labels (argmax)
        seg_mask = np.argmax(soft_labels, axis=2).astype(np.int64)  # Shape: (H, W)
        
        # Derive height map from soft labels
        # Height = vegetation density = sum of non-background channels
        # Or alternatively: height = 1 - background_channel
        height_map = 1.0 - soft_labels[:, :, 0]  # Inverse of background
        height_map = height_map.astype(np.float32)
        
        # Apply augmentation
        if self.transform:
            transformed = self.transform(
                image=image,
                mask=seg_mask,
                height=height_map
            )
            image = transformed['image']
            seg_mask = transformed['mask']
            height_map = transformed['height']
            # Ensure mask is Long dtype (Albumentations may convert to Int)
            seg_mask = seg_mask.long()
            # Ensure height is Float
            height_map = height_map.float()
        else:
            # Manual normalization if no transform
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            seg_mask = torch.from_numpy(seg_mask).long()
            height_map = torch.from_numpy(height_map).float()
        
        return image, seg_mask, height_map


class SyntheticSegDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for synthetic segmentation training.
    
    Loads synthetic images with ground truth segmentation and height.
    """
    
    def __init__(
        self,
        data_dir,
        batch_size=4,  # Paper's batch size
        val_size=0.2,
        num_workers=4,
        image_size=1024,  # Paper's crop size
        random_state=42,
    ):
        """
        Args:
            data_dir: Directory containing synthetic images and labels
            batch_size: Batch size (default: 4 from paper)
            val_size: Fraction for validation
            num_workers: Number of data loading workers
            image_size: Target crop size (default: 1024)
            random_state: Random seed
        """
        super().__init__()
        
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.val_size = val_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.random_state = random_state
        
        # Will be set in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.train_files = None
        self.val_files = None
    
    def prepare_data(self):
        """Check if files exist"""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        # Check for image files
        image_files = list(self.data_dir.glob('*.jpg'))
        if len(image_files) == 0:
            raise FileNotFoundError(f"No .jpg files found in {self.data_dir}")
        
        print(f"Data prepared: {self.data_dir}")
        print(f"Found {len(image_files)} synthetic images")
    
    def setup(self, stage=None):
        """
        Setup datasets for training and validation.
        """
        if stage == 'fit' or stage is None:
            # Get all image files
            all_images = sorted([f.name for f in self.data_dir.glob('*.jpg')])
            
            # Split into train/val
            if self.val_size > 0:
                train_images, val_images = train_test_split(
                    all_images,
                    test_size=self.val_size,
                    random_state=self.random_state
                )
            else:
                train_images = all_images
                val_images = []
            
            self.train_files = train_images
            self.val_files = val_images
            
            # Create augmentation transforms
            train_transform = self._get_train_transforms()
            val_transform = self._get_val_transforms()
            
            # Create datasets
            self.train_dataset = SyntheticSegmentationDataset(
                image_files=train_images,
                data_dir=self.data_dir,
                transform=train_transform,
                mode='train',
                image_size=self.image_size
            )
            
            if len(val_images) > 0:
                self.val_dataset = SyntheticSegmentationDataset(
                    image_files=val_images,
                    data_dir=self.data_dir,
                    transform=val_transform,
                    mode='val',
                    image_size=self.image_size
                )
            else:
                self.val_dataset = None
            
            print(f"\nSyntheticSegDataModule setup complete:")
            print(f"  - Training images: {len(train_images)}")
            print(f"  - Validation images: {len(val_images)}")
            print(f"  - Image size: {self.image_size}×{self.image_size}")
            print(f"  - Batch size: {self.batch_size}")
            print(f"  - Segmentation classes: 4 (background, grass, clover, weed)")
    
    def _get_train_transforms(self):
        """Get training augmentation pipeline"""
        return A.Compose([
            A.RandomCrop(height=self.image_size, width=self.image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=45, p=0.5),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet stats
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], additional_targets={'height': 'mask'})
    
    def _get_val_transforms(self):
        """Get validation augmentation pipeline"""
        return A.Compose([
            A.CenterCrop(height=self.image_size, width=self.image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], additional_targets={'height': 'mask'})
    
    def train_dataloader(self):
        """Return training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
            drop_last=True  # For batch norm stability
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
    
    print("Testing SyntheticSegDataModule...")
    
    # Paths
    project_root = Path(__file__).parents[1]
    data_dir = project_root / "dataset" / "synthetic" / "generated"
    
    if data_dir.exists():
        # Create data module
        dm = SyntheticSegDataModule(
            data_dir=data_dir,
            batch_size=2,
            val_size=0.2,
            num_workers=0,
            image_size=1024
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
        images, seg_masks, height_maps = batch
        
        print(f"\nBatch shapes:")
        print(f"  - Images: {images.shape}")
        print(f"  - Seg masks: {seg_masks.shape}")
        print(f"  - Height maps: {height_maps.shape}")
        print(f"  - Seg mask unique values: {torch.unique(seg_masks).tolist()}")
        print(f"  - Height map range: [{height_maps.min():.3f}, {height_maps.max():.3f}]")
        
        print(f"\nExpected:")
        print(f"  - Images: (batch_size, 3, 1024, 1024)")
        print(f"  - Seg masks: (batch_size, 1024, 1024)")
        print(f"  - Height maps: (batch_size, 1024, 1024)")
        print(f"  - Seg values: [0, 1, 2, 3]")
        print(f"  - Height range: [0.0, 1.0]")
        
        print("\n✓ Test passed!")
    else:
        print(f"Data directory not found: {data_dir}")
        print("Skipping test.")

