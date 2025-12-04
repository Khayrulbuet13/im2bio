"""
ResNet50DataModule - PyTorch Lightning DataModule for ResNet50 + FPN training

This DataModule loads raw images (not cached features) and applies
Albumentations-based augmentation for on-the-fly training.
"""
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
from pathlib import Path

from .BiomassImageDataset import BiomassImageDataset
from .transformation.albumentations_aug import get_albumentations_transforms


class ResNet50DataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for ResNet50 + FPN biomass prediction.
    
    Loads raw images and applies Albumentations augmentation on-the-fly.
    Unlike CachedDataModule, this does NOT use pre-cached features.
    """
    
    def __init__(
        self,
        train_csv,
        data_dir,
        batch_size=16,
        val_size=0.2,
        num_workers=4,
        stratify_by='State',
        image_size=2000,
        normalize_targets=False,
        random_state=42,
    ):
        """
        Args:
            train_csv: Path to CSV file with image paths and targets
            data_dir: Root directory containing images
            batch_size: Batch size for training/validation
            val_size: Fraction of data to use for validation (0.0-1.0)
            num_workers: Number of workers for data loading
            stratify_by: Column name for stratified split (e.g., 'State')
            image_size: Target square image size after padding
            normalize_targets: Whether to normalize target values
            random_state: Random seed for reproducibility
        """
        super().__init__()
        
        self.train_csv = Path(train_csv)
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.val_size = val_size
        self.num_workers = num_workers
        self.stratify_by = stratify_by
        self.image_size = image_size
        self.normalize_targets = normalize_targets
        self.random_state = random_state
        
        # Will be set in setup()
        self.train_dataset = None
        self.val_dataset = None
        self.train_df = None
        self.val_df = None
    
    def prepare_data(self):
        """
        Download and prepare data (if needed).
        Called only on 1 GPU/TPU in distributed training.
        """
        # Check if files exist
        if not self.train_csv.exists():
            raise FileNotFoundError(f"Training CSV not found: {self.train_csv}")
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        print(f"Data prepared: {self.train_csv}")
    
    def setup(self, stage=None):
        """
        Setup datasets for training and validation.
        Called on every GPU in distributed training.
        
        Args:
            stage: 'fit', 'validate', 'test', or 'predict'
        """
        if stage == 'fit' or stage is None:
            # Load full dataset
            df = pd.read_csv(self.train_csv)
            
            # Convert from long to wide format
            # Extract image_id from sample_id (format: "ID1011485656__Dry_Clover_g")
            df['image_id'] = df['sample_id'].str.split('__').str[0]
            
            # Pivot to wide format: one row per image with all 5 targets
            df_wide = df.pivot_table(
                index=['image_id', 'image_path', 'Sampling_Date', 'State', 'Species', 
                       'Pre_GSHH_NDVI', 'Height_Ave_cm'],
                columns='target_name',
                values='target'
            ).reset_index()
            
            # Ensure all target columns exist
            target_columns = ['Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
            for col in target_columns:
                if col not in df_wide.columns:
                    df_wide[col] = 0.0
            
            df = df_wide
            
            # Split by unique images (not by rows - now 1 row per image)
            unique_images = df['image_id'].unique()
            
            if self.val_size > 0:
                # Stratified split if stratify_by column exists
                if self.stratify_by and self.stratify_by in df.columns:
                    # Get stratification labels for each unique image
                    image_to_strata = df.groupby('image_id')[self.stratify_by].first()
                    strata = image_to_strata.loc[unique_images].values
                    
                    train_images, val_images = train_test_split(
                        unique_images,
                        test_size=self.val_size,
                        random_state=self.random_state,
                        stratify=strata
                    )
                else:
                    # Regular random split
                    train_images, val_images = train_test_split(
                        unique_images,
                        test_size=self.val_size,
                        random_state=self.random_state
                    )
                
                # Filter dataframes by image_id
                self.train_df = df[df['image_id'].isin(train_images)].reset_index(drop=True)
                self.val_df = df[df['image_id'].isin(val_images)].reset_index(drop=True)
            else:
                # No validation split - use all data for training
                self.train_df = df
                self.val_df = pd.DataFrame()
            
            # Get transforms for on-the-fly augmentation
            train_transform, val_transform = get_albumentations_transforms(
                image_size=self.image_size
            )
            
            # Create datasets
            self.train_dataset = BiomassImageDataset(
                metadata_df=self.train_df,
                data_dir=self.data_dir,
                transform=train_transform,
                mode='train',
                image_size=self.image_size,
                normalize_targets=self.normalize_targets
            )
            
            if len(self.val_df) > 0:
                self.val_dataset = BiomassImageDataset(
                    metadata_df=self.val_df,
                    data_dir=self.data_dir,
                    transform=val_transform,
                    mode='val',
                    image_size=self.image_size,
                    normalize_targets=self.normalize_targets
                )
            else:
                self.val_dataset = None
            
            print(f"\nDataModule setup complete:")
            print(f"  - Training images: {len(self.train_df['image_id'].unique())}")
            print(f"  - Training samples: {len(self.train_df)}")
            if self.val_dataset:
                print(f"  - Validation images: {len(self.val_df['image_id'].unique())}")
                print(f"  - Validation samples: {len(self.val_df)}")
            print(f"  - Image size: {self.image_size}x{self.image_size}")
            print(f"  - Batch size: {self.batch_size}")
            print(f"  - Augmentation: On-the-fly with Albumentations")
    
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
    
    def get_input_size(self):
        """
        Get input image size.
        
        Returns:
            Tuple (H, W) of input image size
        """
        return (self.image_size, self.image_size)
    
    def get_denormalization_params(self):
        """Get denormalization parameters for predictions"""
        if self.train_dataset:
            return self.train_dataset.get_denormalization_params()
        return None, None


# Convenience function for quick DataModule creation
def create_resnet50_datamodule(
    train_csv,
    data_dir,
    batch_size=16,
    val_size=0.2,
    image_size=2000,
    num_workers=4
):
    """
    Quick function to create a ResNet50DataModule with on-the-fly augmentation.
    
    Args:
        train_csv: Path to CSV with image paths and targets
        data_dir: Root directory containing images
        batch_size: Batch size
        val_size: Validation split fraction
        image_size: Target square image size
        num_workers: Number of data loading workers
    
    Returns:
        ResNet50DataModule instance
    """
    return ResNet50DataModule(
        train_csv=train_csv,
        data_dir=data_dir,
        batch_size=batch_size,
        val_size=val_size,
        image_size=image_size,
        num_workers=num_workers
    )


# Test function
if __name__ == '__main__':
    from pathlib import Path
    
    print("Testing ResNet50DataModule...")
    
    # Paths (adjust as needed)
    project_root = Path(__file__).parents[1]
    train_csv = project_root / "dataset" / "train.csv"
    data_dir = project_root / "dataset"
    
    if train_csv.exists():
        # Create data module
        dm = ResNet50DataModule(
            train_csv=train_csv,
            data_dir=data_dir,
            batch_size=4,
            val_size=0.2,
            num_workers=0,
            image_size=2000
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
        images, targets = batch
        
        print(f"\nBatch shapes:")
        print(f"  - Images: {images.shape}")
        print(f"  - Targets: {targets.shape}")
        print(f"\nExpected:")
        print(f"  - Images: (batch_size, 3, 2000, 2000)")
        print(f"  - Targets: (batch_size, 5)")
        
        print("\nTest passed!")
    else:
        print(f"Train CSV not found: {train_csv}")
        print("Skipping test.")

