"""
CachedDataModule - PyTorch Lightning DataModule for biomass prediction using cached features
"""
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .BiomassDataset import BiomassDataset, create_train_val_split


class CachedDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for biomass prediction using pre-cached SAM3 features.
    
    Handles data loading, train/val split, and dataloader creation.
    """
    
    def __init__(
        self,
        metadata_csv,
        batch_size=32,
        val_size=0.2,
        num_workers=4,
        pin_memory=True,
        normalize_targets=False,
        stratify_by=None,
        random_state=42
    ):
        """
        Args:
            metadata_csv: Path to train_features_metadata.csv
            batch_size: Batch size
            val_size: Validation split fraction
            num_workers: Number of data loading workers
            pin_memory: Whether to pin memory
            normalize_targets: Whether to normalize targets
            stratify_by: Column to stratify by (e.g., 'State' or 'Species')
            random_state: Random seed for reproducibility
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.metadata_csv = metadata_csv
        self.batch_size = batch_size
        self.val_size = val_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.normalize_targets = normalize_targets
        self.stratify_by = stratify_by
        self.random_state = random_state
        
        self.train_dataset = None
        self.val_dataset = None
    
    def setup(self, stage=None):
        """
        Setup datasets for training and validation.
        Called on every GPU/process in distributed training.
        """
        # Create train/val split
        train_df, val_df = create_train_val_split(
            self.metadata_csv,
            val_size=self.val_size,
            random_state=self.random_state,
            stratify_by=self.stratify_by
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
    
    def train_dataloader(self):
        """Return training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0
        )
    
    def val_dataloader(self):
        """Return validation dataloader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0
        )
    
    def get_input_dim(self):
        """
        Get the feature dimension from the dataset.
        
        Returns:
            For single-scale features: int (e.g., 256)
            For multi-scale features: tuple (num_scales, feature_dim) (e.g., (4, 256))
        """
        if self.train_dataset is None:
            self.setup()
        
        # Get first sample to determine input dimension
        sample_features, _ = self.train_dataset[0]
        
        # Return shape as-is (handles both single and multi-scale)
        if len(sample_features.shape) == 1:
            # Single-scale: (feature_dim,)
            return sample_features.shape[0]
        else:
            # Multi-scale: (num_scales, feature_dim)
            return tuple(sample_features.shape)

