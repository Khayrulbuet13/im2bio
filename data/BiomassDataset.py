"""
BiomassDataset - Dataset for loading cached SAM3 features
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from pathlib import Path


class BiomassDataset(Dataset):
    """
    Dataset for biomass prediction using cached SAM3 features.
    
    Each sample consists of:
    - Cached SAM3 feature vector (can be single-scale or multi-scale)
      * Single-scale: shape (feature_dim,) e.g., (256,)
      * Multi-scale: shape (num_scales, feature_dim) e.g., (4, 256)
    - 5 target values: [Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
    """
    
    def __init__(self, metadata_df, normalize_targets=False):
        """
        Args:
            metadata_df: DataFrame with columns [image_id, feature_path, Dry_Total_g, 
                         GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
            normalize_targets: Whether to normalize targets (useful for training)
        """
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.normalize_targets = normalize_targets
        
        # Target columns in specific order
        self.target_columns = [
            'Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g'
        ]
        
        # Compute normalization statistics if needed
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
        Get a single sample.
        
        Returns:
            features: Tensor of shape (feature_dim,) for single-scale
                     or (num_scales, feature_dim) for multi-scale
                     e.g., (256,) or (4, 256)
            targets: Tensor of shape (5,) containing all 5 target values
        """
        row = self.metadata_df.iloc[idx]
        
        # Load cached features
        # Supports both single-scale (256,) and multi-scale (4, 256) formats
        feature_path = row['feature_path']
        features = np.load(feature_path)
        features = torch.from_numpy(features).float()
        
        # Get targets
        targets = row[self.target_columns].values.astype(np.float32)
        
        # Normalize if needed
        if self.normalize_targets:
            targets = (targets - self.target_mean) / (self.target_std + 1e-8)
        
        targets = torch.from_numpy(targets).float()
        
        return features, targets
    
    def get_denormalization_params(self):
        """Get denormalization parameters for predictions"""
        if self.normalize_targets:
            return self.target_mean, self.target_std
        return None, None


def create_train_val_split(
    metadata_csv_path,
    val_size=0.2,
    random_state=42,
    stratify_by=None
):
    """
    Create train/validation split from metadata.
    
    Args:
        metadata_csv_path: Path to train_features_metadata.csv
        val_size: Fraction of data for validation
        random_state: Random seed
        stratify_by: Column name to stratify by (e.g., 'State' or 'Species')
        
    Returns:
        train_df, val_df: DataFrames for training and validation
    """
    df = pd.read_csv(metadata_csv_path)
    
    # Create stratification labels if needed
    stratify = None
    if stratify_by is not None and stratify_by in df.columns:
        stratify = df[stratify_by]
    
    # Split by images (not rows)
    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        random_state=random_state,
        stratify=stratify
    )
    
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    
    return train_df, val_df


def get_dataloaders(
    metadata_csv_path,
    val_size=0.2,
    batch_size=32,
    num_workers=4,
    pin_memory=True,
    normalize_targets=False,
    stratify_by=None,
    random_state=42
):
    """
    Create train and validation dataloaders.
    
    Args:
        metadata_csv_path: Path to train_features_metadata.csv
        val_size: Fraction of data for validation
        batch_size: Batch size
        num_workers: Number of workers for data loading
        pin_memory: Whether to pin memory
        normalize_targets: Whether to normalize targets
        stratify_by: Column to stratify split by
        random_state: Random seed
        
    Returns:
        train_loader, val_loader: DataLoaders for training and validation
    """
    # Create split
    train_df, val_df = create_train_val_split(
        metadata_csv_path,
        val_size=val_size,
        random_state=random_state,
        stratify_by=stratify_by
    )
    
    # Create datasets
    train_dataset = BiomassDataset(train_df, normalize_targets=normalize_targets)
    val_dataset = BiomassDataset(val_df, normalize_targets=normalize_targets)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    return train_loader, val_loader, train_dataset

