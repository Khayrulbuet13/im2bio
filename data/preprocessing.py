"""
Preprocessing utilities for biomass prediction.
"""
import pandas as pd
from pathlib import Path


def load_train_data(train_csv_path):
    """
    Load and parse training data.
    
    Args:
        train_csv_path: Path to train.csv
        
    Returns:
        DataFrame with parsed data
    """
    df = pd.read_csv(train_csv_path)
    return df


def get_unique_images(train_csv_path):
    """
    Get unique image IDs and their paths from training data.
    Each image has 5 rows (one per target) in the CSV.
    
    Args:
        train_csv_path: Path to train.csv
        
    Returns:
        Dictionary mapping image_id to image_path
    """
    df = pd.read_csv(train_csv_path)
    
    # Extract image ID from sample_id (format: ID1011485656__Dry_Clover_g)
    df['image_id'] = df['sample_id'].str.split('__').str[0]
    
    # Get unique images
    unique_images = df.groupby('image_id')['image_path'].first().to_dict()
    
    return unique_images


def group_targets_by_image(train_csv_path):
    """
    Group all 5 targets for each image.
    
    Args:
        train_csv_path: Path to train.csv
        
    Returns:
        DataFrame with one row per image and all 5 targets as columns
    """
    df = pd.read_csv(train_csv_path)
    
    # Extract image ID
    df['image_id'] = df['sample_id'].str.split('__').str[0]
    
    # Pivot to get one row per image with all targets
    # Order: Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g
    df_pivot = df.pivot_table(
        index='image_id',
        columns='target_name',
        values='target',
        aggfunc='first'
    ).reset_index()
    
    # Add image path
    image_paths = df.groupby('image_id')['image_path'].first()
    df_pivot['image_path'] = df_pivot['image_id'].map(image_paths)
    
    # Add metadata (State, Species) for stratification
    metadata = df.groupby('image_id')[['State', 'Species']].first()
    df_pivot['State'] = df_pivot['image_id'].map(metadata['State'])
    df_pivot['Species'] = df_pivot['image_id'].map(metadata['Species'])
    
    # Reorder columns for clarity
    target_cols = ['Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
    cols = ['image_id', 'image_path', 'State', 'Species'] + target_cols
    df_pivot = df_pivot[cols]
    
    return df_pivot

