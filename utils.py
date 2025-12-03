"""
Utility functions for biomass prediction project
"""
import os
import csv
import subprocess
from pathlib import Path

import torch
import yaml
import numpy as np

# Determine the device to use
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# Configuration Utilities
# ============================================================

def get_comet_config():
    """
    Get Comet ML configuration from environment variables.
    
    Returns:
        Dictionary with Comet config or None if not configured
    """
    api_key = os.getenv('COMET_API_KEY')
    project_name = os.getenv('COMET_PROJECT_NAME')
    workspace = os.getenv('COMET_WORKSPACE')
    
    if api_key and project_name and workspace:
        return {
            'api_key': api_key,
            'project_name': project_name,
            'workspace': workspace
        }
    return None


def get_kaggle_config():
    """
    Get Kaggle configuration from environment variables.
    
    Returns:
        Dictionary with Kaggle config or None if not configured
    """
    username = os.getenv('KAGGLE_USERNAME')
    key = os.getenv('KAGGLE_KEY')
    
    if username and key:
        return {
            'username': username,
            'key': key
        }
    return None


def load_yaml_config(config_path: Path) -> dict:
    """Load a YAML configuration file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# ============================================================
# Experiment Tracking Utilities
# ============================================================

def get_next_exp_id(experiments_dir: Path) -> str:
    """
    Generate the next experiment ID based on registry.csv.
    
    Args:
        experiments_dir: Path to experiments directory
        
    Returns:
        Next experiment ID (e.g., 'exp002')
    """
    registry_path = experiments_dir / "registry.csv"
    
    if not registry_path.exists():
        return "exp001"
    
    # Read existing experiment IDs from registry
    numbers = []
    with open(registry_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            exp_id = row.get('exp_id', '')
            if exp_id.startswith('exp'):
                try:
                    num = int(exp_id[3:])
                    numbers.append(num)
                except ValueError:
                    continue
    
    if not numbers:
        return "exp001"
    
    next_num = max(numbers) + 1
    return f"exp{next_num:03d}"


def get_next_version(experiments_dir: Path, exp_folder_base: str) -> str:
    """
    Get the next version number for an experiment folder.
    
    If exp_folder_base is 'exp_vr2_63_reproduce_vr2_63', this will:
    - Return 'exp_vr2_63_reproduce_vr2_63_v1' if no versions exist
    - Return 'exp_vr2_63_reproduce_vr2_63_v2' if v1 exists
    - etc.
    
    Args:
        experiments_dir: Path to experiments directory
        exp_folder_base: Base experiment folder name (without version)
        
    Returns:
        Full experiment folder name with version (e.g., 'exp_vr2_63_reproduce_vr2_63_v1')
    """
    # Find all existing versions
    existing_versions = []
    for folder in experiments_dir.glob(f"{exp_folder_base}_v*"):
        if folder.is_dir():
            # Extract version number from folder name
            version_str = folder.name.split('_v')[-1]
            try:
                version_num = int(version_str)
                existing_versions.append(version_num)
            except ValueError:
                continue
    
    # Determine next version
    if not existing_versions:
        next_version = 1
    else:
        next_version = max(existing_versions) + 1
    
    return f"{exp_folder_base}_v{next_version}"


def get_git_hash(cwd: Path = None) -> str:
    """
    Get the current git commit hash.
    
    Args:
        cwd: Working directory for git command (defaults to current directory)
    """
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL,
            cwd=cwd
        ).decode('ascii').strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'


# ============================================================
# Printing Utilities
# ============================================================

def print_config(config):
    """
    Pretty print configuration.
    
    Args:
        config: Configuration dictionary (can be nested)
    """
    def _print_dict(d, indent=0):
        for key, value in d.items():
            prefix = "  " * indent
            if isinstance(value, dict):
                print(f"{prefix}{key}:")
                _print_dict(value, indent + 1)
            else:
                print(f"{prefix}{key:.<30} {value}")
    
    print("\n" + "=" * 60)
    print("Configuration:")
    print("=" * 60)
    _print_dict(config)
    print("=" * 60 + "\n")


# ============================================================
# File Checking Utilities
# ============================================================

def check_metadata_file(metadata_path):
    """
    Check if metadata file exists and provide helpful error message.
    
    Args:
        metadata_path: Path to metadata CSV file
        
    Returns:
        True if file exists, False otherwise
    """
    metadata_path = Path(metadata_path)
    
    if not metadata_path.exists():
        print(f"\n{'=' * 60}")
        print("ERROR: Metadata file not found!")
        print(f"{'=' * 60}")
        print(f"Expected: {metadata_path}")
        print("\nPlease run the feature extraction script first:")
        print("  python scripts/extract_features.py")
        print(f"{'=' * 60}\n")
        return False
    
    return True


# ============================================================
# Visualization Utilities
# ============================================================

def show_batch(batch_features, batch_targets, num_samples=4):
    """Visualize a batch of features and their targets"""
    batch_features = batch_features[:num_samples]
    batch_targets = batch_targets[:num_samples]
    
    print(f"Feature shape: {batch_features.shape}")
    print(f"Targets shape: {batch_targets.shape}")
    print(f"\nTarget values (first {num_samples} samples):")
    target_names = ['Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
    
    for i in range(len(batch_targets)):
        print(f"  Sample {i}:")
        for j, name in enumerate(target_names):
            print(f"    {name}: {batch_targets[i, j].item():.2f}")

