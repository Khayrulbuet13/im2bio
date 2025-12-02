import torch
import matplotlib.pyplot as plt
import numpy as np

# Determine the device to use
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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

