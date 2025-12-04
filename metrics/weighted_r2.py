"""
Weighted R² Metric

Implements the competition evaluation metric:
Weighted average of R² scores for each target.

Weights:
- Dry_Total_g: 0.5
- GDM_g: 0.2
- Dry_Green_g: 0.1
- Dry_Dead_g: 0.1
- Dry_Clover_g: 0.1
"""
import torch
import numpy as np
from sklearn.metrics import r2_score


class WeightedR2Metric:
    """
    Weighted R² metric for biomass prediction.
    
    Computes R² for each target and returns weighted average.
    """
    
    def __init__(self, target_weights=None):
        """
        Args:
            target_weights: List of weights for each target
                          [Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
                          Default: [0.5, 0.2, 0.1, 0.1, 0.1] (competition weights)
        """
        if target_weights is None:
            target_weights = [0.5, 0.2, 0.1, 0.1, 0.1]
        
        self.target_weights = np.array(target_weights)
        self.target_names = [
            'Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g'
        ]
        
        # Accumulators for epoch-level metric
        self.reset()
    
    def reset(self):
        """Reset accumulators for new epoch"""
        self.all_predictions = []
        self.all_targets = []
    
    def update(self, predictions, targets):
        """
        Update metric with a batch of predictions.
        
        Args:
            predictions: Predicted values (batch_size, 5) - can be tensor or numpy
            targets: True values (batch_size, 5) - can be tensor or numpy
        """
        # Convert to numpy if tensor (convert to float32 first for BFloat16 compatibility)
        if torch.is_tensor(predictions):
            predictions = predictions.detach().float().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().float().cpu().numpy()
        
        self.all_predictions.append(predictions)
        self.all_targets.append(targets)
    
    def compute(self, return_individual=False):
        """
        Compute weighted R² score.
        
        Args:
            return_individual: If True, return dict with individual R² scores
            
        Returns:
            Weighted R² score (or dict if return_individual=True)
        """
        if len(self.all_predictions) == 0:
            return 0.0
        
        # Concatenate all batches
        predictions = np.vstack(self.all_predictions)
        targets = np.vstack(self.all_targets)
        
        # Compute R² for each target
        r2_scores = []
        for i in range(5):
            r2 = r2_score(targets[:, i], predictions[:, i])
            r2_scores.append(r2)
        
        r2_scores = np.array(r2_scores)
        
        # Compute weighted average
        weighted_r2 = np.sum(r2_scores * self.target_weights)
        
        if return_individual:
            individual_scores = {
                name: score 
                for name, score in zip(self.target_names, r2_scores)
            }
            return {
                'weighted_r2': weighted_r2,
                'individual_r2': individual_scores
            }
        
        return weighted_r2
    
    def __call__(self, predictions, targets):
        """
        Compute weighted R² directly without accumulation.
        Useful for validation after each epoch.
        
        Args:
            predictions: Predicted values (batch_size, 5)
            targets: True values (batch_size, 5)
            
        Returns:
            Weighted R² score
        """
        # Convert to numpy if tensor (convert to float32 first for BFloat16 compatibility)
        if torch.is_tensor(predictions):
            predictions = predictions.detach().float().cpu().numpy()
        if torch.is_tensor(targets):
            targets = targets.detach().float().cpu().numpy()
        
        # Compute R² for each target
        r2_scores = []
        for i in range(5):
            r2 = r2_score(targets[:, i], predictions[:, i])
            r2_scores.append(r2)
        
        r2_scores = np.array(r2_scores)
        
        # Compute weighted average
        weighted_r2 = np.sum(r2_scores * self.target_weights)
        
        return weighted_r2


def compute_weighted_r2(predictions, targets, target_weights=None):
    """
    Standalone function to compute weighted R² score.
    
    Args:
        predictions: Predicted values (N, 5)
        targets: True values (N, 5)
        target_weights: Weights for each target (default: competition weights)
        
    Returns:
        Weighted R² score
    """
    metric = WeightedR2Metric(target_weights=target_weights)
    return metric(predictions, targets)


def compute_individual_r2(predictions, targets):
    """
    Compute R² score for each target individually.
    
    Args:
        predictions: Predicted values (N, 5)
        targets: True values (N, 5)
        
    Returns:
        Dictionary with R² score for each target
    """
    # Convert to numpy if tensor (convert to float32 first for BFloat16 compatibility)
    if torch.is_tensor(predictions):
        predictions = predictions.detach().float().cpu().numpy()
    if torch.is_tensor(targets):
        targets = targets.detach().float().cpu().numpy()
    
    target_names = [
        'Dry_Total_g', 'GDM_g', 'Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g'
    ]
    
    results = {}
    for i, name in enumerate(target_names):
        r2 = r2_score(targets[:, i], predictions[:, i])
        results[name] = r2
    
    return results

