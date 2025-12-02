"""
Constraint-Aware Loss Function

Implements a loss function that:
1. Uses weighted MSE for prediction loss (matching competition weights)
2. Penalizes violations of target relationships:
   - GDM_g = Dry_Green_g + Dry_Clover_g
   - Dry_Total_g = GDM_g + Dry_Dead_g
"""
import torch
import torch.nn as nn


class ConstraintAwareLoss(nn.Module):
    """
    Custom loss function for biomass prediction with constraint enforcement.
    
    Loss = Prediction Loss + lambda * Constraint Penalty
    
    Prediction Loss: Weighted MSE with competition weights
    - Dry_Total_g: 0.5
    - GDM_g: 0.2
    - Dry_Green_g: 0.1
    - Dry_Dead_g: 0.1
    - Dry_Clover_g: 0.1
    
    Constraint Penalty: MSE of constraint violations
    - Violation 1: |GDM_g - (Dry_Green_g + Dry_Clover_g)|^2
    - Violation 2: |Dry_Total_g - (GDM_g + Dry_Dead_g)|^2
    """
    
    def __init__(self, constraint_lambda=1.0, target_weights=None):
        """
        Args:
            constraint_lambda: Weight for constraint penalty term
            target_weights: List of weights for each target 
                          [Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
                          Default: [0.5, 0.2, 0.1, 0.1, 0.1] (competition weights)
        """
        super().__init__()
        self.constraint_lambda = constraint_lambda
        
        # Competition weights for weighted R² metric
        if target_weights is None:
            target_weights = [0.5, 0.2, 0.1, 0.1, 0.1]
        
        self.register_buffer(
            'target_weights',
            torch.tensor(target_weights, dtype=torch.float32)
        )
    
    def compute_prediction_loss(self, predictions, targets):
        """
        Compute weighted MSE loss for predictions.
        
        Args:
            predictions: Predicted values (batch_size, 5)
            targets: True values (batch_size, 5)
            
        Returns:
            Weighted MSE loss
        """
        # Compute squared errors for each target
        squared_errors = (predictions - targets) ** 2  # (batch_size, 5)
        
        # Apply weights
        weighted_errors = squared_errors * self.target_weights.unsqueeze(0)  # (batch_size, 5)
        
        # Average over batch and targets
        loss = weighted_errors.mean()
        
        return loss
    
    def compute_constraint_penalty(self, predictions):
        """
        Compute penalty for constraint violations.
        
        Constraints:
        1. GDM_g = Dry_Green_g + Dry_Clover_g
        2. Dry_Total_g = GDM_g + Dry_Dead_g
        
        Args:
            predictions: Predicted values (batch_size, 5)
                        Order: [Dry_Total_g, GDM_g, Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
        
        Returns:
            Constraint penalty (scalar)
        """
        # Extract predictions
        dry_total = predictions[:, 0]    # Dry_Total_g
        gdm = predictions[:, 1]          # GDM_g
        dry_green = predictions[:, 2]    # Dry_Green_g
        dry_dead = predictions[:, 3]     # Dry_Dead_g
        dry_clover = predictions[:, 4]   # Dry_Clover_g
        
        # Constraint 1: GDM_g = Dry_Green_g + Dry_Clover_g
        violation_1 = gdm - (dry_green + dry_clover)
        penalty_1 = (violation_1 ** 2).mean()
        
        # Constraint 2: Dry_Total_g = GDM_g + Dry_Dead_g
        violation_2 = dry_total - (gdm + dry_dead)
        penalty_2 = (violation_2 ** 2).mean()
        
        # Total constraint penalty
        total_penalty = penalty_1 + penalty_2
        
        return total_penalty, penalty_1, penalty_2
    
    def forward(self, predictions, targets, return_components=False):
        """
        Compute total loss.
        
        Args:
            predictions: Predicted values (batch_size, 5)
            targets: True values (batch_size, 5)
            return_components: If True, return dict with loss components
            
        Returns:
            Total loss (or dict if return_components=True)
        """
        # Prediction loss
        pred_loss = self.compute_prediction_loss(predictions, targets)
        
        # Constraint penalty
        constraint_penalty, penalty_1, penalty_2 = self.compute_constraint_penalty(predictions)
        
        # Total loss
        total_loss = pred_loss + self.constraint_lambda * constraint_penalty
        
        if return_components:
            return {
                'total_loss': total_loss,
                'prediction_loss': pred_loss,
                'constraint_penalty': constraint_penalty,
                'gdm_violation': penalty_1,
                'total_violation': penalty_2
            }
        
        return total_loss


class WeightedMSELoss(nn.Module):
    """
    Simple weighted MSE loss without constraints.
    Useful for comparison.
    """
    
    def __init__(self, target_weights=None):
        """
        Args:
            target_weights: List of weights for each target
        """
        super().__init__()
        
        if target_weights is None:
            target_weights = [0.5, 0.2, 0.1, 0.1, 0.1]
        
        self.register_buffer(
            'target_weights',
            torch.tensor(target_weights, dtype=torch.float32)
        )
    
    def forward(self, predictions, targets):
        """
        Compute weighted MSE loss.
        
        Args:
            predictions: Predicted values (batch_size, 5)
            targets: True values (batch_size, 5)
            
        Returns:
            Weighted MSE loss
        """
        squared_errors = (predictions - targets) ** 2
        weighted_errors = squared_errors * self.target_weights.unsqueeze(0)
        loss = weighted_errors.mean()
        return loss

